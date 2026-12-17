"""Self-supervised feature discovery and composition proposer.

The engine scans bounded generic feature operators, ranks candidates by a
cheap validation next-token likelihood gain, registers the top candidates and
can then propose pair compositions between active discovered features.
All candidates carry explicit operator/trigger/parent/discovery provenance.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from itertools import combinations
from math import isfinite

import numpy as np

from .context_feature_library import (
    ContextFeatureLibrary,
    ContextFeatureNode,
    FeatureProfiler,
    feature_bucket_count,
    feature_complexity,
)


@dataclass(frozen=True)
class FeatureProposalConfig:
    max_offset: int = 32
    max_primitive_proposals: int = 6
    windows: tuple[int, ...] = (8, 16, 32, 64)
    max_compositions: int = 2
    max_bucket_count: int = 1024
    smoothing: float = 0.5
    composition_mode: str = "folded"
    max_composition_rounds: int = 3
    adaptive_smoothing: bool = True
    reserve_exact_composition: bool = True
    include_zero_offset: bool = False

    def __post_init__(self):
        for name in (
            "max_offset", "max_primitive_proposals",
            "max_compositions", "max_bucket_count",
            "max_composition_rounds",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        windows = tuple(self.windows)
        if (not windows
                or any(type(item) is not int or item < 1 for item in windows)
                or list(windows) != sorted(set(windows))):
            raise ValueError("windows must be increasing positive integers")
        object.__setattr__(self, "windows", windows)
        if (isinstance(self.smoothing, bool)
                or not isinstance(self.smoothing, (int, float))
                or not isfinite(self.smoothing)
                or self.smoothing <= 0):
            raise ValueError("smoothing must be positive and finite")
        if self.composition_mode not in ("product", "folded"):
            raise ValueError("composition_mode must be product or folded")
        if type(self.adaptive_smoothing) is not bool:
            raise ValueError("adaptive_smoothing must be a bool")
        if type(self.reserve_exact_composition) is not bool:
            raise ValueError("reserve_exact_composition must be a bool")
        if type(self.include_zero_offset) is not bool:
            raise ValueError("include_zero_offset must be a bool")


def feature_expression(library, node) -> str:
    """Render a feature node as a readable composition expression."""
    if node.kind != "pair_compose":
        return node.feature_id
    left = library.get(
        node.params["left"]["feature_id"],
        node.params["left"]["version"],
    )
    right = library.get(
        node.params["right"]["feature_id"],
        node.params["right"]["version"],
    )
    mode = node.params.get("mode", "product")
    return (
        f"pair_{mode}("
        f"{feature_expression(library, left)}, "
        f"{feature_expression(library, right)})"
    )


@dataclass
class FeatureProposal:
    feature_id: str
    kind: str
    params: dict
    operator: str
    trigger: str
    parents: tuple[tuple[str, int], ...] = ()
    level: int = 1
    version: int = 1
    bucket_count: int = 0
    discovery_score: float = 0.0
    raw_discovery_score: float = 0.0
    size_penalty: float = 0.0
    complexity: dict | None = None
    discovery_rank: int = 0
    selected: bool = False
    node: ContextFeatureNode | None = None
    validation_gains: list[float] = field(default_factory=list)
    status: str = "proposed"
    rejection_reason: str | None = None
    expression: str | None = None

    def summary(self) -> dict:
        return {
            "feature_key": f"{self.feature_id}@{self.version}",
            "feature_id": self.feature_id,
            "version": self.version,
            "level": self.level,
            "kind": self.kind,
            "bucket_count": self.bucket_count,
            "expression": self.expression,
            "params": dict(self.params),
            "operator": self.operator,
            "trigger": self.trigger,
            "parents": [list(item) for item in self.parents],
            "discovery_score": self.discovery_score,
            "raw_discovery_score": self.raw_discovery_score,
            "size_penalty": self.size_penalty,
            "complexity": (
                dict(self.complexity)
                if self.complexity is not None else None
            ),
            "discovery_rank": self.discovery_rank,
            "selected": self.selected,
            "validation_gains": list(self.validation_gains),
            "status": self.status,
            "rejection_reason": self.rejection_reason,
            "registered_metadata": (
                dict(self.node.metadata)
                if self.node is not None else None
            ),
        }


class FeatureProposalEngine:
    def __init__(
        self, library: ContextFeatureLibrary, profiler: FeatureProfiler,
        *, vocab_size: int | None = None,
        config: FeatureProposalConfig | None = None,
    ):
        if not isinstance(library, ContextFeatureLibrary):
            raise TypeError("library must be ContextFeatureLibrary")
        if not isinstance(profiler, FeatureProfiler):
            raise TypeError("profiler must be FeatureProfiler")
        self.library = library
        self.profiler = profiler
        self.vocab_size = (
            profiler.vocab_size if vocab_size is None else int(vocab_size)
        )
        if self.vocab_size != profiler.vocab_size:
            raise ValueError(
                "vocab_size must match profiler.vocab_size"
            )
        self.config = config or FeatureProposalConfig()
        if self.library.vocab_size is None:
            self.library.vocab_size = self.vocab_size
        elif self.library.vocab_size != self.vocab_size:
            raise ValueError(
                "feature library vocab_size mismatches profiler"
            )
        self.history: list[FeatureProposal] = []
        self.composition_decisions: list[dict] = []
        self._attempted_pairs: set[tuple[str, str]] = set()

    def _score(self, node: ContextFeatureNode, train, val) -> float:
        train = np.asarray(train, dtype=np.int64).reshape(-1)
        val = np.asarray(val, dtype=np.int64).reshape(-1)
        buckets_train = self.profiler.buckets(train, node)
        buckets_val = self.profiler.buckets(val, node)
        targets_train = train[1:1 + len(buckets_train)]
        targets_val = val[1:1 + len(buckets_val)]
        valid_train = (targets_train > 0) & (
            targets_train < self.vocab_size
        )
        valid_val = (targets_val > 0) & (targets_val < self.vocab_size)
        if not np.any(valid_train) or not np.any(valid_val):
            return 0.0
        bucket_count = self.profiler.bucket_count(node)
        vocab = self.vocab_size
        train_idx = np.nonzero(valid_train)[0]
        val_idx = np.nonzero(valid_val)[0]
        train_targets = targets_train[train_idx]
        val_targets = targets_val[val_idx]
        train_buckets = buckets_train[train_idx]
        val_buckets = buckets_val[val_idx]
        global_counts = np.bincount(
            train_targets, minlength=vocab,
        ).astype(np.float64)
        global_counts[0] = 0.0
        global_total = float(global_counts.sum())
        if global_total <= 0:
            return 0.0
        global_prior = global_counts / global_total
        counts = np.zeros((bucket_count, vocab), dtype=np.float32)
        np.add.at(counts, (train_buckets, train_targets), 1.0)
        counts[:, 0] = 0.0
        bucket_totals = counts.sum(axis=1, dtype=np.float64)
        smoothing = self.config.smoothing
        if self.config.adaptive_smoothing:
            # A total pseudo-count of 0.5 is far too small for hundreds of
            # sparse categorical buckets: every validation target that missed
            # the training bucket gets an extreme NLL penalty.  Scale the
            # prior strength with the vocabulary so high-cardinality raw
            # operators can be compared fairly with low-cardinality ones.
            smoothing *= max(1.0, float(vocab) / 8.0)
        probabilities = (
            counts.astype(np.float64)
            + smoothing * global_prior[None, :]
        ) / (bucket_totals[:, None] + smoothing)
        # Unseen buckets back off to the global prior.
        seen = bucket_totals > 0
        probabilities[~seen] = global_prior
        chosen = probabilities[val_buckets, val_targets]
        baseline = global_prior[val_targets]
        baseline_nll = float(-np.mean(np.log(np.maximum(baseline, 1e-12))))
        model_nll = float(-np.mean(np.log(np.maximum(chosen, 1e-12))))
        return baseline_nll - model_nll

    def _rank(self, proposals, stream_train, stream_val, top_k: int, trigger):
        for proposal in proposals:
            node = proposal.node
            if node is None:
                continue
            proposal.level = node.level
            proposal.version = node.version
            proposal.bucket_count = self.profiler.bucket_count(node)
            raw_score = self._score(node, stream_train, stream_val)
            complexity = feature_complexity(
                node, self.library, self.vocab_size,
            )
            penalty = self.library.size_penalty.penalty(complexity)
            proposal.raw_discovery_score = raw_score
            proposal.size_penalty = penalty
            proposal.complexity = complexity.to_dict()
            proposal.discovery_score = raw_score - penalty
            proposal.trigger = trigger
        proposals.sort(
            key=lambda item: (-item.discovery_score, item.feature_id),
        )
        for rank, proposal in enumerate(proposals, 1):
            proposal.discovery_rank = rank
        if (
            trigger == "active_composition"
            and self.config.reserve_exact_composition
            and proposals
        ):
            compact = [
                proposal for proposal in proposals
                if proposal.node is not None
                and int(proposal.node.metadata.get(
                    "raw_bucket_count", proposal.bucket_count,
                )) <= self.config.max_bucket_count
            ]
            if compact:
                reserve = compact[0]
                chosen = [reserve] + [
                    proposal for proposal in proposals
                    if proposal is not reserve
                ][:max(top_k - 1, 0)]
                selected = sorted(
                    chosen, key=lambda item: item.discovery_rank,
                )
                selection_policy = "reserve_exact"
            else:
                selected = proposals[:top_k]
                selection_policy = "score"
        else:
            selected = proposals[:top_k]
            selection_policy = "score"
        # Publish the batch atomically. Registration mutates only new nodes.
        staging = copy(self.library)
        staging._nodes = self.library._nodes.copy()
        staging._latest = self.library._latest.copy()
        selected_ids = {id(proposal) for proposal in selected}
        for proposal in selected:
            proposal.selected = True
            node = proposal.node
            if node is None:
                continue
            node.metadata.update({
                "proposed_by": proposal.operator,
                "trigger": proposal.trigger,
                "parents": [list(item) for item in proposal.parents],
                "discovery_score": proposal.discovery_score,
                "raw_discovery_score": proposal.raw_discovery_score,
                "size_penalty": proposal.size_penalty,
                "complexity": (
                    dict(proposal.complexity)
                    if proposal.complexity is not None else None
                ),
                "bucket_count": proposal.bucket_count,
                "discovery_rank": proposal.discovery_rank,
                "selection_policy": selection_policy,
            })
            staging.register(node)
            proposal.status = node.status
        self.library._nodes, self.library._latest = staging._nodes, staging._latest
        for proposal in proposals:
            if id(proposal) in selected_ids:
                continue
            if proposal.status == "proposed":
                proposal.status = "not_selected"
                proposal.rejection_reason = "selection_budget"
        self.history.extend(proposals)
        return proposals

    def propose_primitives(self, train_stream, val_stream):
        candidates = []
        first_offset = 0 if self.config.include_zero_offset else 1
        for offset in range(first_offset, self.config.max_offset + 1):
            node = ContextFeatureNode(
                f"offset_scan_{offset}", "symbol_offset",
                {"offset": offset}, level=2,
            )
            candidates.append(FeatureProposal(
                node.feature_id, node.kind, dict(node.params),
                operator="offset_scan", trigger="context_scan", node=node,
            ))
        for window in self.config.windows:
            fractions = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0)
            buckets = tuple(sorted({
                max(2, int(round(window * fraction)))
                for fraction in fractions
            }))
            params = {"window": window, "buckets": buckets}
            node = ContextFeatureNode(
                f"window_diversity_{window}", "window_diversity",
                params, level=2,
            )
            candidates.append(FeatureProposal(
                node.feature_id, node.kind, dict(node.params),
                operator="window_scan", trigger="context_scan", node=node,
            ))
        primitives = [
            ("segment_start", "segment_start", {}, 2),
            ("segment_length", "segment_length", {"buckets": (4, 8, 16, 32)}, 2),
            (
                "symbol_recency", "symbol_recency",
                {"max_distance": 64, "buckets": (1, 2, 4, 8, 16, 32)}, 2,
            ),
            ("segment_dominant", "segment_dominant", {}, 2),
            (
                "suffix_recency_2", "suffix_recency",
                {
                    "order": 2, "max_distance": 128,
                    "buckets": (1, 2, 4, 8, 16, 32, 64),
                }, 3,
            ),
        ]
        for feature_id, kind, params, level in primitives:
            if any(
                item.feature_id == feature_id for item in candidates
            ):
                continue
            node = ContextFeatureNode(feature_id, kind, params, level=level)
            candidates.append(FeatureProposal(
                feature_id, kind, dict(params),
                operator="structure_scan", trigger="context_scan", node=node,
            ))
        # Repeat scans advance to previously unassessed primitives.
        candidates = [candidate for candidate in candidates
                      if self.library.next_version(candidate.feature_id) == 1]
        return self._rank(
            candidates, train_stream, val_stream,
            self.config.max_primitive_proposals, trigger="context_scan",
        )

    def propose_compositions(
        self, active_nodes, train_stream, val_stream, *,
        round_index: int = 1,
    ):
        if type(round_index) is not int or round_index < 1:
            raise ValueError("round_index must be a positive integer")
        active = tuple({node.key: node for node in active_nodes}.values())
        eligible = []
        skipped = []
        decisions = []
        mode = self.config.composition_mode
        for left, right in combinations(active, 2):
            feature_id = f"compose_{left.feature_id}_{right.feature_id}"
            if left.version != 1 or right.version != 1:
                feature_id += f"@{left.version}.{right.version}"
            pair_key = tuple(sorted((left.key, right.key)))
            expression = (
                f"pair_{mode}("
                f"{feature_expression(self.library, left)}, "
                f"{feature_expression(self.library, right)})"
            )
            if pair_key in self._attempted_pairs:
                decisions.append({
                    "round": round_index,
                    "feature_id": feature_id,
                    "parents": [left.key, right.key],
                    "expression": expression,
                    "status": "skipped",
                    "rejection_reason": "already_attempted",
                    "bucket_count": 0,
                })
                continue
            left_ancestors = set(left.metadata.get("ancestor_keys", ()))
            right_ancestors = set(right.metadata.get("ancestor_keys", ()))
            if (
                left.key == right.key
                or right.key in left_ancestors
                or left.key in right_ancestors
            ):
                decisions.append({
                    "round": round_index,
                    "feature_id": feature_id,
                    "parents": [left.key, right.key],
                    "expression": expression,
                    "status": "skipped",
                    "rejection_reason": "ancestor_relation",
                    "bucket_count": 0,
                })
                continue
            params = {
                "left": {
                    "feature_id": left.feature_id,
                    "version": left.version,
                },
                "right": {
                    "feature_id": right.feature_id,
                    "version": right.version,
                },
                "max_buckets": self.config.max_bucket_count,
                "mode": mode,
            }
            parents = (
                (left.feature_id, left.version),
                (right.feature_id, right.version),
            )
            level = max(left.level, right.level) + 1
            left_count = feature_bucket_count(
                left, self.vocab_size, self.library,
            )
            right_count = feature_bucket_count(
                right, self.vocab_size, self.library,
            )
            raw_count = left_count * right_count
            if mode == "product" and raw_count > self.config.max_bucket_count:
                skipped.append(FeatureProposal(
                    feature_id, "pair_compose", params,
                    operator="pair_compose", trigger="active_composition",
                    parents=parents, level=level, version=1,
                    bucket_count=raw_count, status="skipped",
                    rejection_reason=(
                        f"bucket_budget_exceeded:"
                        f"{raw_count}>{self.config.max_bucket_count}"
                    ),
                    expression=expression,
                ))
                decisions.append({
                    "round": round_index,
                    "feature_id": feature_id,
                    "parents": [left.key, right.key],
                    "expression": expression,
                    "raw_bucket_count": raw_count,
                    "bucket_count": raw_count,
                    "mode": mode,
                    "status": "skipped",
                    "rejection_reason": (
                        f"bucket_budget_exceeded:"
                        f"{raw_count}>{self.config.max_bucket_count}"
                    ),
                })
                continue
            count = (
                min(raw_count, self.config.max_bucket_count)
                if mode == "folded" else raw_count
            )
            node = ContextFeatureNode(
                feature_id, "pair_compose", params, level=level,
            )
            depth = 1 + max(
                int(left.metadata.get("composition_depth", 0)),
                int(right.metadata.get("composition_depth", 0)),
            )
            ancestor_keys = sorted(
                left_ancestors | right_ancestors | {left.key, right.key}
            )
            node.metadata.update({
                "composition_round": round_index,
                "composition_depth": depth,
                "composition_mode": mode,
                "raw_bucket_count": raw_count,
                "expression": expression,
                "ancestor_keys": ancestor_keys,
            })
            eligible.append(FeatureProposal(
                feature_id, node.kind, dict(node.params),
                operator="pair_compose", trigger="active_composition",
                parents=parents, level=node.level, version=node.version,
                bucket_count=count, node=node, expression=expression,
            ))
            decisions.append({
                "round": round_index,
                "feature_id": feature_id,
                "parents": [left.key, right.key],
                "expression": expression,
                "raw_bucket_count": raw_count,
                "bucket_count": count,
                "mode": mode,
                "status": "proposed",
                "rejection_reason": None,
            })
        ranked = self._rank(
            eligible, train_stream, val_stream,
            self.config.max_compositions, trigger="active_composition",
        )
        for item in ranked:
            if not item.selected:
                continue
            parents = [self.library.get(*ref) for ref in item.parents]
            self._attempted_pairs.add(tuple(sorted(p.key for p in parents)))
            for parent in parents:
                reuse = parent.metadata.setdefault("reuse_as_parent", [])
                reuse.append({"round": round_index, "child": item.feature_id,
                              "trigger": "active_composition"})
                parent.metadata["reuse_count"] = len(reuse)
        by_id = {item.feature_id: item for item in eligible}
        for decision in decisions:
            proposal = by_id.get(decision["feature_id"])
            if proposal is not None:
                decision["selected"] = proposal.selected
                decision["discovery_rank"] = proposal.discovery_rank
                decision["status"] = proposal.status
                decision["rejection_reason"] = proposal.rejection_reason
        self.composition_decisions.extend(decisions)
        return ranked + skipped

    def run_composition_rounds(
        self, train_stream, val_stream, validate, *,
        max_rounds: int | None = None,
    ):
        if not callable(validate):
            raise TypeError("validate must be callable")
        rounds = (
            self.config.max_composition_rounds
            if max_rounds is None else max_rounds
        )
        if type(rounds) is not int or rounds < 1:
            raise ValueError("max_rounds must be a positive integer")
        results = []
        for round_index in range(1, rounds + 1):
            active_before = self.library.active_nodes()
            keys_before = {node.key for node in active_before}
            proposals = self.propose_compositions(
                active_before, train_stream, val_stream,
                round_index=round_index,
            )
            assessed = []
            for proposal in proposals:
                if proposal.selected and proposal.node is not None:
                    record = validate(proposal, round_index)
                    assessed.append({
                        "feature_key": proposal.node.key,
                        "status": proposal.status,
                        "rejection_reason": proposal.rejection_reason,
                        "record": record,
                    })
                else:
                    assessed.append({
                        "feature_key": (
                            proposal.node.key
                            if proposal.node is not None
                            else f"{proposal.feature_id}@{proposal.version}"
                        ),
                        "status": proposal.status,
                        "rejection_reason": proposal.rejection_reason,
                        "record": None,
                    })
            active_after = self.library.active_nodes()
            promoted = [
                node.key for node in active_after
                if node.key not in keys_before
            ]
            decisions = [
                dict(decision)
                for decision in self.composition_decisions
                if decision["round"] == round_index
            ]
            stopped_reason = None
            if not proposals:
                stopped_reason = "no_new_composition_candidates"
            elif not promoted and not any(p.rejection_reason == "selection_budget" for p in proposals):
                stopped_reason = "no_promoted_compositions"
            elif round_index == rounds:
                stopped_reason = "max_rounds_reached"
            results.append({
                "round": round_index,
                "active_before": sorted(keys_before),
                "decisions": decisions,
                "proposal_summaries": [
                    proposal.summary() for proposal in proposals
                ],
                "assessed": assessed,
                "active_after": sorted(
                    node.key for node in active_after
                ),
                "promoted": promoted,
                "stopped_reason": stopped_reason,
            })
            if stopped_reason is not None:
                break
        return results
