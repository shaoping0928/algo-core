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
    FeatureContentGate,
    FeatureProfiler,
    discover_anchor_tokens,
    discover_symbol_classes,
    feature_bucket_count,
    feature_complexity,
)


def _fast_partition_nmi(left: np.ndarray, right: np.ndarray) -> float:
    """Fast vectorized normalized mutual information between two discrete bucket arrays."""
    a = np.asarray(left, dtype=np.int64).reshape(-1)
    b = np.asarray(right, dtype=np.int64).reshape(-1)
    n = min(len(a), len(b))
    if n == 0:
        return 1.0
    a, b = a[:n], b[:n]
    _, inv_a, cnt_a = np.unique(a, return_inverse=True, return_counts=True)
    _, inv_b, cnt_b = np.unique(b, return_inverse=True, return_counts=True)
    pa = cnt_a.astype(np.float64) / float(n)
    pb = cnt_b.astype(np.float64) / float(n)
    ha = float(-np.sum(pa * np.log(np.maximum(pa, 1e-12))))
    hb = float(-np.sum(pb * np.log(np.maximum(pb, 1e-12))))
    if ha <= 1e-12 and hb <= 1e-12:
        return 1.0
    if ha <= 1e-12 or hb <= 1e-12:
        return 0.0
    nb = len(cnt_b)
    joint_keys = inv_a * nb + inv_b
    uniq_j, cnt_j = np.unique(joint_keys, return_counts=True)
    pj = cnt_j.astype(np.float64) / float(n)
    hj = float(-np.sum(pj * np.log(np.maximum(pj, 1e-12))))
    mi = max(0.0, ha + hb - hj)
    return float(max(0.0, min(1.0, mi / np.sqrt(ha * hb))))


@dataclass(frozen=True)
class FeatureProposalConfig:
    max_offset: int = 32
    max_primitive_proposals: int = 6
    windows: tuple[int, ...] = (8, 16, 32, 64)
    max_compositions: int = 2
    max_bucket_count: int = 1024
    smoothing: float = 0.5
    conditional_smoothing: float = 5.0
    composition_mode: str = "folded"
    max_composition_rounds: int = 3
    adaptive_smoothing: bool = True
    reserve_exact_composition: bool = True
    include_zero_offset: bool = False
    include_symbol_classes: bool = False
    class_min_similarity: float = 0.82
    class_max_offset: int = 4
    include_anchor_features: bool = False
    max_anchors: int = 4
    anchor_max_distance: int = 16
    anchor_occurrences: tuple[int, ...] = (1, 2)
    anchor_slot_offsets: tuple[int, ...] = (-1, 1)
    pre_content_gate: FeatureContentGate | None = None
    dedup_nmi: float | None = None
    external_signals: tuple[tuple[str, int], ...] = ()
    external_signal_lags: tuple[int, ...] = (0,)
    include_surface_primitives: bool = True

    def __post_init__(self):
        for name in (
            "max_offset", "max_primitive_proposals",
            "max_compositions", "max_bucket_count",
            "max_composition_rounds", "class_max_offset",
            "max_anchors", "anchor_max_distance",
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
        anchor_occ = tuple(self.anchor_occurrences)
        if not anchor_occ or any(type(item) is not int or item < 1 for item in anchor_occ):
            raise ValueError("anchor_occurrences must be positive integers")
        object.__setattr__(self, "anchor_occurrences", anchor_occ)
        anchor_off = tuple(self.anchor_slot_offsets)
        if not anchor_off or any(type(item) is not int for item in anchor_off):
            raise ValueError("anchor_slot_offsets must be integers")
        object.__setattr__(self, "anchor_slot_offsets", anchor_off)
        if (isinstance(self.smoothing, bool)
                or not isinstance(self.smoothing, (int, float))
                or not isfinite(self.smoothing)
                or self.smoothing <= 0):
            raise ValueError("smoothing must be positive and finite")
        if (isinstance(self.conditional_smoothing, bool)
                or not isinstance(self.conditional_smoothing, (int, float))
                or not isfinite(self.conditional_smoothing)
                or self.conditional_smoothing <= 0):
            raise ValueError("conditional_smoothing must be positive and finite")
        if self.pre_content_gate is not None and not isinstance(self.pre_content_gate, FeatureContentGate):
            raise TypeError("pre_content_gate must be FeatureContentGate or None")
        if self.dedup_nmi is not None and (
            isinstance(self.dedup_nmi, bool)
            or not isinstance(self.dedup_nmi, (int, float))
            or not isfinite(self.dedup_nmi)
            or not 0.0 < float(self.dedup_nmi) <= 1.0
        ):
            raise ValueError("dedup_nmi must be in (0, 1] or None")
        if (isinstance(self.class_min_similarity, bool)
                or not isinstance(self.class_min_similarity, (int, float))
                or not isfinite(self.class_min_similarity)
                or not 0.0 <= float(self.class_min_similarity) <= 1.0):
            raise ValueError("class_min_similarity must be in [0, 1]")
        if self.composition_mode not in ("product", "folded"):
            raise ValueError("composition_mode must be product or folded")
        for flag in (
            "adaptive_smoothing", "reserve_exact_composition",
            "include_zero_offset", "include_symbol_classes",
            "include_anchor_features", "include_surface_primitives",
        ):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{flag} must be a bool")
        ext_sigs = tuple((str(name), int(nb)) for name, nb in self.external_signals)
        for name, nb in ext_sigs:
            if not name or nb < 1:
                raise ValueError("external_signals entries must be (nonempty_name, positive_int)")
        object.__setattr__(self, "external_signals", ext_sigs)
        ext_lags = tuple(int(lg) for lg in self.external_signal_lags)
        if not ext_lags or any(lg < 0 for lg in ext_lags):
            raise ValueError("external_signal_lags must be nonnegative integers")
        object.__setattr__(self, "external_signal_lags", ext_lags)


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
    """Rank features on next-token targets, optionally masked by the caller.

    Each target array has one entry per prediction (len(stream) - 1).
    A zero target excludes that row without removing its input from the context.
    This distinguishes document separators from unknown tokens within a document.
    """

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
        self._rejected_primitives: set[str] = set()

    @staticmethod
    def _targets(stream, targets):
        stream = np.asarray(stream, dtype=np.int64).reshape(-1)
        if targets is None:
            return stream[1:]
        targets = np.asarray(targets, dtype=np.int64)
        if targets.shape != stream[1:].shape:
            raise ValueError("targets must contain one entry per next-token prediction")
        return targets

    def _valid_rows(self, targets):
        return np.flatnonzero((targets > 0) & (targets < self.vocab_size))

    def _precompute_base(
        self, train, val, base_train_logits, base_val_logits, *,
        train_targets=None, val_targets=None,
    ):
        if base_train_logits is None or base_val_logits is None:
            return None
        train_idx = self._valid_rows(self._targets(train, train_targets))
        val_targets = self._targets(val, val_targets)
        val_idx = self._valid_rows(val_targets)
        if not len(train_idx) or not len(val_idx):
            return None
        b_tr = np.asarray(base_train_logits, dtype=np.float32)[train_idx]
        b_va = np.asarray(base_val_logits, dtype=np.float32)[val_idx]
        sh_tr = b_tr - b_tr.max(axis=1, keepdims=True)
        exp_tr = np.exp(np.clip(sh_tr, -30.0, 0.0))
        p_tr = exp_tr / np.maximum(exp_tr.sum(axis=1, keepdims=True), 1e-12)
        sh_va = b_va - b_va.max(axis=1, keepdims=True)
        exp_va = np.exp(np.clip(sh_va, -30.0, 0.0))
        p_va = exp_va / np.maximum(exp_va.sum(axis=1, keepdims=True), 1e-12)
        val_targets = val_targets[val_idx]
        rows_va = np.arange(len(val_idx))
        base_nll = float(-np.mean(np.log(np.maximum(p_va[rows_va, val_targets], 1e-12))))
        return (train_idx, val_idx, p_tr, b_va, base_nll)

    def _score(
        self, node: ContextFeatureNode, train, val, *,
        base_train_logits=None, base_val_logits=None,
        train_targets=None, val_targets=None,
        _base_cache=None,
    ) -> float:
        train_targets = self._targets(train, train_targets)
        val_targets = self._targets(val, val_targets)
        if _base_cache is None:
            _base_cache = self._precompute_base(
                train, val, base_train_logits, base_val_logits,
                train_targets=train_targets, val_targets=val_targets,
            )
        if _base_cache is not None:
            train_idx, val_idx = _base_cache[:2]
        else:
            train_idx = self._valid_rows(train_targets)
            val_idx = self._valid_rows(val_targets)
        if not len(train_idx) or not len(val_idx):
            return 0.0
        bucket_count = self.profiler.bucket_count(node)
        vocab = self.vocab_size
        train_targets = train_targets[train_idx]
        val_targets = val_targets[val_idx]
        train_buckets = self.profiler.buckets(train, node)[train_idx]
        val_buckets = self.profiler.buckets(val, node)[val_idx]
        global_counts = np.bincount(
            train_targets, minlength=vocab,
        ).astype(np.float64)
        global_counts[0] = 0.0
        global_total = float(global_counts.sum())
        if global_total <= 0:
            return 0.0
        global_prior = global_counts / global_total
        flat_idx = train_buckets.astype(np.int64) * vocab + train_targets.astype(np.int64)
        counts = np.bincount(
            flat_idx, minlength=bucket_count * vocab,
        ).reshape(bucket_count, vocab).astype(np.float64)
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
        if _base_cache is not None:
            _, _, p_tr, b_va, base_nll = _base_cache
            # Exact vectorized group-sum via sort + reduceat (avoids slow scalar add.at).
            order = np.argsort(train_buckets, kind="mergesort")
            sorted_b = train_buckets[order]
            unique_b, start_idx = np.unique(sorted_b, return_index=True)
            expected = np.zeros((bucket_count, vocab), dtype=np.float64)
            expected[unique_b] = np.add.reduceat(p_tr[order], start_idx, axis=0)
            # Symmetric absolute cell pseudo-count shrinks unseen vocab columns
            # and low-count (bucket, target) cells conservatively toward 0.0,
            # and compares against a matched 1-bucket constant calibration bias
            # so dead/constant features always score 0.0.
            tau = float(self.config.conditional_smoothing)
            delta = np.log(
                (counts + tau) / (expected + tau)
            ).astype(np.float32)
            delta[:, 0] = 0.0
            delta[bucket_totals <= 0] = 0.0
            global_exp = expected.sum(axis=0)
            const_delta = np.log(
                (global_counts + tau) / (global_exp + tau)
            ).astype(np.float32)
            const_delta[0] = 0.0
            rows_va = np.arange(len(val_idx))
            const_va = b_va + const_delta[None, :]
            sh_b = const_va - const_va.max(axis=1, keepdims=True)
            exp_b = np.exp(np.clip(sh_b, -30.0, 0.0))
            p_b = exp_b / np.maximum(exp_b.sum(axis=1, keepdims=True), 1e-12)
            const_nll = float(-np.mean(np.log(np.maximum(p_b[rows_va, val_targets], 1e-12))))
            cand_va = b_va + delta[val_buckets]
            sh_c = cand_va - cand_va.max(axis=1, keepdims=True)
            exp_c = np.exp(np.clip(sh_c, -30.0, 0.0))
            p_c = exp_c / np.maximum(exp_c.sum(axis=1, keepdims=True), 1e-12)
            cand_nll = float(-np.mean(np.log(np.maximum(p_c[rows_va, val_targets], 1e-12))))
            return const_nll - cand_nll
        probabilities = (
            counts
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

    def _rank(
        self, proposals, stream_train, stream_val, top_k: int, trigger, *,
        base_train_logits=None, base_val_logits=None,
        train_targets=None, val_targets=None,
    ):
        # Keep the historical unmasked partition checks for plain streams.
        masked = train_targets is not None
        train_targets = self._targets(stream_train, train_targets)
        val_targets = self._targets(stream_val, val_targets)
        base_cache = self._precompute_base(
            stream_train, stream_val, base_train_logits, base_val_logits,
            train_targets=train_targets, val_targets=val_targets,
        )
        rows = self._valid_rows(train_targets) if masked else slice(None)
        gate = self.config.pre_content_gate
        dedup_nmi = self.config.dedup_nmi
        active_partitions: list[tuple[int, np.ndarray]] = []
        if dedup_nmi is not None:
            for active_node in self.library.active_nodes():
                active_partitions.append((
                    self.profiler.bucket_count(active_node),
                    self.profiler.buckets(stream_train, active_node)[rows],
                ))
        eligible: list[FeatureProposal] = []
        rejected: list[FeatureProposal] = []
        train_buckets_cache: dict[int, np.ndarray] = {}
        for proposal in proposals:
            node = proposal.node
            if node is None:
                continue
            proposal.level = node.level
            proposal.version = node.version
            proposal.bucket_count = self.profiler.bucket_count(node)
            proposal.trigger = trigger
            if gate is not None:
                audit = self.profiler.audit(stream_train, node, rows=rows)
                reason = gate.check(audit, None)
                if reason is not None:
                    proposal.status = "rejected"
                    proposal.rejection_reason = reason
                    if trigger == "context_scan":
                        self._rejected_primitives.add(proposal.feature_id)
                    rejected.append(proposal)
                    continue
            if dedup_nmi is not None:
                b_tr = self.profiler.buckets(stream_train, node)[rows]
                train_buckets_cache[id(proposal)] = b_tr
                dup = False
                for ref_bc, ref_b in active_partitions:
                    if ref_bc <= proposal.bucket_count and _fast_partition_nmi(b_tr, ref_b) >= float(dedup_nmi):
                        dup = True
                        break
                if dup:
                    proposal.status = "rejected"
                    proposal.rejection_reason = "redundant_partition"
                    if trigger == "context_scan":
                        self._rejected_primitives.add(proposal.feature_id)
                    rejected.append(proposal)
                    continue
            raw_score = self._score(
                node, stream_train, stream_val,
                base_train_logits=base_train_logits,
                base_val_logits=base_val_logits,
                train_targets=train_targets, val_targets=val_targets,
                _base_cache=base_cache,
            )
            complexity = feature_complexity(
                node, self.library, self.vocab_size,
            )
            penalty = self.library.size_penalty.penalty(complexity)
            proposal.raw_discovery_score = raw_score
            proposal.size_penalty = penalty
            proposal.complexity = complexity.to_dict()
            proposal.discovery_score = raw_score - penalty
            eligible.append(proposal)
        eligible.sort(
            key=lambda item: (-item.discovery_score, item.feature_id),
        )
        if dedup_nmi is not None and len(eligible) > 1:
            deduped: list[FeatureProposal] = []
            kept_partitions: list[tuple[int, np.ndarray]] = []
            for proposal in eligible:
                b_tr = train_buckets_cache[id(proposal)]
                dup = False
                for ref_bc, ref_b in kept_partitions:
                    if ref_bc <= proposal.bucket_count and _fast_partition_nmi(b_tr, ref_b) >= float(dedup_nmi):
                        dup = True
                        break
                if dup:
                    proposal.status = "rejected"
                    proposal.rejection_reason = "redundant_partition"
                    rejected.append(proposal)
                else:
                    kept_partitions.append((proposal.bucket_count, b_tr))
                    deduped.append(proposal)
            eligible = deduped
        for rank, proposal in enumerate(eligible, 1):
            proposal.discovery_rank = rank
        if (
            trigger == "active_composition"
            and self.config.reserve_exact_composition
            and eligible
        ):
            compact = [
                proposal for proposal in eligible
                if proposal.node is not None
                and int(proposal.node.metadata.get(
                    "raw_bucket_count", proposal.bucket_count,
                )) <= self.config.max_bucket_count
            ]
            if compact:
                reserve = compact[0]
                chosen = [reserve] + [
                    proposal for proposal in eligible
                    if proposal is not reserve
                ][:max(top_k - 1, 0)]
                selected = sorted(
                    chosen, key=lambda item: item.discovery_rank,
                )
                selection_policy = "reserve_exact"
            else:
                selected = eligible[:top_k]
                selection_policy = "score"
        else:
            selected = eligible[:top_k]
            selection_policy = "score"
        ordered_all = eligible + rejected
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
        for proposal in ordered_all:
            if id(proposal) in selected_ids:
                continue
            if proposal.status == "proposed":
                proposal.status = "not_selected"
                proposal.rejection_reason = "selection_budget"
        self.history.extend(ordered_all)
        return ordered_all

    def propose_primitives(
        self, train_stream, val_stream, *,
        base_train_logits=None, base_val_logits=None,
        train_targets=None, val_targets=None,
        top_k: int | None = None,
    ):
        candidates = []
        first_offset = 0 if self.config.include_zero_offset else 1
        for sig_name, num_buckets in self.config.external_signals:
            for lag in self.config.external_signal_lags:
                fid = f"sig_{sig_name}" if lag == 0 else f"sig_{sig_name}_lag{lag}"
                params = {
                    "signal_name": sig_name,
                    "num_buckets": int(num_buckets),
                    "lag": int(lag),
                }
                node = ContextFeatureNode(fid, "external_signal", params, level=2)
                candidates.append(FeatureProposal(
                    node.feature_id, node.kind, dict(node.params),
                    operator="signal_scan", trigger="context_scan", node=node,
                ))
        if self.config.include_surface_primitives:
            for offset in range(first_offset, self.config.max_offset + 1):
                node = ContextFeatureNode(
                    f"offset_scan_{offset}", "symbol_offset",
                    {"offset": offset}, level=2,
                )
                candidates.append(FeatureProposal(
                    node.feature_id, node.kind, dict(node.params),
                    operator="offset_scan", trigger="context_scan", node=node,
                ))
            if self.config.include_symbol_classes:
                class_map, num_classes = discover_symbol_classes(
                    train_stream, self.vocab_size,
                    min_similarity=self.config.class_min_similarity,
                )
                if num_classes > 1:
                    class_end = min(self.config.class_max_offset, self.config.max_offset)
                    for offset in range(first_offset, class_end + 1):
                        params = {
                            "offset": offset,
                            "class_map": class_map,
                            "num_classes": num_classes,
                        }
                        node = ContextFeatureNode(
                            f"class_offset_{offset}", "symbol_class_offset",
                            params, level=2,
                        )
                        candidates.append(FeatureProposal(
                            node.feature_id, node.kind, dict(node.params),
                            operator="class_scan", trigger="context_scan", node=node,
                        ))
            if self.config.include_anchor_features:
                anchors = discover_anchor_tokens(
                    train_stream, self.vocab_size,
                    max_anchors=self.config.max_anchors,
                )
                for anchor in anchors:
                    dist_params = {
                        "anchor": int(anchor),
                        "max_distance": int(self.config.anchor_max_distance),
                    }
                    dist_node = ContextFeatureNode(
                        f"anchor_dist_{anchor}", "anchor_distance",
                        dist_params, level=2,
                    )
                    candidates.append(FeatureProposal(
                        dist_node.feature_id, dist_node.kind, dict(dist_node.params),
                        operator="anchor_scan", trigger="context_scan", node=dist_node,
                    ))
                    for occ in self.config.anchor_occurrences:
                        for slot_off in self.config.anchor_slot_offsets:
                            tag = f"p{slot_off}" if slot_off >= 0 else f"m{abs(slot_off)}"
                            slot_params = {
                                "anchor": int(anchor),
                                "occurrence": int(occ),
                                "slot_offset": int(slot_off),
                            }
                            slot_node = ContextFeatureNode(
                                f"anchor_slot_{anchor}_o{occ}_{tag}", "anchor_slot",
                                slot_params, level=2,
                            )
                            candidates.append(FeatureProposal(
                                slot_node.feature_id, slot_node.kind, dict(slot_node.params),
                                operator="anchor_scan", trigger="context_scan", node=slot_node,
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
        candidates = [
            candidate for candidate in candidates
            if self.library.next_version(candidate.feature_id) == 1
            and candidate.feature_id not in self._rejected_primitives
        ]
        return self._rank(
            candidates, train_stream, val_stream,
            self.config.max_primitive_proposals if top_k is None else int(top_k),
            trigger="context_scan",
            base_train_logits=base_train_logits,
            base_val_logits=base_val_logits,
            train_targets=train_targets, val_targets=val_targets,
        )

    def propose_compositions(
        self, active_nodes, train_stream, val_stream, *,
        round_index: int = 1,
        base_train_logits=None, base_val_logits=None,
        train_targets=None, val_targets=None,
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
            base_train_logits=base_train_logits,
            base_val_logits=base_val_logits,
            train_targets=train_targets, val_targets=val_targets,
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
        train_targets=None, val_targets=None,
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
                train_targets=train_targets, val_targets=val_targets,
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
