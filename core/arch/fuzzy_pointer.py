"""Fuzzy regional pointer retrieval with candidate rationality scoring.

This layer is opt-in.  It keeps exact pointer rules available as strong
candidates or verifiers while adding:

* coarse region activation over compressed tree summaries;
* candidate extraction from elements in the active regions;
* structured compatibility and empirical outcome-based scoring;
* baseline fallback when candidates are ambiguous or unsupported.

The original ``ReferenceTreeMemory`` remains authoritative: regions hold node
handles into the persistent tree and original contents stay expandable.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from math import isclose, isfinite

import numpy as np

from .memory_nodes import MemoryGraph, MemoryNode
from .memory_runtime import MemoryRuntime
from .pointer_search import PointerSearch
from .rationality import (
    CandidateScore,
    ContextProfile,
    RationalityScorer,
    StructuredScore,
    aggregate_profiles,
    profile_affinity,
)
from .reference_memory import ReferenceRuleController, ReferenceTreeMemory


PROFILE_METADATA_KEY = "fuzzy_profile"
_SCOPE_COUNTER = count(1)


def _values_equal(left, right) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(left), np.asarray(right)))
        except (TypeError, ValueError):
            return False
    try:
        result = left == right
        if isinstance(result, np.ndarray):
            return bool(result.all())
        return bool(result)
    except (TypeError, ValueError):
        return False


def default_loss(prediction, actual) -> float:
    """Generic next-content loss: exact equality, or MSE for arrays."""
    if isinstance(prediction, np.ndarray) or isinstance(actual, np.ndarray):
        try:
            predicted = np.asarray(prediction, dtype=float)
            observed = np.asarray(actual, dtype=float)
            if predicted.shape != observed.shape:
                return 1.0
            return float(np.mean((predicted - observed) ** 2))
        except (TypeError, ValueError):
            pass
    return 0.0 if _values_equal(prediction, actual) else 1.0


@dataclass(frozen=True)
class FuzzyPointerConfig:
    max_regions: int = 4
    max_nodes: int = 128
    max_content_items: int = 1024
    max_candidates: int = 16
    use_exact: bool = True
    use_experience: bool = True
    use_node_experience: bool = True
    score_bins: int = 3
    table_capacity: int = 256
    node_capacity: int = 256
    prior_strength: float = 1.0
    adoption_threshold: float = 0.5

    def __post_init__(self):
        for name in (
            "max_regions", "max_nodes", "max_content_items", "max_candidates",
            "score_bins", "table_capacity", "node_capacity",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("use_exact", "use_experience", "use_node_experience"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if (isinstance(self.prior_strength, bool)
                or not isinstance(self.prior_strength, (int, float))
                or not isfinite(self.prior_strength)
                or self.prior_strength <= 0):
            raise ValueError("prior_strength must be positive and finite")
        if (isinstance(self.adoption_threshold, bool)
                or not isinstance(self.adoption_threshold, (int, float))
                or not isfinite(self.adoption_threshold)
                or not 0.0 <= self.adoption_threshold <= 1.0):
            raise ValueError("adoption_threshold must be in [0, 1]")


@dataclass(frozen=True)
class Region:
    node_id: int
    score: float
    path: tuple[int, ...] = ()


@dataclass(frozen=True)
class PointerCandidate:
    content: object
    profile: ContextProfile | None = None
    node_id: int | None = None
    region_score: float = 0.0
    source_kind: str = "element"
    exact: bool = False
    path: tuple[int, ...] = ()
    node_key: object | None = None

    def __post_init__(self):
        if not isinstance(self.source_kind, str) or not self.source_kind:
            raise ValueError("source_kind must be a nonempty string")
        if type(self.exact) is not bool:
            raise ValueError("exact must be a boolean")
        if (isinstance(self.region_score, bool)
                or not isinstance(self.region_score, (int, float))
                or not isfinite(self.region_score)):
            raise ValueError("region_score must be finite")
        if self.node_key is not None:
            hash(self.node_key)
        score = max(0.0, min(1.0, float(self.region_score)))
        object.__setattr__(self, "region_score", score)


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: PointerCandidate
    score: CandidateScore
    signature: tuple = ()


@dataclass(frozen=True)
class FuzzyPrediction:
    value: object = None
    candidate: PointerCandidate | None = None
    score: CandidateScore | None = None
    reason: str = "no_candidate"
    regions: tuple[Region, ...] = ()
    scored: tuple[ScoredCandidate, ...] = ()


@dataclass(frozen=True)
class FuzzyObservation:
    settled: int = 0
    updated: bool = False
    reason: str = ""


class FuzzyReferenceController:
    """Opt-in soft pointer index over a bounded compressed memory tree."""

    def __init__(
        self,
        runtime: MemoryRuntime | None = None,
        *,
        exact: ReferenceRuleController | None = None,
        tree: ReferenceTreeMemory | None = None,
        scorer: RationalityScorer | None = None,
        config: FuzzyPointerConfig | None = None,
        loss=None,
    ):
        if config is None:
            config = FuzzyPointerConfig()
        if not isinstance(config, FuzzyPointerConfig):
            raise TypeError("config must be a FuzzyPointerConfig")
        if exact is not None and not isinstance(exact, ReferenceRuleController):
            raise TypeError("exact must be a ReferenceRuleController")
        if exact is not None and tree is not None:
            raise ValueError("pass exact or tree, not both")
        if tree is not None and not isinstance(tree, ReferenceTreeMemory):
            raise TypeError("tree must be a ReferenceTreeMemory")
        if scorer is not None and not isinstance(scorer, RationalityScorer):
            raise TypeError("scorer must be a RationalityScorer")
        if loss is not None and not callable(loss):
            raise TypeError("loss must be callable")
        self.config = config
        self.exact = exact
        if exact is not None:
            self.runtime = exact.runtime
            self.tree = exact.tree
        elif tree is not None:
            self.tree = tree
            self.runtime = tree.runtime
        else:
            if runtime is not None and not isinstance(runtime, MemoryRuntime):
                raise TypeError("runtime must be a MemoryRuntime")
            self.runtime = runtime or MemoryRuntime(
                1, policy="lru", schema="fuzzy-pointer-v1",
                store=MemoryGraph(),
            )
            self.tree = ReferenceTreeMemory(self.runtime)
        scope = getattr(self.tree.graph, "_fuzzy_node_scope", None)
        if scope is None:
            scope = next(_SCOPE_COUNTER)
            self.tree.graph._fuzzy_node_scope = scope
        self.node_scope = scope
        self.scorer = scorer or RationalityScorer(
            bins=config.score_bins,
            use_experience=config.use_experience,
            use_node_experience=config.use_node_experience,
            capacity=config.table_capacity,
            node_capacity=config.node_capacity,
            prior_strength=config.prior_strength,
        )
        self.loss = default_loss if loss is None else loss
        self.pending = None

    @property
    def experience(self):
        return self.scorer.table

    def begin_episode(self):
        self.pending = None
        self.tree.begin_episode()

    @staticmethod
    def _profile(node: MemoryNode) -> ContextProfile | None:
        profile = node.metadata.get(PROFILE_METADATA_KEY)
        return profile if isinstance(profile, ContextProfile) else None

    @staticmethod
    def _node_content(node: MemoryNode):
        if "content" in node.value:
            return node.value["content"]
        if "sequence" in node.value:
            return tuple(node.value["sequence"])
        return None

    def remember(
        self,
        content,
        profile: ContextProfile | None = None,
        *,
        key=None,
        metadata=None,
        keys=None,
        context=None,
        stats=None,
    ) -> int:
        """Store one candidate element with an optional write-time profile."""
        if profile is not None and not isinstance(profile, ContextProfile):
            raise TypeError("profile must be a ContextProfile or None")
        meta = dict(metadata or {})
        if profile is not None:
            meta[PROFILE_METADATA_KEY] = profile
        outcome = self.runtime.remember(
            "element", key, {"content": content},
            metadata=meta, keys=keys, context=context, stats=stats, cache=False,
        )
        return int(outcome.record)

    def remember_leaf(
        self,
        tokens,
        *,
        profile: ContextProfile | None = None,
        metadata=None,
        **kwargs,
    ) -> int:
        if profile is not None and not isinstance(profile, ContextProfile):
            raise TypeError("profile must be a ContextProfile or None")
        meta = dict(metadata or {})
        if profile is not None:
            meta[PROFILE_METADATA_KEY] = profile
        return self.tree.remember_leaf(tokens, metadata=meta, **kwargs)

    def group(
        self,
        children,
        *,
        profile: ContextProfile | None = None,
        metadata=None,
        **kwargs,
    ) -> int:
        if profile is not None and not isinstance(profile, ContextProfile):
            raise TypeError("profile must be a ContextProfile or None")
        child_ids = [int(child) for child in children]
        if profile is None:
            profiles = []
            for child_id in child_ids:
                if 0 <= child_id < len(self.tree.graph):
                    profiles.append(self._profile(self.tree.graph.get(child_id)))
            profile = aggregate_profiles(profiles)
        meta = dict(metadata or {})
        if profile is not None:
            meta[PROFILE_METADATA_KEY] = profile
        return self.tree.group(child_ids, metadata=meta, **kwargs)

    def keep(self, name, handle) -> int:
        return self.tree.keep(name, handle)

    def focus(self, handle) -> int:
        return self.tree.focus(handle)

    def _scan(self):
        root = self.tree.focused_record()
        if root is None:
            return None, "no_focus"
        graph = self.tree.graph
        nodes = {}
        paths = {}
        order = []
        content_items = 0
        stack = [(root, ())]
        while stack:
            node_id, path = stack.pop()
            if node_id in nodes:
                continue
            if node_id < 0 or node_id >= len(graph):
                continue
            node = graph.get(node_id)
            if not node.active:
                continue
            if len(nodes) + 1 > self.config.max_nodes:
                return None, "budget"
            nodes[node_id] = node
            paths[node_id] = path + (node_id,)
            order.append(node_id)
            if node.children:
                for child in reversed(node.children):
                    stack.append((int(child), paths[node_id]))
            else:
                sequence = node.value.get("sequence")
                content_items += len(sequence) if sequence is not None else 1
                if content_items > self.config.max_content_items:
                    return None, "budget"
        return (nodes, paths, order), None

    def _regions_and_candidates(
        self, context, query_profile: ContextProfile | None, *, baseline=None,
    ):
        scanned, reason = self._scan()
        if scanned is None:
            return (), (), reason
        nodes, paths, order = scanned
        root = order[0]
        summaries = [node_id for node_id in order if nodes[node_id].children]
        scored_regions = []
        for node_id in summaries:
            score = profile_affinity(
                query_profile, self._profile(nodes[node_id]),
            )
            scored_regions.append((node_id, score))
        scored_regions.sort(key=lambda item: (-item[1], item[0]))
        positive = [
            (node_id, score) for node_id, score in scored_regions
            if score > 0.0
        ]
        chosen = positive[:self.config.max_regions]
        if not chosen:
            chosen = [(root, 0.0)]
        regions = tuple(
            Region(node_id, float(score), paths[node_id])
            for node_id, score in chosen
        )
        candidates = []
        seen = set()
        for region in regions:
            node = nodes.get(region.node_id)
            if node is None:
                continue
            stack = [region.node_id]
            while stack:
                node_id = stack.pop()
                current = nodes.get(node_id)
                if current is None:
                    continue
                if current.children:
                    for child in reversed(current.children):
                        child_id = int(child)
                        if child_id in nodes:
                            stack.append(child_id)
                    continue
                if node_id in seen:
                    continue
                content = self._node_content(current)
                if content is None:
                    continue
                seen.add(node_id)
                candidates.append(PointerCandidate(
                    content=content,
                    profile=self._profile(current),
                    node_id=node_id,
                    region_score=region.score,
                    source_kind="element",
                    path=paths[node_id],
                    node_key=(self.node_scope, node_id),
                ))
                if len(candidates) > self.config.max_candidates:
                    return regions, (), "budget"
        if (self.exact is not None and self.config.use_exact
                and context is not None):
            if isinstance(self.exact.rules, PointerSearch):
                # A path must be authorized against this comparator. On
                # abstention the returned baseline carries no exact support.
                forecast = self.exact.forecast(context, baseline=baseline, learn=False)
                exact_value = forecast.value if forecast.path is not None else None
            else:
                exact_value = self.exact.predict(context)
            if exact_value is not None:
                candidates.append(PointerCandidate(
                    content=exact_value,
                    profile=None,
                    node_id=None,
                    region_score=0.0,
                    source_kind="exact",
                    exact=True,
                ))
                if len(candidates) > self.config.max_candidates:
                    return regions, (), "budget"
        if not candidates:
            return regions, (), "no_candidate"
        return regions, tuple(candidates), None

    @staticmethod
    def _context_key(context):
        if context is None:
            return None
        if isinstance(context, np.ndarray):
            return tuple(context.tolist())
        if isinstance(context, (list, tuple)):
            return tuple(context)
        return context

    def forecast(
        self,
        context=None,
        profile: ContextProfile | None = None,
        *,
        baseline=None,
        learn: bool = False,
    ) -> FuzzyPrediction:
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous forecast first")
        if profile is not None and not isinstance(profile, ContextProfile):
            raise TypeError("profile must be a ContextProfile or None")
        regions, candidates, reason = self._regions_and_candidates(
            context, profile, baseline=baseline,
        )
        scored = []
        if reason is None:
            for candidate in candidates:
                score = self.scorer.score(profile, candidate)
                signature = self.scorer.signature(candidate, score.structured)
                scored.append(ScoredCandidate(candidate, score, signature))
            scored.sort(
                key=lambda item: (
                    item.score.total,
                    item.score.experience.mean_gain,
                    item.score.structured.total,
                ),
                reverse=True,
            )
        if not scored:
            result = FuzzyPrediction(
                baseline, reason=reason or "no_candidate",
                regions=regions, scored=(),
            )
        else:
            best = scored[0]
            conflict = any(
                not _values_equal(
                    other.candidate.content, best.candidate.content,
                )
                and isclose(other.score.total, best.score.total,
                            rel_tol=1e-9, abs_tol=1e-12)
                and isclose(other.score.experience.mean_gain,
                            best.score.experience.mean_gain,
                            rel_tol=1e-9, abs_tol=1e-12)
                and isclose(other.score.structured.total,
                            best.score.structured.total,
                            rel_tol=1e-9, abs_tol=1e-12)
                for other in scored[1:]
            )
            if not best.score.adoptable(self.config.adoption_threshold):
                result = FuzzyPrediction(
                    baseline, reason="low_confidence", regions=regions,
                    scored=tuple(scored),
                )
            elif conflict:
                result = FuzzyPrediction(
                    baseline, reason="conflict", regions=regions,
                    scored=tuple(scored),
                )
            else:
                result = FuzzyPrediction(
                    best.candidate.content,
                    candidate=best.candidate,
                    score=best.score,
                    reason="selected",
                    regions=regions,
                    scored=tuple(scored),
                )
        if learn:
            self.pending = (
                self._context_key(context), baseline, result, tuple(scored),
            )
        return result

    def predict(
        self, context=None, profile: ContextProfile | None = None,
        *, baseline=None,
    ):
        return self.forecast(
            context, profile, baseline=baseline, learn=False,
        ).value

    def settle(
        self,
        actual,
        *,
        context=None,
        prediction=None,
    ) -> FuzzyObservation:
        if self.pending is None:
            raise RuntimeError("a factual fuzzy forecast is required first")
        stored_context, baseline, result, scored = self.pending
        if (context is not None and stored_context is not None
                and self._context_key(context) != stored_context):
            raise ValueError("context does not match pending fuzzy forecast")
        if prediction is not None and not _values_equal(
            prediction, result.value,
        ):
            raise ValueError("prediction does not match pending fuzzy forecast")
        losses = []
        if scored:
            baseline_loss = float(self.loss(baseline, actual))
            if not isfinite(baseline_loss):
                raise ValueError("loss must return a finite value")
            for item in scored:
                candidate_loss = float(self.loss(
                    item.candidate.content, actual,
                ))
                if not isfinite(candidate_loss):
                    raise ValueError("loss must return a finite value")
                losses.append(baseline_loss - candidate_loss)
        self.pending = None
        for item, gain in zip(scored, losses):
            self.scorer.observe(item.candidate, item.score.structured, gain)
        return FuzzyObservation(
            settled=len(scored), updated=bool(scored),
            reason="settled" if scored else "no_candidates",
        )

    def observe_result(self, actual, *, context=None, prediction=None):
        return self.settle(actual, context=context, prediction=prediction)
