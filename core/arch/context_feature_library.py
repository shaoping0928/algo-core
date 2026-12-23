"""Growable generic context feature library and profiler.

Feature nodes are explicit, versioned hypotheses with parameters, lifecycle
state and validation evidence.  The profiler turns a symbol stream into one
categorical bucket per active feature node at every prediction position.  The
built-in kinds are task-agnostic primitives/compositions over symbol streams.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, log2
from typing import Mapping

import numpy as np

SUPPORTED_FEATURE_KINDS = (
    "symbol_offset",
    "symbol_class_offset",
    "anchor_distance",
    "anchor_slot",
    "segment_start",
    "segment_length",
    "symbol_recency",
    "window_diversity",
    "segment_dominant",
    "suffix_recency",
    "external_signal",
    "pair_compose",
)


def _validate_buckets(value, name: str) -> tuple[int, ...]:
    buckets = tuple(value)
    if (not buckets
            or any(type(item) is not int or item < 1 for item in buckets)
            or list(buckets) != sorted(set(buckets))):
        raise ValueError(f"{name} buckets must be increasing positives")
    return buckets


def _validate_parent_ref(value, name: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a parent feature reference")
    feature_id = value.get("feature_id")
    version = value.get("version", 1)
    if not isinstance(feature_id, str) or not feature_id:
        raise ValueError(f"{name}.feature_id must be a nonempty string")
    if type(version) is not int or version < 1:
        raise ValueError(f"{name}.version must be a positive integer")
    return {"feature_id": feature_id, "version": version}


def _validate_kind_params(kind: str, params: Mapping) -> dict:
    params = dict(params or {})
    if kind == "symbol_offset":
        offset = params.get("offset")
        if type(offset) is not int or offset < 0:
            raise ValueError("symbol_offset requires nonnegative integer offset")
    elif kind == "symbol_class_offset":
        offset = params.get("offset")
        if type(offset) is not int or offset < 0:
            raise ValueError("symbol_class_offset requires nonnegative integer offset")
        cmap = params.get("class_map")
        if not isinstance(cmap, (tuple, list)) or not cmap or any(type(v) is not int or v < 0 for v in cmap):
            raise ValueError("symbol_class_offset requires nonnegative integer class_map")
        cmap = tuple(cmap)
        num_classes = params.get("num_classes", max(cmap) + 1)
        if type(num_classes) is not int or num_classes <= max(cmap):
            raise ValueError("symbol_class_offset num_classes must exceed max(class_map)")
        params["class_map"] = cmap
        params["num_classes"] = num_classes
    elif kind == "anchor_distance":
        anchor = params.get("anchor")
        if type(anchor) is not int or anchor < 1:
            raise ValueError("anchor_distance requires positive integer anchor")
        max_distance = params.get("max_distance", 16)
        if type(max_distance) is not int or max_distance < 1:
            raise ValueError("anchor_distance requires positive integer max_distance")
        params["max_distance"] = max_distance
    elif kind == "anchor_slot":
        anchor = params.get("anchor")
        if type(anchor) is not int or anchor < 1:
            raise ValueError("anchor_slot requires positive integer anchor")
        occurrence = params.get("occurrence", 1)
        if type(occurrence) is not int or occurrence < 1:
            raise ValueError("anchor_slot requires positive integer occurrence")
        slot_offset = params.get("slot_offset", 1)
        if type(slot_offset) is not int:
            raise ValueError("anchor_slot requires integer slot_offset")
        params["occurrence"] = occurrence
        params["slot_offset"] = slot_offset
    elif kind == "segment_start":
        pass
    elif kind == "segment_length":
        params["buckets"] = _validate_buckets(
            params.get("buckets", (4, 8, 16, 32)), "segment_length",
        )
    elif kind == "symbol_recency":
        max_distance = params.get("max_distance", 64)
        if type(max_distance) is not int or max_distance < 1:
            raise ValueError("max_distance must be a positive integer")
        params["max_distance"] = max_distance
        params["buckets"] = _validate_buckets(
            params.get("buckets", (1, 2, 4, 8, 16, 32)),
            "symbol_recency",
        )
    elif kind == "window_diversity":
        window = params.get("window", 32)
        if type(window) is not int or window < 1:
            raise ValueError("window must be a positive integer")
        params["window"] = window
        params["buckets"] = _validate_buckets(
            params.get("buckets", (2, 4, 8, 12, 16, 24, 32)),
            "window_diversity",
        )
    elif kind == "segment_dominant":
        pass
    elif kind == "suffix_recency":
        order = params.get("order", 2)
        if type(order) is not int or order < 1:
            raise ValueError("order must be a positive integer")
        max_distance = params.get("max_distance", 128)
        if type(max_distance) is not int or max_distance < 1:
            raise ValueError("max_distance must be a positive integer")
        params["order"] = order
        params["max_distance"] = max_distance
        params["buckets"] = _validate_buckets(
            params.get("buckets", (1, 2, 4, 8, 16, 32, 64)),
            "suffix_recency",
        )
    elif kind == "external_signal":
        signal_name = params.get("signal_name")
        if not isinstance(signal_name, str) or not signal_name:
            raise ValueError("external_signal requires nonempty string signal_name")
        num_buckets = params.get("num_buckets")
        if type(num_buckets) is not int or num_buckets < 1:
            raise ValueError("external_signal requires positive integer num_buckets")
        lag = params.get("lag", 0)
        if type(lag) is not int or lag < 0:
            raise ValueError("external_signal requires nonnegative integer lag")
        params["signal_name"] = signal_name
        params["num_buckets"] = num_buckets
        params["lag"] = lag
    elif kind == "pair_compose":
        params["left"] = _validate_parent_ref(params.get("left"), "left")
        params["right"] = _validate_parent_ref(params.get("right"), "right")
        left, right = params["left"], params["right"]
        if (left["feature_id"], left["version"]) == (
            right["feature_id"], right["version"],
        ):
            raise ValueError("pair_compose requires two distinct parents")
        max_buckets = params.get("max_buckets", 1024)
        if type(max_buckets) is not int or max_buckets < 1:
            raise ValueError("max_buckets must be a positive integer")
        params["max_buckets"] = max_buckets
        mode = params.get("mode", "product")
        if mode not in ("product", "folded"):
            raise ValueError("pair_compose mode must be product or folded")
        params["mode"] = mode
    else:
        raise ValueError(f"unknown context feature kind: {kind!r}")
    return params


@dataclass
class ContextFeatureEvidence:
    proposals: int = 0
    evaluations: int = 0
    rejections: int = 0
    validation_gain_sum: float = 0.0
    validation_gain_last: float = 0.0
    relative_gain_sum: float = 0.0
    relative_gain_last: float = 0.0
    size_penalty_sum: float = 0.0
    size_penalty_last: float = 0.0
    adjusted_gain_sum: float = 0.0
    adjusted_gain_last: float = 0.0
    adjusted_relative_gain_sum: float = 0.0
    adjusted_relative_gain_last: float = 0.0
    validation_nll_before: float = float("nan")
    validation_nll_after: float = float("nan")
    validated_tokens: int = 0
    last_seen: int = 0

    def observe_validation(
        self, nll_before: float, nll_after: float, tokens: int,
        *, size_penalty: float = 0.0,
    ):
        if not isfinite(nll_before) or not isfinite(nll_after):
            raise ValueError("validation NLL must be finite")
        if type(tokens) is not int or tokens < 0:
            raise ValueError("tokens must be a nonnegative integer")
        if (
            isinstance(size_penalty, bool)
            or not isinstance(size_penalty, (int, float))
            or not isfinite(size_penalty)
            or size_penalty < 0.0
        ):
            raise ValueError("size_penalty must be nonnegative and finite")
        gain = float(nll_before) - float(nll_after)
        relative_gain = gain / max(abs(float(nll_before)), 1e-12)
        penalty = float(size_penalty)
        adjusted_gain = gain - penalty
        adjusted_relative_gain = adjusted_gain / max(
            abs(float(nll_before)), 1e-12,
        )
        self.evaluations += 1
        self.validation_gain_sum += gain
        self.validation_gain_last = gain
        self.relative_gain_sum += relative_gain
        self.relative_gain_last = relative_gain
        self.size_penalty_sum += penalty
        self.size_penalty_last = penalty
        self.adjusted_gain_sum += adjusted_gain
        self.adjusted_gain_last = adjusted_gain
        self.adjusted_relative_gain_sum += adjusted_relative_gain
        self.adjusted_relative_gain_last = adjusted_relative_gain
        self.validation_nll_before = float(nll_before)
        self.validation_nll_after = float(nll_after)
        self.validated_tokens = int(tokens)
        self.last_seen = self.evaluations
        return gain

    @property
    def mean_gain(self) -> float:
        return (
            self.validation_gain_sum / self.evaluations
            if self.evaluations else 0.0
        )

    @property
    def mean_relative_gain(self) -> float:
        return (
            self.relative_gain_sum / self.evaluations
            if self.evaluations else 0.0
        )

    @property
    def mean_size_penalty(self) -> float:
        return (
            self.size_penalty_sum / self.evaluations
            if self.evaluations else 0.0
        )

    @property
    def mean_adjusted_gain(self) -> float:
        return (
            self.adjusted_gain_sum / self.evaluations
            if self.evaluations else 0.0
        )

    @property
    def mean_adjusted_relative_gain(self) -> float:
        return (
            self.adjusted_relative_gain_sum / self.evaluations
            if self.evaluations else 0.0
        )


@dataclass
class ContextFeatureNode:
    feature_id: str
    kind: str
    params: dict = field(default_factory=dict)
    level: int = 1
    version: int = 1
    status: str = "candidate"
    evidence: ContextFeatureEvidence = field(
        default_factory=ContextFeatureEvidence,
    )
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.feature_id, str) or not self.feature_id:
            raise ValueError("feature_id must be a nonempty string")
        if self.kind not in SUPPORTED_FEATURE_KINDS:
            raise ValueError(f"unknown context feature kind: {self.kind!r}")
        if type(self.level) is not int or self.level < 0:
            raise ValueError("level must be a nonnegative integer")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")
        if self.status not in ("candidate", "active", "shadow", "retired"):
            raise ValueError("unknown feature status")
        self.params = _validate_kind_params(self.kind, self.params)
        self.metadata = dict(self.metadata or {})

    @property
    def key(self) -> str:
        return f"{self.feature_id}@{self.version}"


@dataclass(frozen=True)
class FeatureProfile:
    """Sparse categorical feature buckets at one prediction position."""

    values: Mapping[str, int] = field(default_factory=dict)

    def get(self, feature_id: str, version: int | None = None):
        if version is not None:
            return self.values.get(f"{feature_id}@{version}")
        for key, value in self.values.items():
            if key.split("@", 1)[0] == feature_id:
                return value
        return None


@dataclass(frozen=True)
class FeatureContentAudit:
    samples: int
    unique_buckets: int
    top_bucket: int
    top_bucket_share: float
    entropy: float
    normalized_entropy: float


@dataclass(frozen=True)
class FeatureContentGate:
    """Reject collapsed partitions. Legacy role parameters are diagnostic only."""

    max_role_mi: float = 0.25
    min_normalized_entropy: float = 0.25
    max_top_bucket_share: float = 0.8

    def __post_init__(self):
        for name in (
            "max_role_mi", "min_normalized_entropy",
            "max_top_bucket_share",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0.0 or value > 1.0
            ):
                raise ValueError(f"{name} must be in [0, 1]")

    def check(self, audit: FeatureContentAudit,
              role_mi: float | None = None) -> str | None:
        if audit.normalized_entropy < self.min_normalized_entropy:
            return "low_bucket_entropy"
        if audit.top_bucket_share > self.max_top_bucket_share:
            return "top_bucket_collapse"
        return None


@dataclass(frozen=True)
class FeatureComplexity:
    leaves: int
    compositions: int
    depth: int
    nodes: int
    bucket_count: int
    bucket_bits: float

    def to_dict(self) -> dict:
        return {
            "leaves": self.leaves,
            "compositions": self.compositions,
            "depth": self.depth,
            "nodes": self.nodes,
            "bucket_count": self.bucket_count,
            "bucket_bits": self.bucket_bits,
        }


@dataclass(frozen=True)
class FeatureSizePenalty:
    """Penalize expression size and lookup-table width."""

    per_node: float = 2e-4
    per_bucket_bit: float = 1e-5

    def __post_init__(self):
        for name in ("per_node", "per_bucket_bit"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"{name} must be nonnegative and finite")

    def penalty(self, complexity: FeatureComplexity) -> float:
        if not isinstance(complexity, FeatureComplexity):
            raise TypeError("complexity must be FeatureComplexity")
        return (
            self.per_node * complexity.nodes
            + self.per_bucket_bit * complexity.bucket_bits
        )


class ContextFeatureLibrary:
    """Bounded feature registry with versioning and validation lifecycle."""

    def __init__(
        self, *, max_nodes: int = 256, promotion_gain: float = 0.0,
        promotion_relative_gain: float = 0.0, min_validations: int = 1,
        vocab_size: int | None = None,
        size_penalty: FeatureSizePenalty | None = None,
    ):
        if type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("max_nodes must be a positive integer")
        if type(min_validations) is not int or min_validations < 1:
            raise ValueError("min_validations must be a positive integer")
        if vocab_size is not None and (
            type(vocab_size) is not int or vocab_size < 1
        ):
            raise ValueError("vocab_size must be a positive integer or None")
        if size_penalty is not None and not isinstance(
            size_penalty, FeatureSizePenalty
        ):
            raise TypeError("size_penalty must be FeatureSizePenalty or None")
        for name, value in (
            ("promotion_gain", promotion_gain),
            ("promotion_relative_gain", promotion_relative_gain),
        ):
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value)
                    or value < 0):
                raise ValueError(f"{name} must be nonnegative and finite")
        self.max_nodes = max_nodes
        self.promotion_gain = float(promotion_gain)
        self.promotion_relative_gain = float(promotion_relative_gain)
        self.min_validations = min_validations
        self.vocab_size = vocab_size
        self.size_penalty = size_penalty or FeatureSizePenalty()
        self._nodes: dict[tuple[str, int], ContextFeatureNode] = {}
        self._latest: dict[str, int] = {}

    def register(self, node: ContextFeatureNode):
        if not isinstance(node, ContextFeatureNode):
            raise TypeError("expected ContextFeatureNode")
        key = (node.feature_id, node.version)
        if key in self._nodes:
            raise ValueError(f"duplicate feature version: {key}")
        if len(self._nodes) >= self.max_nodes:
            raise ValueError("feature library capacity exceeded")
        if node.kind == "pair_compose":
            for side in ("left", "right"):
                ref = node.params[side]
                parent = self.get(ref["feature_id"], ref["version"])
                if parent.level >= node.level:
                    raise ValueError(
                        "composed feature level must exceed parent level"
                    )
        node.evidence.proposals += 1
        self._nodes[key] = node
        self._latest[node.feature_id] = max(
            node.version, self._latest.get(node.feature_id, 0),
        )
        return node

    def next_version(self, feature_id: str) -> int:
        if not isinstance(feature_id, str) or not feature_id:
            raise ValueError("feature_id must be a nonempty string")
        versions = [
            version for name, version in self._nodes if name == feature_id
        ]
        return max(versions, default=0) + 1

    def get(self, feature_id: str, version: int | None = None):
        if feature_id not in self._latest:
            raise KeyError(feature_id)
        version = self._latest[feature_id] if version is None else version
        return self._nodes[(feature_id, version)]

    def nodes(self) -> tuple[ContextFeatureNode, ...]:
        return tuple(self._nodes[key] for key in sorted(self._nodes))

    def active_nodes(self) -> tuple[ContextFeatureNode, ...]:
        return tuple(
            node for node in self.nodes() if node.status == "active"
        )

    def nodes_by_status(self, status: str) -> tuple[ContextFeatureNode, ...]:
        return tuple(node for node in self.nodes() if node.status == status)

    def complexity(self, node: ContextFeatureNode) -> FeatureComplexity:
        return feature_complexity(node, self, self.vocab_size)

    def promote(self, feature_id: str, version: int | None = None):
        node = self.get(feature_id, version)
        node.status = "active"
        return node

    def retire(self, feature_id: str, version: int | None = None):
        node = self.get(feature_id, version)
        node.status = "retired"
        return node

    def record_rejection(
        self, feature_id: str, reason: str = "rejected",
        *, version: int | None = None,
    ):
        node = self.get(feature_id, version)
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a nonempty string")
        node.evidence.rejections += 1
        reasons = node.metadata.setdefault("rejection_reasons", [])
        reasons.append(reason)
        return node

    def record_validation(
        self, feature_id: str, nll_before: float, nll_after: float,
        tokens: int, *, version: int | None = None,
        promote_gain: float | None = None,
        promote_relative_gain: float | None = None,
    ):
        node = self.get(feature_id, version)
        complexity = self.complexity(node)
        penalty = self.size_penalty.penalty(complexity)
        gain = node.evidence.observe_validation(
            nll_before, nll_after, tokens, size_penalty=penalty,
        )
        node.metadata["complexity"] = complexity.to_dict()
        node.metadata["size_penalty"] = penalty
        threshold = (
            self.promotion_gain if promote_gain is None
            else float(promote_gain)
        )
        relative_threshold = (
            self.promotion_relative_gain
            if promote_relative_gain is None
            else float(promote_relative_gain)
        )
        adjusted_gain = node.evidence.adjusted_gain_last
        adjusted_relative = node.evidence.adjusted_relative_gain_last
        if node.status == "candidate":
            passed = (
                adjusted_gain > threshold
                and adjusted_relative > relative_threshold
            )
            if not passed:
                node.evidence.rejections += 1
            elif (
                node.evidence.evaluations >= self.min_validations
                and node.evidence.rejections == 0
                and node.evidence.mean_adjusted_gain > threshold
                and node.evidence.mean_adjusted_relative_gain
                > relative_threshold
            ):
                node.status = "active"
        return gain


def feature_bucket_count(
    node: ContextFeatureNode, vocab_size: int,
    library: ContextFeatureLibrary | None = None,
) -> int:
    if node.kind in ("symbol_offset", "anchor_slot", "segment_start", "segment_dominant"):
        return vocab_size + 1
    if node.kind == "symbol_class_offset":
        return int(node.params["num_classes"]) + 1
    if node.kind == "anchor_distance":
        return int(node.params["max_distance"]) + 2
    if node.kind in ("segment_length", "symbol_recency", "suffix_recency"):
        return len(node.params["buckets"]) + 1
    if node.kind == "window_diversity":
        return len(node.params["buckets"])
    if node.kind == "external_signal":
        return int(node.params["num_buckets"]) + 1
    if node.kind == "pair_compose":
        if library is None:
            raise ValueError("pair_compose bucket count requires library")
        left = library.get(
            node.params["left"]["feature_id"],
            node.params["left"]["version"],
        )
        right = library.get(
            node.params["right"]["feature_id"],
            node.params["right"]["version"],
        )
        count = (
            feature_bucket_count(left, vocab_size, library)
            * feature_bucket_count(right, vocab_size, library)
        )
        max_buckets = node.params.get("max_buckets", 1024)
        if node.params.get("mode", "product") == "folded":
            return min(count, max_buckets)
        if count > max_buckets:
            raise ValueError("composed feature bucket count exceeds max_buckets")
        return count
    raise ValueError(f"unknown kind: {node.kind!r}")


def feature_complexity(
    node: ContextFeatureNode, library: ContextFeatureLibrary | None = None,
    vocab_size: int | None = None,
) -> FeatureComplexity:
    if not isinstance(node, ContextFeatureNode):
        raise TypeError("node must be ContextFeatureNode")
    if vocab_size is None and library is not None:
        vocab_size = library.vocab_size
    if node.kind != "pair_compose":
        if (
            vocab_size is not None
            or node.kind in (
                "symbol_class_offset", "anchor_distance",
                "segment_length", "symbol_recency",
                "window_diversity", "suffix_recency",
                "external_signal",
            )
        ):
            try:
                bucket_count = feature_bucket_count(
                    node, 1 if vocab_size is None else vocab_size, library,
                )
            except ValueError:
                bucket_count = int(node.metadata.get("bucket_count", 1))
        else:
            bucket_count = int(node.metadata.get("bucket_count", 1))
        bucket_count = max(int(bucket_count), 1)
        return FeatureComplexity(
            leaves=1, compositions=0, depth=0, nodes=1,
            bucket_count=bucket_count,
            bucket_bits=log2(bucket_count),
        )
    if library is None:
        raise ValueError("pair_compose complexity requires library")
    left = library.get(
        node.params["left"]["feature_id"],
        node.params["left"]["version"],
    )
    right = library.get(
        node.params["right"]["feature_id"],
        node.params["right"]["version"],
    )
    left_complexity = feature_complexity(left, library, vocab_size)
    right_complexity = feature_complexity(right, library, vocab_size)
    if vocab_size is not None:
        bucket_count = feature_bucket_count(node, vocab_size, library)
    else:
        bucket_count = int(node.metadata.get("bucket_count", 1))
    bucket_count = max(int(bucket_count), 1)
    leaves = left_complexity.leaves + right_complexity.leaves
    compositions = (
        left_complexity.compositions
        + right_complexity.compositions + 1
    )
    return FeatureComplexity(
        leaves=leaves,
        compositions=compositions,
        depth=max(left_complexity.depth, right_complexity.depth) + 1,
        nodes=leaves + compositions,
        bucket_count=bucket_count,
        bucket_bits=log2(bucket_count),
    )


class FeatureProfiler:
    """Convert a symbol stream to categorical buckets for feature nodes."""

    def __init__(
        self, library: ContextFeatureLibrary, vocab, *,
        boundary_ids=(), signal_provider=None,
    ):
        if not isinstance(library, ContextFeatureLibrary):
            raise TypeError("library must be ContextFeatureLibrary")
        self.library = library
        self.vocab = [str(item) for item in vocab]
        if not self.vocab:
            raise ValueError("vocab must be nonempty")
        self.vocab_size = len(self.vocab)
        if library.vocab_size is None:
            library.vocab_size = self.vocab_size
        elif library.vocab_size != self.vocab_size:
            raise ValueError(
                "profiler vocab size mismatches feature library vocab_size"
            )
        self._boundary_ids = frozenset(boundary_ids)
        self._signal_provider = signal_provider
        self._signal_cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}

    def _get_signals(self, tokens: np.ndarray) -> dict[str, np.ndarray]:
        if self._signal_provider is None:
            raise RuntimeError("external_signal feature requires FeatureProfiler(signal_provider=...)")
        key = (len(tokens), hash(tokens.tobytes()))
        cached = self._signal_cache.get(key)
        if cached is None:
            cached = dict(self._signal_provider(tokens))
            if len(self._signal_cache) >= 16:
                self._signal_cache.clear()
            self._signal_cache[key] = cached
        return cached

    def bucket_count(self, node: ContextFeatureNode) -> int:
        return feature_bucket_count(
            node, self.vocab_size, self.library,
        )

    def buckets(self, stream, node: ContextFeatureNode) -> np.ndarray:
        if not isinstance(node, ContextFeatureNode):
            raise TypeError("node must be ContextFeatureNode")
        tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
        n = max(len(tokens) - 1, 0)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        safe = np.clip(tokens, 0, self.vocab_size - 1)
        if node.kind == "symbol_offset":
            offset = node.params["offset"]
            out = np.zeros(n, dtype=np.int64)
            positions = np.arange(n)
            indices = positions - offset
            valid = indices >= 0
            out[valid] = safe[indices[valid]] + 1
            return out
        if node.kind == "symbol_class_offset":
            offset = node.params["offset"]
            cmap = np.asarray(node.params["class_map"], dtype=np.int64)
            out = np.zeros(n, dtype=np.int64)
            positions = np.arange(n)
            indices = positions - offset
            valid = indices >= 0
            toks = np.clip(safe[indices[valid]], 0, len(cmap) - 1)
            out[valid] = cmap[toks] + 1
            return out
        if node.kind == "anchor_distance":
            anchor = int(node.params["anchor"])
            max_distance = int(node.params["max_distance"])
            missing = max_distance + 1
            out = np.full(n, missing, dtype=np.int64)
            last_pos = -1
            for position in range(n):
                if int(safe[position]) == anchor:
                    last_pos = position
                if last_pos >= 0:
                    dist = position - last_pos
                    out[position] = dist if dist <= max_distance else max_distance
            return out
        if node.kind == "anchor_slot":
            anchor = int(node.params["anchor"])
            occurrence = int(node.params["occurrence"])
            slot_offset = int(node.params["slot_offset"])
            out = np.zeros(n, dtype=np.int64)
            anchor_positions: list[int] = []
            for position in range(n):
                if int(safe[position]) == anchor:
                    anchor_positions.append(position)
                if len(anchor_positions) >= occurrence:
                    target_idx = anchor_positions[-occurrence] + slot_offset
                    # Strictly causal: never read past the current prediction position.
                    if 0 <= target_idx <= position:
                        out[position] = int(safe[target_idx]) + 1
            return out
        if node.kind == "segment_start":
            out = np.zeros(n, dtype=np.int64)
            last_newline = -1
            for position in range(n):
                token = int(safe[position])
                if token in self._boundary_ids:
                    last_newline = position
                    out[position] = 0
                    continue
                start = 0 if last_newline < 0 else last_newline + 1
                out[position] = int(safe[start]) + 1
            return out
        if node.kind == "segment_length":
            buckets = tuple(node.params["buckets"])
            out = np.zeros(n, dtype=np.int64)
            last_newline = -1
            for position in range(n):
                token = int(safe[position])
                if token in self._boundary_ids:
                    last_newline = position
                    distance = 0
                else:
                    distance = position - last_newline
                out[position] = int(np.searchsorted(
                    np.asarray(buckets), distance, side="left",
                ))
            return out
        if node.kind == "symbol_recency":
            buckets = tuple(node.params["buckets"])
            thresholds = np.asarray(buckets)
            max_distance = node.params["max_distance"]
            out = np.zeros(n, dtype=np.int64)
            last_position: dict[int, int] = {}
            for position in range(n):
                token = int(safe[position])
                previous = last_position.get(token)
                if previous is not None:
                    distance = position - previous
                    if 1 <= distance <= max_distance:
                        bucket = int(np.searchsorted(
                            thresholds, distance, side="left",
                        ))
                        bucket = min(bucket, len(buckets) - 1)
                        out[position] = bucket + 1
                last_position[token] = position
            return out
        if node.kind == "window_diversity":
            window = node.params["window"]
            buckets = tuple(node.params["buckets"])
            thresholds = np.asarray(buckets)
            out = np.zeros(n, dtype=np.int64)
            counts: dict[int, int] = {}
            unique = 0
            for position in range(n):
                token = int(safe[position])
                previous_count = counts.get(token, 0)
                counts[token] = previous_count + 1
                if previous_count == 0:
                    unique += 1
                if position >= window:
                    expired = int(safe[position - window])
                    remaining = counts[expired] - 1
                    if remaining <= 0:
                        counts.pop(expired, None)
                        unique -= 1
                    else:
                        counts[expired] = remaining
                bucket = int(np.searchsorted(
                    thresholds, unique, side="left",
                ))
                out[position] = min(bucket, len(buckets) - 1)
            return out
        if node.kind == "segment_dominant":
            out = np.zeros(n, dtype=np.int64)
            counts = {}
            best_token = -1
            best_count = 0
            for position in range(n):
                token = int(safe[position])
                if token in self._boundary_ids:
                    out[position] = best_token + 1 if best_count else 0
                    counts = {}
                    best_token = -1
                    best_count = 0
                    continue
                count = counts.get(token, 0) + 1
                counts[token] = count
                if count > best_count or (
                    count == best_count and (
                        best_token < 0 or token < best_token
                    )
                ):
                    best_token = token
                    best_count = count
                out[position] = best_token + 1
            return out
        if node.kind == "suffix_recency":
            order = node.params["order"]
            max_distance = node.params["max_distance"]
            buckets = tuple(node.params["buckets"])
            thresholds = np.asarray(buckets)
            out = np.zeros(n, dtype=np.int64)
            last_position: dict[tuple, int] = {}
            for position in range(order - 1, n):
                key = tuple(
                    int(item)
                    for item in safe[position - order + 1:position + 1]
                )
                previous = last_position.get(key)
                if previous is not None:
                    distance = position - previous
                    if 1 <= distance <= max_distance:
                        bucket = int(np.searchsorted(
                            thresholds, distance, side="left",
                        ))
                        bucket = min(bucket, len(buckets) - 1)
                        out[position] = bucket + 1
                last_position[key] = position
            return out
        if node.kind == "external_signal":
            sig_name = node.params["signal_name"]
            num_buckets = int(node.params["num_buckets"])
            lag = int(node.params.get("lag", 0))
            signals = self._get_signals(tokens)
            if sig_name not in signals:
                raise KeyError(f"signal_provider did not supply external signal {sig_name!r}")
            raw = np.asarray(signals[sig_name], dtype=np.int64).reshape(-1)
            if len(raw) != n:
                raise ValueError(f"external signal {sig_name!r} length {len(raw)} != expected {n}")
            out = np.zeros(n, dtype=np.int64)
            if lag == 0:
                valid = (raw >= 0) & (raw < num_buckets)
                out[valid] = raw[valid] + 1
            elif lag < n:
                shifted = raw[: n - lag]
                valid = (shifted >= 0) & (shifted < num_buckets)
                out[lag:][valid] = shifted[valid] + 1
            return out
        if node.kind == "pair_compose":
            left = self.library.get(
                node.params["left"]["feature_id"],
                node.params["left"]["version"],
            )
            right = self.library.get(
                node.params["right"]["feature_id"],
                node.params["right"]["version"],
            )
            left_buckets = self.buckets(stream, left)
            right_buckets = self.buckets(stream, right)
            right_count = self.bucket_count(right)
            combined = (
                left_buckets.astype(np.int64) * right_count
                + right_buckets.astype(np.int64)
            )
            if node.params.get("mode", "product") == "folded":
                count = self.bucket_count(node)
                if self.bucket_count(left) * right_count <= count:
                    return combined
                # Mix both operands before reduction. A saturated right
                # radix would otherwise erase every bit of the left key.
                x = combined.astype(np.uint64)
                x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
                x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
                return ((x ^ (x >> 31)) % np.uint64(count)).astype(np.int64)
            return combined
        raise ValueError(f"unknown kind: {node.kind!r}")

    def profiles(self, stream, nodes=None) -> dict[str, np.ndarray]:
        selected = (
            self.library.active_nodes() if nodes is None else tuple(nodes)
        )
        return {node.key: self.buckets(stream, node) for node in selected}

    def audit(self, stream, node: ContextFeatureNode, *, rows=slice(None)) -> FeatureContentAudit:
        buckets = self.buckets(stream, node)[rows]
        total = int(len(buckets))
        if total == 0:
            return FeatureContentAudit(
                samples=0, unique_buckets=0, top_bucket=0,
                top_bucket_share=0.0, entropy=0.0, normalized_entropy=0.0,
            )
        _, counts = np.unique(buckets, return_counts=True)
        probabilities = counts.astype(np.float64) / float(total)
        top_index = int(np.argmax(counts))
        # The bucket value corresponding to the most frequent count.
        values = np.unique(buckets)
        top_bucket = int(values[top_index])
        entropy = float(-np.sum(probabilities * np.log(probabilities)))
        unique = int(len(counts))
        normalized = (
            entropy / float(np.log(unique)) if unique > 1 else 0.0
        )
        return FeatureContentAudit(
            samples=total,
            unique_buckets=unique,
            top_bucket=top_bucket,
            top_bucket_share=float(probabilities[top_index]),
            entropy=entropy,
            normalized_entropy=float(max(0.0, min(1.0, normalized))),
        )

    def profile_at(self, stream, position: int, nodes=None) -> FeatureProfile:
        tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
        if position < 0 or position >= max(len(tokens) - 1, 0):
            raise ValueError("position out of range")
        selected = (
            self.library.active_nodes() if nodes is None else tuple(nodes)
        )
        values = {}
        for node in selected:
            array = self.buckets(tokens, node)
            values[node.key] = int(array[position])
        return FeatureProfile(values)


def discover_symbol_classes(
    stream,
    vocab_size: int,
    *,
    min_similarity: float = 0.82,
    min_count: int = 5,
) -> tuple[tuple[int, ...], int]:
    """Unsupervised distributional equivalence classes from a symbol stream.

    Groups symbols with highly similar predecessor and successor distributions
    via deterministic complete-linkage clustering on Bhattacharyya similarity
    (zero semantic labels; token 0 and rare tokens remain in class 0).
    """
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    if (isinstance(min_similarity, bool)
            or not isinstance(min_similarity, (int, float))
            or not isfinite(min_similarity)
            or not 0.0 <= float(min_similarity) <= 1.0):
        raise ValueError("min_similarity must be in [0, 1]")
    if type(min_count) is not int or min_count < 1:
        raise ValueError("min_count must be a positive integer")
    tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
    if len(tokens) < 3 or vocab_size <= 1:
        return tuple(0 for _ in range(vocab_size)), 1
    safe = np.clip(tokens, 0, vocab_size - 1)
    prev_counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    next_counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    np.add.at(next_counts, (safe[:-1], safe[1:]), 1.0)
    np.add.at(prev_counts, (safe[1:], safe[:-1]), 1.0)
    totals = np.maximum(prev_counts.sum(axis=1), next_counts.sum(axis=1))
    active = [t for t in range(1, vocab_size) if totals[t] >= min_count]
    if not active:
        return tuple(0 for _ in range(vocab_size)), 1
    p_prev = prev_counts[active] / np.maximum(prev_counts[active].sum(axis=1, keepdims=True), 1.0)
    p_next = next_counts[active] / np.maximum(next_counts[active].sum(axis=1, keepdims=True), 1.0)
    emb = np.concatenate([np.sqrt(p_prev), np.sqrt(p_next)], axis=1) * (0.5 ** 0.5)
    sim = np.clip(emb @ emb.T, 0.0, 1.0)
    clusters: list[list[int]] = [[i] for i in range(len(active))]
    while len(clusters) > 1:
        best_sim = -1.0
        best_pair: tuple[int, int] | None = None
        for i in range(len(clusters)):
            ci = clusters[i]
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                s = float(sim[np.ix_(ci, cj)].min())
                if s > best_sim + 1e-12:
                    best_sim = s
                    best_pair = (i, j)
        if best_pair is None or best_sim < float(min_similarity):
            break
        i, j = best_pair
        clusters[i] = sorted(clusters[i] + clusters[j])
        clusters.pop(j)
    # Deterministic class ordering by smallest member token ID.
    ordered = sorted(
        ([active[idx] for idx in cluster] for cluster in clusters),
        key=lambda members: members[0],
    )
    class_map = [0] * vocab_size
    for cid, members in enumerate(ordered, start=1):
        for tok in members:
            class_map[tok] = cid
    return tuple(class_map), len(ordered) + 1


def discover_anchor_tokens(
    stream,
    vocab_size: int,
    *,
    max_anchors: int = 4,
    min_share: float = 0.04,
    min_entropy_bits: float = 1.0,
) -> tuple[int, ...]:
    """Unsupervised discovery of recurring structural anchor tokens.

    Selects frequent tokens surrounded by diverse predecessor/successor contexts
    (high share and high boundary entropy) strictly from the training stream.
    """
    if type(vocab_size) is not int or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    if type(max_anchors) is not int or max_anchors < 1:
        raise ValueError("max_anchors must be a positive integer")
    tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
    n = len(tokens)
    if n < 4 or vocab_size <= 1:
        return ()
    safe = np.clip(tokens, 0, vocab_size - 1)
    prev_counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    next_counts = np.zeros((vocab_size, vocab_size), dtype=np.float64)
    np.add.at(next_counts, (safe[:-1], safe[1:]), 1.0)
    np.add.at(prev_counts, (safe[1:], safe[:-1]), 1.0)
    counts = np.bincount(safe, minlength=vocab_size).astype(np.float64)
    ranked = []
    for tok in range(1, vocab_size):
        share = float(counts[tok] / n)
        if share < float(min_share):
            continue
        hp = _row_entropy_bits(prev_counts[tok])
        hn = _row_entropy_bits(next_counts[tok])
        if max(hp, hn) < float(min_entropy_bits):
            continue
        score = share * (0.5 * hp + 0.5 * hn)
        ranked.append((-score, tok))
    ranked.sort()
    return tuple(tok for _, tok in ranked[:max_anchors])


def _row_entropy_bits(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    p = counts[counts > 0.0] / total
    return float(-np.sum(p * np.log2(p)))
