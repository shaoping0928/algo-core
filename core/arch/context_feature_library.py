"""Growable generic context feature library and profiler.

Feature nodes are explicit, versioned hypotheses with parameters, lifecycle
state and validation evidence.  The profiler turns a symbol stream into one
categorical bucket per active feature node at every prediction position.  The
built-in kinds are task-agnostic primitives/compositions over symbol streams.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping

import numpy as np

SUPPORTED_FEATURE_KINDS = (
    "symbol_offset",
    "segment_start",
    "segment_length",
    "symbol_recency",
    "window_diversity",
    "segment_dominant",
    "suffix_recency",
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
    validation_nll_before: float = float("nan")
    validation_nll_after: float = float("nan")
    validated_tokens: int = 0
    last_seen: int = 0

    def observe_validation(
        self, nll_before: float, nll_after: float, tokens: int,
    ):
        if not isfinite(nll_before) or not isfinite(nll_after):
            raise ValueError("validation NLL must be finite")
        if type(tokens) is not int or tokens < 0:
            raise ValueError("tokens must be a nonnegative integer")
        gain = float(nll_before) - float(nll_after)
        relative_gain = gain / max(abs(float(nll_before)), 1e-12)
        self.evaluations += 1
        self.validation_gain_sum += gain
        self.validation_gain_last = gain
        self.relative_gain_sum += relative_gain
        self.relative_gain_last = relative_gain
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
    """Reject features whose bucket content is a role or degenerate proxy."""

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
        if role_mi is not None and role_mi > self.max_role_mi:
            return "role_proxy"
        if audit.normalized_entropy < self.min_normalized_entropy:
            return "low_bucket_entropy"
        if audit.top_bucket_share > self.max_top_bucket_share:
            return "top_bucket_collapse"
        return None


class ContextFeatureLibrary:
    """Bounded feature registry with versioning and validation lifecycle."""

    def __init__(
        self, *, max_nodes: int = 256, promotion_gain: float = 0.0,
        promotion_relative_gain: float = 0.0, min_validations: int = 1,
    ):
        if type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("max_nodes must be a positive integer")
        if type(min_validations) is not int or min_validations < 1:
            raise ValueError("min_validations must be a positive integer")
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
        gain = node.evidence.observe_validation(
            nll_before, nll_after, tokens,
        )
        threshold = (
            self.promotion_gain if promote_gain is None
            else float(promote_gain)
        )
        relative_threshold = (
            self.promotion_relative_gain
            if promote_relative_gain is None
            else float(promote_relative_gain)
        )
        relative_gain = node.evidence.relative_gain_last
        if node.status == "candidate":
            passed = (
                gain > threshold and relative_gain > relative_threshold
            )
            if not passed:
                node.evidence.rejections += 1
            elif (
                node.evidence.evaluations >= self.min_validations
                and node.evidence.rejections == 0
                and node.evidence.mean_gain > threshold
                and node.evidence.mean_relative_gain > relative_threshold
            ):
                node.status = "active"
        return gain


def feature_bucket_count(
    node: ContextFeatureNode, vocab_size: int,
    library: ContextFeatureLibrary | None = None,
) -> int:
    if node.kind in ("symbol_offset", "segment_start", "segment_dominant"):
        return vocab_size + 1
    if node.kind in ("segment_length", "symbol_recency", "suffix_recency"):
        return len(node.params["buckets"]) + 1
    if node.kind == "window_diversity":
        return len(node.params["buckets"])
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


class FeatureProfiler:
    """Convert a symbol stream to categorical buckets for feature nodes."""

    def __init__(self, library: ContextFeatureLibrary, vocab):
        if not isinstance(library, ContextFeatureLibrary):
            raise TypeError("library must be ContextFeatureLibrary")
        self.library = library
        self.vocab = [str(item) for item in vocab]
        if not self.vocab:
            raise ValueError("vocab must be nonempty")
        self.vocab_size = len(self.vocab)
        self._newline_ids = {
            index for index, symbol in enumerate(self.vocab)
            if "\n" in symbol
        }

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
        if node.kind == "segment_start":
            out = np.zeros(n, dtype=np.int64)
            last_newline = -1
            for position in range(n):
                token = int(safe[position])
                if token in self._newline_ids:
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
                if token in self._newline_ids:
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
                if token in self._newline_ids:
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
                return combined % count
            return combined
        raise ValueError(f"unknown kind: {node.kind!r}")

    def profiles(self, stream, nodes=None) -> dict[str, np.ndarray]:
        selected = (
            self.library.active_nodes() if nodes is None else tuple(nodes)
        )
        return {node.key: self.buckets(stream, node) for node in selected}

    def audit(self, stream, node: ContextFeatureNode) -> FeatureContentAudit:
        buckets = self.buckets(stream, node)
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
