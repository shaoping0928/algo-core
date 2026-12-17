"""Structured and experience-based scoring for fuzzy pointer candidates.

Scores combine generic descriptor compatibility with self-supervised outcome
statistics.  No task-specific fields or hand-written utility labels are used:
callers supply generic descriptors, and experience entries only store whether a
candidate prediction reduced or increased next-observation loss.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping

import numpy as np


def _is_number(value) -> bool:
    return isinstance(
        value, (int, float, np.integer, np.floating),
    ) and not isinstance(value, bool)


def _vector(value):
    if isinstance(value, np.ndarray):
        array = value.astype(float).reshape(-1)
        return array if array.size else None
    if isinstance(value, (list, tuple)) and value and all(
        _is_number(item) for item in value
    ):
        return np.asarray(value, dtype=float).reshape(-1)
    return None


def descriptor_similarity(left, right) -> float:
    """Compare two generic descriptors without requiring a task schema."""
    if left is None or right is None:
        return 0.0
    left_vector, right_vector = _vector(left), _vector(right)
    if left_vector is not None or right_vector is not None:
        if (left_vector is None or right_vector is None
                or left_vector.shape != right_vector.shape):
            return 0.0
        if not (np.isfinite(left_vector).all()
                and np.isfinite(right_vector).all()):
            return 0.0
        left_norm = float(np.linalg.norm(left_vector))
        right_norm = float(np.linalg.norm(right_vector))
        if left_norm <= 1e-12 or right_norm <= 1e-12:
            return 1.0 if np.allclose(left_vector, right_vector) else 0.0
        value = float(left_vector @ right_vector / (left_norm * right_norm))
        return max(0.0, min(1.0, value))
    if isinstance(left, (frozenset, set)) and isinstance(
        right, (frozenset, set)
    ):
        union = left | right
        return 1.0 if not union else len(left & right) / len(union)
    return 1.0 if left == right else 0.0


def mapping_similarity(query: Mapping, candidate: Mapping) -> float:
    """Similarity over shared channel names, penalising missing channels."""
    if not query or not candidate:
        return 0.0
    shared = set(query) & set(candidate)
    if not shared:
        return 0.0
    union = set(query) | set(candidate)
    total = sum(
        descriptor_similarity(query[key], candidate[key])
        for key in shared
    )
    return total / len(union)


def tags_similarity(left, right) -> float:
    if not left or not right:
        return 0.0
    left_set, right_set = set(left), set(right)
    union = left_set | right_set
    return 1.0 if not union else len(left_set & right_set) / len(union)


@dataclass(frozen=True)
class ContextProfile:
    """Generic write-time/query descriptors carried by a memory node.

    ``channels`` describe the node content itself; ``context`` describes the
    situation in which it was recorded; ``tags`` holds generic discrete cues.
    Channel names and descriptor representations are chosen by the caller.
    """

    channels: Mapping[str, object] = field(default_factory=dict)
    context: Mapping[str, object] = field(default_factory=dict)
    tags: tuple = ()
    version: int = 0

    def __post_init__(self):
        channels = dict(self.channels or {})
        context = dict(self.context or {})
        for name, values in (("channels", channels), ("context", context)):
            for key in values:
                if not isinstance(key, str) or not key:
                    raise ValueError(f"{name} keys must be nonempty strings")
        tags = tuple(self.tags or ())
        for tag in tags:
            hash(tag)
        if type(self.version) is not int or self.version < 0:
            raise ValueError("version must be a nonnegative integer")
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "tags", tags)


def _aggregate_mapping(mappings):
    keys = set.intersection(*(set(item) for item in mappings))
    result = {}
    for key in sorted(keys):
        values = [item[key] for item in mappings]
        vectors = [_vector(value) for value in values]
        if all(vector is not None for vector in vectors) and len({
            vector.shape for vector in vectors
        }) == 1 and vectors[0] is not None:
            if all(np.isfinite(vector).all() for vector in vectors):
                result[key] = tuple(np.mean(vectors, axis=0).tolist())
                continue
        first = values[0]
        if all(value == first for value in values[1:]):
            result[key] = first
    return result


def aggregate_profiles(profiles) -> ContextProfile | None:
    """Build a summary profile from child profiles without inventing fields."""
    items = [
        profile for profile in profiles
        if isinstance(profile, ContextProfile)
    ]
    if not items:
        return None
    tags = tuple(dict.fromkeys(
        tag for profile in items for tag in profile.tags
    ))
    return ContextProfile(
        channels=_aggregate_mapping([item.channels for item in items]),
        context=_aggregate_mapping([item.context for item in items]),
        tags=tags,
        version=max(item.version for item in items),
    )


def profile_affinity(
    query: ContextProfile | None,
    candidate: ContextProfile | None,
) -> float:
    """Coarse region score from the applicable profile components."""
    if query is None or candidate is None:
        return 0.0
    parts = []
    if query.channels and candidate.channels:
        parts.append(mapping_similarity(query.channels, candidate.channels))
    if query.context and candidate.context:
        parts.append(mapping_similarity(query.context, candidate.context))
    if query.tags and candidate.tags:
        parts.append(tags_similarity(query.tags, candidate.tags))
    return sum(parts) / len(parts) if parts else 0.0


@dataclass(frozen=True)
class StructuredScore:
    content: float = 0.0
    context: float = 0.0
    tags: float = 0.0
    structure: float = 0.0
    exact_support: float = 0.0
    total: float = 0.0


@dataclass(frozen=True)
class ExperienceScore:
    positive_rate: float = 0.5
    mean_gain: float = 0.0
    support: int = 0
    confidence: float = 0.0
    node_support: int = 0


@dataclass(frozen=True)
class CandidateScore:
    structured: StructuredScore
    experience: ExperienceScore
    total: float

    def adoptable(self, threshold: float = 0.5) -> bool:
        if self.total <= threshold:
            return False
        if self.experience.support > 0 and self.experience.mean_gain <= 0.0:
            return False
        return True


@dataclass
class ExperienceEntry:
    attempts: int = 0
    positive: int = 0
    negative: int = 0
    gain_sum: float = 0.0
    gain_square_sum: float = 0.0
    conflicts: int = 0
    last_seen: int = 0

    def observe(self, gain: float, *, step: int, conflict: bool = False):
        if not isfinite(gain):
            raise ValueError("gain must be finite")
        self.attempts += 1
        self.positive += int(gain > 0.0)
        self.negative += int(gain < 0.0)
        self.gain_sum += float(gain)
        self.gain_square_sum += float(gain) * float(gain)
        self.conflicts += int(conflict)
        self.last_seen = int(step)

    @property
    def mean_gain(self) -> float:
        return self.gain_sum / self.attempts if self.attempts else 0.0

    @property
    def positive_rate(self) -> float:
        return self.positive / self.attempts if self.attempts else 0.0


class ExperienceTable:
    """Bounded hierarchical table from evidence pattern to outcome statistics."""

    def __init__(
        self,
        *,
        capacity: int = 256,
        node_capacity: int = 256,
        prior_strength: float = 1.0,
    ):
        for name, value in (
            ("capacity", capacity), ("node_capacity", node_capacity),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(prior_strength, bool)
                or not isinstance(prior_strength, (int, float))
                or not isfinite(prior_strength) or prior_strength <= 0):
            raise ValueError("prior_strength must be positive and finite")
        self.capacity = int(capacity)
        self.node_capacity = int(node_capacity)
        self.prior_strength = float(prior_strength)
        self.entries: OrderedDict = OrderedDict()
        self.nodes: OrderedDict = OrderedDict()
        self.step = 0

    def _prefix_stats(self, signature, length):
        prefix = tuple(signature[:length])
        attempts = positive = negative = 0
        gain_sum = 0.0
        for key, entry in self.entries.items():
            if len(key) >= length and tuple(key[:length]) == prefix:
                attempts += entry.attempts
                positive += entry.positive
                negative += entry.negative
                gain_sum += entry.gain_sum
        return attempts, positive, negative, gain_sum

    def query(
        self, signature, *, node_id=None, prior: float = 0.5,
        min_prefix: int = 0,
    ):
        if type(min_prefix) is not int or not 0 <= min_prefix <= len(signature):
            raise ValueError("min_prefix must be within the signature length")
        prior = max(0.0, min(1.0, float(prior)))
        attempts = positive = negative = 0
        gain_sum = 0.0
        for length in range(len(signature), min_prefix - 1, -1):
            attempts, positive, negative, gain_sum = self._prefix_stats(
                signature, length,
            )
            if attempts:
                break
        confidence = 0.0
        mean_gain = 0.0
        rate = prior
        if attempts:
            confidence = attempts / (attempts + self.prior_strength)
            mean_gain = confidence * (gain_sum / attempts)
            rate = (
                confidence * (positive / attempts)
                + (1.0 - confidence) * prior
            )
        node_support = 0
        entry = None if node_id is None else self.nodes.get(node_id)
        if entry is not None and entry.attempts:
            node_support = entry.attempts
            node_confidence = entry.attempts / (
                entry.attempts + self.prior_strength
            )
            rate = (
                node_confidence * entry.positive_rate
                + (1.0 - node_confidence) * rate
            )
            mean_gain = (
                node_confidence * entry.mean_gain
                + (1.0 - node_confidence) * mean_gain
            )
            confidence = 1.0 - (1.0 - confidence) * (1.0 - node_confidence)
        return ExperienceScore(
            positive_rate=max(0.0, min(1.0, rate)),
            mean_gain=float(mean_gain),
            support=attempts,
            confidence=confidence,
            node_support=node_support,
        )

    def update(
        self, signature, gain: float, *, node_id=None, conflict: bool = False,
    ):
        self.step += 1
        entry = self.entries.get(signature)
        if entry is None:
            entry = ExperienceEntry()
            self.entries[signature] = entry
        entry.observe(gain, step=self.step, conflict=conflict)
        self.entries.move_to_end(signature)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        if node_id is not None:
            node_entry = self.nodes.get(node_id)
            if node_entry is None:
                node_entry = ExperienceEntry()
                self.nodes[node_id] = node_entry
            node_entry.observe(gain, step=self.step, conflict=conflict)
            self.nodes.move_to_end(node_id)
            while len(self.nodes) > self.node_capacity:
                self.nodes.popitem(last=False)


class RationalityScorer:
    """Combine structured compatibility with empirical gain statistics."""

    def __init__(
        self,
        *,
        bins: int = 3,
        use_experience: bool = True,
        use_node_experience: bool = True,
        table: ExperienceTable | None = None,
        capacity: int = 256,
        node_capacity: int = 256,
        prior_strength: float = 1.0,
    ):
        if type(bins) is not int or bins < 1:
            raise ValueError("bins must be a positive integer")
        if type(use_experience) is not bool:
            raise ValueError("use_experience must be a boolean")
        if type(use_node_experience) is not bool:
            raise ValueError("use_node_experience must be a boolean")
        self.bins = int(bins)
        self.use_experience = use_experience
        self.use_node_experience = use_node_experience
        self.table = table or ExperienceTable(
            capacity=capacity, node_capacity=node_capacity,
            prior_strength=prior_strength,
        )

    def _node_key(self, candidate):
        if not self.use_node_experience:
            return None
        key = getattr(candidate, "node_key", None)
        return key if key is not None else getattr(candidate, "node_id", None)

    def structured_score(self, query_profile, candidate) -> StructuredScore:
        profile = getattr(candidate, "profile", None)
        content = context = tags = 0.0
        parts = []
        if isinstance(query_profile, ContextProfile) and isinstance(
            profile, ContextProfile
        ):
            if query_profile.channels and profile.channels:
                content = mapping_similarity(
                    query_profile.channels, profile.channels,
                )
                parts.append(content)
            if query_profile.context and profile.context:
                context = mapping_similarity(
                    query_profile.context, profile.context,
                )
                parts.append(context)
            if query_profile.tags and profile.tags:
                tags = tags_similarity(query_profile.tags, profile.tags)
                parts.append(tags)
        structure = float(getattr(candidate, "region_score", 0.0) or 0.0)
        if structure > 0.0:
            parts.append(structure)
        base = sum(parts) / len(parts) if parts else 0.0
        exact = 1.0 if getattr(candidate, "exact", False) else 0.0
        total = max(base, exact)
        return StructuredScore(
            content=float(content), context=float(context),
            tags=float(tags), structure=float(structure),
            exact_support=exact, total=float(total),
        )

    def _bin(self, value: float) -> int:
        value = max(0.0, min(1.0, float(value)))
        return min(self.bins - 1, int(value * self.bins))

    def signature(self, candidate, structured: StructuredScore) -> tuple:
        profile = getattr(candidate, "profile", None)
        version = profile.version if isinstance(profile, ContextProfile) else 0
        source = getattr(candidate, "source_kind", "element")
        return (
            f"scope={source};profile={int(version)}",
            f"exact={int(getattr(candidate, 'exact', False))}",
            f"content={self._bin(structured.content)}",
            f"context={self._bin(structured.context)}",
            f"tags={self._bin(structured.tags)}",
            f"structure={self._bin(structured.structure)}",
        )

    def score(self, query_profile, candidate) -> CandidateScore:
        structured = self.structured_score(query_profile, candidate)
        if self.use_experience:
            signature = self.signature(candidate, structured)
            experience = self.table.query(
                signature, node_id=self._node_key(candidate),
                prior=structured.total, min_prefix=1,
            )
        else:
            experience = ExperienceScore(
                positive_rate=structured.total,
                mean_gain=0.0, support=0, confidence=0.0, node_support=0,
            )
        # Experience reinforces or penalises the continuous structured score
        # instead of replacing it with a coarse table bucket.  This keeps fine
        # candidate differences alive while still allowing repeated outcome
        # evidence to change ranking.
        factor = 1.0 + experience.confidence * (
            2.0 * experience.positive_rate - 1.0
        )
        total = max(0.0, structured.total * factor)
        return CandidateScore(
            structured=structured,
            experience=experience,
            total=float(total),
        )

    def observe(self, candidate, structured: StructuredScore, gain: float):
        if not self.use_experience:
            return None
        signature = self.signature(candidate, structured)
        self.table.update(signature, gain, node_id=self._node_key(candidate))
        return signature
