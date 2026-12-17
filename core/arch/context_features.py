"""Generic context features for symbol sequences.

The feature model is an opt-in, task-agnostic companion to
``SymbolWorldModel``.  It extracts two kinds of context information from a
symbol stream:

* multi-order suffix statistics (interpolated backoff n-grams);
* generic structural descriptors computed from local symbol categories,
  line position and run length.

No task-specific field names or labels are used.  The model exposes next-token
distributions that can be mixed with a neural/symbol base model or used as an
independent expert.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class ContextFeatureConfig:
    orders: tuple[int, ...] = (1, 2, 3, 4, 6)
    alpha: float = 0.2
    structural_alpha: float = 1.0
    structural_weight: float = 0.4
    max_line_scan: int = 24
    line_bucket: int = 4
    run_limit: int = 3

    def __post_init__(self):
        orders = tuple(self.orders)
        if not orders or any(type(order) is not int or order < 1 for order in orders):
            raise ValueError("orders must be positive integers")
        object.__setattr__(self, "orders", tuple(sorted(set(orders))))
        for name in ("alpha", "structural_alpha"):
            value = getattr(self, name)
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")
        if (isinstance(self.structural_weight, bool)
                or not isinstance(self.structural_weight, (int, float))
                or not isfinite(self.structural_weight)
                or not 0.0 <= self.structural_weight <= 1.0):
            raise ValueError("structural_weight must be in [0, 1]")
        for name in ("max_line_scan", "line_bucket", "run_limit"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


def _symbol_category(char):
    if char == "\n":
        return "nl"
    if char.isspace():
        return "space"
    code = ord(char)
    if 0x4E00 <= code <= 0x9FFF:
        return "han"
    if char.isdigit():
        return "digit"
    if char.isalpha():
        return "latin"
    if char in "，。！？；：、,.!?;:\"'“”‘’()（）[]{}":
        return "punct"
    return "other"


class SuffixContextModel:
    """Interpolated suffix count model over a fixed symbol vocabulary."""

    def __init__(self, vocab_size: int, config: ContextFeatureConfig):
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        if not isinstance(config, ContextFeatureConfig):
            raise TypeError("config must be ContextFeatureConfig")
        self.vocab_size = int(vocab_size)
        self.config = config
        self.tables = {order: {} for order in config.orders}

    def fit(self, stream):
        stream = np.asarray(stream, dtype=np.int64).reshape(-1)
        for index in range(1, len(stream)):
            target = int(stream[index])
            if target <= 0 or target >= self.vocab_size:
                continue
            for order in self.config.orders:
                if index < order:
                    continue
                key = tuple(int(item) for item in stream[index - order:index])
                counts = self.tables[order].get(key)
                if counts is None:
                    counts = {}
                    self.tables[order][key] = counts
                counts[target] = counts.get(target, 0) + 1
        return self

    def distribution(self, stream, position: int) -> np.ndarray:
        """Next-symbol distribution after ``stream[position]``."""
        if position < 0 or position >= len(stream):
            raise ValueError("position out of range")
        p = np.full(
            self.vocab_size, 1.0 / self.vocab_size, dtype=np.float64,
        )
        for order in self.config.orders:
            if position + 1 < order:
                continue
            key = tuple(
                int(item) for item in stream[position + 1 - order:position + 1]
            )
            counts = self.tables[order].get(key)
            if not counts:
                continue
            total = sum(counts.values())
            next_p = self.config.alpha * p
            for token, count in counts.items():
                next_p[token] += count
            next_p /= total + self.config.alpha
            p = next_p
        return p


class StructuralContextModel:
    """Count model conditioned on generic local structural descriptors."""

    def __init__(self, vocab, config: ContextFeatureConfig):
        if not isinstance(config, ContextFeatureConfig):
            raise TypeError("config must be ContextFeatureConfig")
        self.vocab = list(vocab)
        if not self.vocab:
            raise ValueError("vocab must be nonempty")
        self.vocab_size = len(self.vocab)
        self.config = config
        self.counts: dict[tuple, dict[int, int]] = {}
        self._category_cache: dict[int, str] = {}

    def _category(self, token: int) -> str:
        value = self._category_cache.get(token)
        if value is None:
            char = self.vocab[token] if 0 <= token < len(self.vocab) else ""
            value = _symbol_category(char) if len(char) == 1 else "unk"
            self._category_cache[token] = value
        return value

    def _descriptor(self, stream, position: int):
        token = int(stream[position])
        previous = int(stream[position - 1]) if position > 0 else 0
        run = 1
        while (
            position - run >= 0
            and int(stream[position - run]) == token
            and run < self.config.run_limit
        ):
            run += 1
        line_pos = 0
        scan = position
        while scan >= 0 and line_pos < self.config.max_line_scan:
            symbol = int(stream[scan])
            if symbol < 0 or symbol >= len(self.vocab):
                break
            if self.vocab[symbol] == "\n":
                break
            line_pos += 1
            scan -= 1
        return (
            self._category(token),
            self._category(previous),
            line_pos // self.config.line_bucket,
            min(run, self.config.run_limit),
        )

    def fit(self, stream):
        stream = np.asarray(stream, dtype=np.int64).reshape(-1)
        for position in range(len(stream) - 1):
            target = int(stream[position + 1])
            if target <= 0 or target >= self.vocab_size:
                continue
            key = self._descriptor(stream, position)
            counts = self.counts.get(key)
            if counts is None:
                counts = {}
                self.counts[key] = counts
            counts[target] = counts.get(target, 0) + 1
        return self

    def distribution(self, stream, position: int) -> np.ndarray:
        if position < 0 or position >= len(stream):
            raise ValueError("position out of range")
        key = self._descriptor(stream, position)
        counts = self.counts.get(key)
        alpha = self.config.structural_alpha
        p = np.full(
            self.vocab_size, alpha / self.vocab_size, dtype=np.float64,
        )
        if counts:
            for token, count in counts.items():
                p[token] += count
        return p / max(float(p.sum()), 1e-12)


@dataclass(frozen=True)
class ContextVectorConfig:
    dim: int = 32
    window: int = 8
    orders: tuple[int, ...] = (2, 3, 4, 6)
    max_line_scan: int = 24
    line_bucket: int = 4
    run_limit: int = 3

    def __post_init__(self):
        if type(self.dim) is not int or self.dim < 1:
            raise ValueError("dim must be a positive integer")
        if type(self.window) is not int or self.window < 1:
            raise ValueError("window must be a positive integer")
        orders = tuple(self.orders)
        if not orders or any(type(order) is not int or order < 1 for order in orders):
            raise ValueError("orders must be positive integers")
        object.__setattr__(self, "orders", tuple(sorted(set(orders))))
        for name in ("max_line_scan", "line_bucket", "run_limit"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


_CATEGORY_IDS = {
    "nl": 1, "space": 2, "han": 3, "digit": 4,
    "latin": 5, "punct": 6, "other": 7, "unk": 8,
}


class ContextVectorizer:
    """Deterministic hashed generic context feature vectorizer."""

    def __init__(self, vocab, config: ContextVectorConfig | None = None):
        self.vocab = [str(item) for item in vocab]
        if not self.vocab:
            raise ValueError("vocab must be nonempty")
        self.config = config or ContextVectorConfig()
        self.vocab_size = len(self.vocab)
        self._category_cache: dict[int, int] = {}

    def _category_id(self, token: int) -> int:
        value = self._category_cache.get(token)
        if value is None:
            char = self.vocab[token] if 0 <= token < len(self.vocab) else ""
            category = _symbol_category(char) if len(char) == 1 else "unk"
            value = _CATEGORY_IDS.get(category, 7)
            self._category_cache[token] = value
        return value

    @staticmethod
    def _hash_values(salt: int, values, dim: int) -> int:
        h = (2166136261 ^ int(salt)) & 0xffffffff
        for value in values:
            h ^= int(value) & 0xffffffff
            h = (h * 16777619) & 0xffffffff
            h ^= h >> 13
        return h % dim

    def _structural(self, stream, position: int):
        token = int(stream[position])
        previous = int(stream[position - 1]) if position > 0 else 0
        run = 1
        while (
            position - run >= 0
            and int(stream[position - run]) == token
            and run < self.config.run_limit
        ):
            run += 1
        line_pos = 0
        scan = position
        while scan >= 0 and line_pos < self.config.max_line_scan:
            symbol = int(stream[scan])
            if symbol < 0 or symbol >= len(self.vocab):
                break
            if self.vocab[symbol] == "\n":
                break
            line_pos += 1
            scan -= 1
        return (
            self._category_id(token),
            self._category_id(previous),
            line_pos // self.config.line_bucket,
            min(run, self.config.run_limit),
        )

    def encode_position(self, stream, position: int) -> np.ndarray:
        stream_len = len(stream)
        if stream_len == 0:
            raise ValueError("stream must be nonempty")
        if position < 0 or position >= stream_len:
            raise ValueError("position out of range")
        dim = self.config.dim
        vector = np.zeros(dim, dtype=np.float32)
        for offset in range(min(self.config.window, position + 1)):
            token = int(stream[position - offset])
            index = self._hash_values(
                1000 + offset, (token,), dim,
            )
            vector[index] += 1.0
        for order in self.config.orders:
            if position + 1 < order:
                continue
            values = [
                int(stream[index])
                for index in range(position + 1 - order, position + 1)
            ]
            index = self._hash_values(
                2000 + order, values, dim,
            )
            vector[index] += 1.0
        structural = self._structural(stream, position)
        for part, value in enumerate(structural):
            index = self._hash_values(
                3000 + part, (value,), dim,
            )
            vector[index] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm > 1e-12:
            vector /= norm
        return vector

    def encode(self, stream) -> np.ndarray:
        stream = np.asarray(stream, dtype=np.int64).reshape(-1)
        n = max(len(stream) - 1, 0)
        out = np.empty((n, self.config.dim), dtype=np.float32)
        for position in range(n):
            out[position] = self.encode_position(stream, position)
        return out


class ContextFeatureModel:
    """Combined suffix + structural context feature expert."""

    def __init__(
        self, vocab, config: ContextFeatureConfig | None = None,
    ):
        self.config = config or ContextFeatureConfig()
        self.vocab = [str(item) for item in vocab]
        if not self.vocab:
            raise ValueError("vocab must be nonempty")
        self.vocab_size = len(self.vocab)
        self.suffix = SuffixContextModel(self.vocab_size, self.config)
        self.structural = StructuralContextModel(self.vocab, self.config)

    def fit(self, stream):
        self.suffix.fit(stream)
        self.structural.fit(stream)
        return self

    def suffix_distribution(self, stream, position: int) -> np.ndarray:
        return self.suffix.distribution(stream, position)

    def structural_distribution(self, stream, position: int) -> np.ndarray:
        return self.structural.distribution(stream, position)

    def distribution(
        self, stream, position: int, *,
        structural_weight: float | None = None,
    ) -> np.ndarray:
        weight = (
            self.config.structural_weight
            if structural_weight is None else float(structural_weight)
        )
        if not 0.0 <= weight <= 1.0:
            raise ValueError("structural_weight must be in [0, 1]")
        suffix = self.suffix.distribution(stream, position)
        structural = self.structural.distribution(stream, position)
        return (1.0 - weight) * suffix + weight * structural

    def separate_probabilities(self, stream):
        stream = np.asarray(stream, dtype=np.int64).reshape(-1)
        n = max(len(stream) - 1, 0)
        suffix = np.empty((n, self.vocab_size), dtype=np.float32)
        structural = np.empty((n, self.vocab_size), dtype=np.float32)
        for position in range(n):
            suffix[position] = self.suffix.distribution(stream, position)
            structural[position] = self.structural.distribution(
                stream, position,
            )
        return suffix, structural

    def probabilities(
        self, stream, *, structural_weight: float | None = None,
    ) -> np.ndarray:
        weight = (
            self.config.structural_weight
            if structural_weight is None else float(structural_weight)
        )
        if not 0.0 <= weight <= 1.0:
            raise ValueError("structural_weight must be in [0, 1]")
        suffix, structural = self.separate_probabilities(stream)
        return (
            (1.0 - weight) * suffix + weight * structural
        ).astype(np.float32)
