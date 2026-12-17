"""Verified long-range memory over hidden-state keys.

The memory stores stride-sampled ``(key, target)`` pairs from a training
stream.  Retrieval returns a top-k target distribution together with generic
verification statistics (top similarity, score gap and prediction margin) so a
caller can gate memory use instead of mixing it everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class VerifiedMemoryConfig:
    k: int = 16
    temperature: float = 0.1
    stride: int = 8
    similarity_threshold: float = 0.5
    confidence_threshold: float = 0.0
    weight: float = 0.1
    batch: int = 256
    center_keys: bool = False
    whiten_keys: bool = False
    whitening_ridge: float = 1e-2

    def __post_init__(self):
        for name in ("k", "stride", "batch"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(self.temperature, bool)
                or not isinstance(self.temperature, (int, float))
                or not isfinite(self.temperature)
                or self.temperature <= 0):
            raise ValueError("temperature must be positive and finite")
        for name in ("similarity_threshold", "confidence_threshold", "weight"):
            value = getattr(self, name)
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value)
                    or not 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("center_keys", "whiten_keys"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if (isinstance(self.whitening_ridge, bool)
                or not isinstance(self.whitening_ridge, (int, float))
                or not isfinite(self.whitening_ridge)
                or self.whitening_ridge <= 0):
            raise ValueError("whitening_ridge must be positive and finite")


def _normalize_rows(matrix, *, fallback):
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.size == 0:
        return matrix
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norm, fallback)


class VerifiedLongRangeMemory:
    """Bounded hidden-key memory with confidence statistics and gating."""

    def __init__(self, config: VerifiedMemoryConfig | None = None):
        self.config = config or VerifiedMemoryConfig()
        self.keys = np.zeros((0, 0), dtype=np.float32)
        self.targets = np.zeros(0, dtype=np.int64)
        self.vocab_size = 0
        self.mean = None
        self.projection = None

    def build(
        self, hidden_states, targets, *, stride: int | None = None,
        vocab_size: int | None = None,
    ):
        hidden = np.asarray(hidden_states, dtype=np.float32)
        target_array = np.asarray(targets, dtype=np.int64).reshape(-1)
        if hidden.ndim != 2:
            raise ValueError("hidden_states must be 2D")
        total = min(len(hidden), len(target_array))
        step = self.config.stride if stride is None else int(stride)
        if step < 1:
            raise ValueError("stride must be positive")
        max_target = int(target_array.max()) if len(target_array) else 0
        if vocab_size is None:
            vocab_size = max_target + 1
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        if vocab_size <= max_target:
            raise ValueError("vocab_size must cover target ids")
        self.vocab_size = int(vocab_size)
        self.mean = None
        self.projection = None
        indices = [
            index for index in range(0, total, step)
            if target_array[index] > 0
        ]
        if not indices:
            self.keys = np.zeros((0, hidden.shape[1]), dtype=np.float32)
            self.targets = np.zeros(0, dtype=np.int64)
            return self
        raw = hidden[indices].astype(np.float32)
        if self.config.center_keys or self.config.whiten_keys:
            self.mean = raw.mean(axis=0).astype(np.float32)
            transformed = raw - self.mean
        else:
            transformed = raw
        if self.config.whiten_keys:
            centered = transformed.astype(np.float64)
            covariance = (
                centered.T @ centered / max(float(len(centered)), 1.0)
            )
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            eigenvalues = np.maximum(eigenvalues, 0.0)
            scale = max(float(eigenvalues.mean()), 1e-6)
            ridge = self.config.whitening_ridge * scale
            inverse_root = 1.0 / np.sqrt(eigenvalues + ridge)
            self.projection = (
                (eigenvectors * inverse_root) @ eigenvectors.T
            ).astype(np.float32)
            transformed = (
                centered @ self.projection.astype(np.float64)
            ).astype(np.float32)
        self.keys = _normalize_rows(transformed, fallback=1e-12)
        self.targets = target_array[indices].copy()
        return self

    @property
    def size(self) -> int:
        return int(len(self.targets))

    def retrieve(self, query_hidden, *, batch: int | None = None):
        query = np.asarray(query_hidden, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        if query.ndim != 2:
            raise ValueError("query_hidden must be 1D or 2D")
        n = len(query)
        if self.size == 0:
            raise ValueError("memory is empty; call build first")
        vocab_size = self.vocab_size
        if query.shape[1] != self.keys.shape[1]:
            raise ValueError("query hidden width does not match memory keys")
        query = query.astype(np.float32)
        if self.mean is not None:
            query = query - self.mean
        if self.projection is not None:
            query = query @ self.projection
        query = _normalize_rows(query, fallback=1e-12)
        k = min(self.config.k, self.size)
        batch = self.config.batch if batch is None else int(batch)
        if batch < 1:
            raise ValueError("batch must be positive")
        out = np.zeros((n, vocab_size), dtype=np.float32)
        top_similarity = np.zeros(n, dtype=np.float32)
        score_gap = np.zeros(n, dtype=np.float32)
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            scores = query[start:stop] @ self.keys.T
            top = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
            top_scores = np.take_along_axis(scores, top, axis=1)
            order = np.argsort(-top_scores, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            top_scores = np.take_along_axis(top_scores, order, axis=1)
            top_similarity[start:stop] = top_scores[:, 0]
            if k > 1:
                score_gap[start:stop] = top_scores[:, 0] - top_scores[:, 1]
            weights = np.exp(
                (top_scores - top_scores[:, :1])
                / max(self.config.temperature, 1e-6)
            )
            weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
            rows = np.repeat(np.arange(start, stop), k)
            columns = self.targets[top].reshape(-1)
            np.add.at(out, (rows, columns), weights.reshape(-1))
        if vocab_size > 1:
            second = np.partition(out, -2, axis=1)[:, -2]
        else:
            second = np.zeros(n, dtype=np.float32)
        confidence = out.max(axis=1) - second
        return out, top_similarity, score_gap, confidence.astype(np.float32)

    def active_mask(self, top_similarity, confidence):
        similarity = np.asarray(top_similarity, dtype=np.float32)
        confidence = np.asarray(confidence, dtype=np.float32)
        return (
            (similarity >= self.config.similarity_threshold)
            & (confidence >= self.config.confidence_threshold)
        )

    def apply(
        self, base_probs, memory_probs, top_similarity, confidence, *,
        vocab_size: int | None = None, weight: float | None = None,
    ):
        base = np.asarray(base_probs, dtype=np.float64)
        memory = np.asarray(memory_probs, dtype=np.float64)
        if base.ndim == 1:
            base = base.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        if memory.ndim == 1:
            memory = memory.reshape(1, -1)
        if base.shape != memory.shape:
            raise ValueError("base_probs and memory_probs shapes differ")
        weight = self.config.weight if weight is None else float(weight)
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        active = self.active_mask(top_similarity, confidence)
        active = np.asarray(active, dtype=bool).reshape(-1)
        if len(active) != len(base):
            raise ValueError("gate statistics length mismatch")
        result = base.copy()
        if np.any(active):
            result[active] = (
                (1.0 - weight) * result[active]
                + weight * memory[active]
            )
        if vocab_size is not None and result.shape[1] > vocab_size:
            result = result[:, :vocab_size]
        return (result[0] if squeeze else result), active
