"""Sparse feature-factor logit residual for deep context features."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class FeatureFactorConfig:
    lr: float = 0.01
    weight_decay: float = 1e-4
    epochs: int = 3
    batch_size: int = 512
    seed: int = 0

    def __post_init__(self):
        if (isinstance(self.lr, bool) or not isinstance(self.lr, (int, float))
                or not isfinite(self.lr) or self.lr <= 0):
            raise ValueError("lr must be positive and finite")
        if (isinstance(self.weight_decay, bool)
                or not isinstance(self.weight_decay, (int, float))
                or not isfinite(self.weight_decay)
                or self.weight_decay < 0):
            raise ValueError("weight_decay must be nonnegative and finite")
        for name in ("epochs", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")


class SparseFeatureFactorHead:
    """One additive logit table keyed by a feature's categorical buckets.

    Prediction: ``logits = base_logits + W[buckets]``.  ``W`` starts at zero,
    so the factor starts equivalent to the base distribution.
    """

    def __init__(
        self, vocab_size: int, bucket_count: int,
        config: FeatureFactorConfig | None = None,
    ):
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        if type(bucket_count) is not int or bucket_count < 1:
            raise ValueError("bucket_count must be a positive integer")
        self.vocab_size = vocab_size
        self.bucket_count = bucket_count
        self.config = config or FeatureFactorConfig()
        self.W = np.zeros((bucket_count, vocab_size), dtype=np.float32)
        self._mW = np.zeros_like(self.W)
        self._vW = np.zeros_like(self.W)
        self._step = 0
        self.last_loss = float("nan")

    def _validate(self, buckets, length):
        index = np.asarray(buckets, dtype=np.int64).reshape(-1)
        if len(index) != length:
            raise ValueError("bucket length mismatch")
        if np.any((index < 0) | (index >= self.bucket_count)):
            raise ValueError("bucket id out of range")
        return index

    def residual(self, buckets) -> np.ndarray:
        index = self._validate(buckets, len(np.asarray(buckets).reshape(-1)))
        return self.W[index].astype(np.float32)

    def apply_logits(self, base_logits, buckets) -> np.ndarray:
        base = np.asarray(base_logits, dtype=np.float32)
        if base.ndim != 2 or base.shape[1] != self.vocab_size:
            raise ValueError("base_logits shape mismatch")
        index = self._validate(buckets, len(base))
        return base + self.W[index]

    def fit(self, base_logits, buckets, targets):
        base = np.asarray(base_logits, dtype=np.float32)
        index_all = self._validate(buckets, len(base))
        if base.ndim != 2 or base.shape[1] != self.vocab_size:
            raise ValueError("base_logits shape mismatch")
        target_array = np.asarray(targets, dtype=np.int64).reshape(-1)
        if len(target_array) != len(base):
            raise ValueError("target length mismatch")
        valid_indices = np.nonzero(
            (target_array > 0) & (target_array < self.vocab_size)
        )[0]
        if len(valid_indices) == 0:
            return self
        rng = np.random.default_rng(self.config.seed)
        b1, b2, eps = 0.9, 0.999, 1e-8
        batch_size = self.config.batch_size
        for _ in range(self.config.epochs):
            order = rng.permutation(valid_indices)
            losses = []
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                buckets_batch = index_all[idx]
                logits = base[idx] + self.W[buckets_batch]
                shifted = logits - logits.max(axis=1, keepdims=True)
                exp = np.exp(np.clip(shifted, -30.0, 0.0))
                probs = exp / np.maximum(
                    exp.sum(axis=1, keepdims=True), 1e-12,
                )
                rows = np.arange(len(idx))
                y = target_array[idx]
                losses.append(float(-np.mean(np.log(np.maximum(
                    probs[rows, y], 1e-12,
                )))))
                dlogits = probs
                dlogits[rows, y] -= 1.0
                dlogits /= float(len(idx))
                unique, inverse = np.unique(
                    buckets_batch, return_inverse=True,
                )
                grad_unique = np.zeros(
                    (len(unique), self.vocab_size), dtype=np.float32,
                )
                np.add.at(grad_unique, inverse, dlogits)
                current_W = self.W[unique]
                grad_unique += self.config.weight_decay * current_W
                self._step += 1
                t = self._step
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                current_m = (
                    b1 * self._mW[unique] + (1.0 - b1) * grad_unique
                )
                current_v = (
                    b2 * self._vW[unique]
                    + (1.0 - b2) * (grad_unique * grad_unique)
                )
                update = (
                    self.config.lr * (current_m / bc1)
                    / (np.sqrt(current_v / bc2) + eps)
                ).astype(np.float32)
                self.W[unique] = current_W - update
                self._mW[unique] = current_m
                self._vW[unique] = current_v
            if losses:
                self.last_loss = float(np.mean(losses))
        return self

    def add_to_residual(self, residual, buckets, *, scale: float = 1.0):
        residual = np.asarray(residual)
        if residual.ndim != 2 or residual.shape[1] != self.vocab_size:
            raise ValueError("residual shape mismatch")
        index = self._validate(buckets, len(residual))
        residual += (float(scale) * self.W[index]).astype(residual.dtype)
        return residual
