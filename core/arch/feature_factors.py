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
    support_shrinkage: float = 0.0
    use_gpu: bool = False

    def __post_init__(self):
        if (isinstance(self.lr, bool) or not isinstance(self.lr, (int, float))
                or not isfinite(self.lr) or self.lr <= 0):
            raise ValueError("lr must be positive and finite")
        if (isinstance(self.weight_decay, bool)
                or not isinstance(self.weight_decay, (int, float))
                or not isfinite(self.weight_decay)
                or self.weight_decay < 0):
            raise ValueError("weight_decay must be nonnegative and finite")
        if (isinstance(self.support_shrinkage, bool)
                or not isinstance(self.support_shrinkage, (int, float))
                or not isfinite(self.support_shrinkage)
                or self.support_shrinkage < 0):
            raise ValueError("support_shrinkage must be nonnegative and finite")
        if type(self.use_gpu) is not bool:
            raise ValueError("use_gpu must be a bool")
        for name in ("epochs", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")


def _group_sum_rows(buckets_batch: np.ndarray, dlogits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized per-bucket row reduction (replaces slow scalar np.add.at)."""
    order = np.argsort(buckets_batch, kind="mergesort")
    sorted_b = buckets_batch[order]
    unique, start_idx = np.unique(sorted_b, return_index=True)
    grad_unique = np.add.reduceat(dlogits[order], start_idx, axis=0).astype(np.float32, copy=False)
    return unique, grad_unique


def _compute_base_probs(base_logits: np.ndarray, valid_indices: np.ndarray) -> np.ndarray:
    b_log = base_logits[valid_indices].astype(np.float32)
    sh = b_log - b_log.max(axis=1, keepdims=True)
    exp = np.exp(np.clip(sh, -30.0, 0.0))
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def _apply_cell_support_shrinkage(
    W: np.ndarray,
    base_logits: np.ndarray,
    buckets: np.ndarray,
    targets: np.ndarray,
    valid_indices: np.ndarray,
    tau: float,
    *,
    p_base_valid: np.ndarray | None = None,
) -> None:
    """Shrink low-evidence (bucket, target) residuals conservatively toward zero.

    Uses only training-set co-occurrence counts ``O[b, y]`` and base-model
    expected counts ``E[b, y]`` (exact Poisson empirical-Bayes precision):
      * Positive shifts ``W[b, y] > 0`` require observed co-occurrence ``O[b, y]``
        (unseen pairs with ``O[b, y] = 0`` are zeroed out).
      * Negative shifts ``W[b, y] < 0`` require base expected mass ``E[b, y]``
        so low-expectation unseen pairs are shrunk toward zero while
        well-supported negative calibrations are preserved.
    """
    if tau <= 0.0 or len(valid_indices) == 0:
        return
    bucket_count, vocab = W.shape
    b = buckets[valid_indices].astype(np.int64)
    y = targets[valid_indices].astype(np.int64)
    counts = np.bincount(
        b * vocab + y, minlength=bucket_count * vocab,
    ).reshape(bucket_count, vocab).astype(np.float64)
    p_base = _compute_base_probs(base_logits, valid_indices) if p_base_valid is None else p_base_valid
    order = np.argsort(b, kind="mergesort")
    sorted_b = b[order]
    unique_b, start_idx = np.unique(sorted_b, return_index=True)
    expected = np.zeros((bucket_count, vocab), dtype=np.float64)
    expected[unique_b] = np.add.reduceat(p_base[order], start_idx, axis=0)
    evidence = np.where(W >= 0.0, counts, expected)
    scale = (evidence / (evidence + float(tau))).astype(np.float32)
    W *= scale
    W[:, 0] = 0.0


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
        if self.config.use_gpu:
            from .feature_factors_gpu import get_feature_factor_gpu_trainer

            trainer = get_feature_factor_gpu_trainer()
            if trainer is not None:
                trainer.fit_factors_gpu(
                    base, [self], [index_all], target_array, valid_indices, self.config,
                )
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
                unique, grad_unique = _group_sum_rows(buckets_batch, dlogits)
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
        if self.config.support_shrinkage > 0.0:
            _apply_cell_support_shrinkage(
                self.W, base, index_all, target_array, valid_indices,
                self.config.support_shrinkage,
            )
        return self

    def add_to_residual(self, residual, buckets, *, scale: float = 1.0):
        residual = np.asarray(residual)
        if residual.ndim != 2 or residual.shape[1] != self.vocab_size:
            raise ValueError("residual shape mismatch")
        index = self._validate(buckets, len(residual))
        residual += (float(scale) * self.W[index]).astype(residual.dtype)
        return residual


def joint_fit_factors(
    base_logits,
    factors: list[SparseFeatureFactorHead],
    buckets_list: list[np.ndarray],
    targets,
    config: FeatureFactorConfig | None = None,
) -> list[SparseFeatureFactorHead]:
    """Jointly optimize multiple additive sparse factor heads from zero."""
    base = np.asarray(base_logits, dtype=np.float32)
    if len(factors) != len(buckets_list):
        raise ValueError("factors and buckets_list length mismatch")
    if not factors:
        return factors
    vocab_size = factors[0].vocab_size
    if base.ndim != 2 or base.shape[1] != vocab_size:
        raise ValueError("base_logits shape mismatch")
    target_array = np.asarray(targets, dtype=np.int64).reshape(-1)
    if len(target_array) != len(base):
        raise ValueError("target length mismatch")
    valid_indices = np.nonzero(
        (target_array > 0) & (target_array < vocab_size)
    )[0]
    if len(valid_indices) == 0:
        return factors
    validated_buckets = [
        factor._validate(buckets, len(base))
        for factor, buckets in zip(factors, buckets_list)
    ]
    cfg = config or factors[0].config
    for factor in factors:
        factor.W.fill(0.0)
        factor._mW.fill(0.0)
        factor._vW.fill(0.0)
        factor._step = 0
    ran_gpu = False
    if cfg.use_gpu:
        from .feature_factors_gpu import get_feature_factor_gpu_trainer

        trainer = get_feature_factor_gpu_trainer()
        if trainer is not None:
            trainer.fit_factors_gpu(
                base, factors, validated_buckets, target_array, valid_indices, cfg,
            )
            ran_gpu = True
    if not ran_gpu:
        rng = np.random.default_rng(cfg.seed)
        b1, b2, eps = 0.9, 0.999, 1e-8
        batch_size = cfg.batch_size
        for _ in range(cfg.epochs):
            order = rng.permutation(valid_indices)
            losses = []
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                logits = base[idx].copy()
                batch_buckets = []
                for factor, b_all in zip(factors, validated_buckets):
                    bb = b_all[idx]
                    batch_buckets.append(bb)
                    logits += factor.W[bb]
                shifted = logits - logits.max(axis=1, keepdims=True)
                exp = np.exp(np.clip(shifted, -30.0, 0.0))
                probs = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)
                rows = np.arange(len(idx))
                y = target_array[idx]
                losses.append(float(-np.mean(np.log(np.maximum(probs[rows, y], 1e-12)))))
                dlogits = probs
                dlogits[rows, y] -= 1.0
                dlogits /= float(len(idx))
                for factor, bb in zip(factors, batch_buckets):
                    unique, grad_unique = _group_sum_rows(bb, dlogits)
                    current_W = factor.W[unique]
                    grad_unique += cfg.weight_decay * current_W
                    factor._step += 1
                    t = factor._step
                    bc1 = 1.0 - b1 ** t
                    bc2 = 1.0 - b2 ** t
                    current_m = b1 * factor._mW[unique] + (1.0 - b1) * grad_unique
                    current_v = b2 * factor._vW[unique] + (1.0 - b2) * (grad_unique * grad_unique)
                    update = (
                        cfg.lr * (current_m / bc1) / (np.sqrt(current_v / bc2) + eps)
                    ).astype(np.float32)
                    factor.W[unique] = current_W - update
                    factor._mW[unique] = current_m
                    factor._vW[unique] = current_v
            if losses:
                mean_loss = float(np.mean(losses))
                for factor in factors:
                    factor.last_loss = mean_loss
    if not ran_gpu and cfg.support_shrinkage > 0.0:
        p_base_valid = _compute_base_probs(base, valid_indices)
        for factor, b_all in zip(factors, validated_buckets):
            _apply_cell_support_shrinkage(
                factor.W, base, b_all, target_array, valid_indices,
                cfg.support_shrinkage, p_base_valid=p_base_valid,
            )
    return factors


def apply_gated_factors(
    base_logits,
    factors: list[SparseFeatureFactorHead],
    buckets_list: list[np.ndarray],
    *,
    entropy_threshold: float = 0.0,
    entropy_scale: float = 0.0,
    residual_scale: float = 1.0,
) -> np.ndarray:
    """Apply additive sparse factor residuals with optional causal base-entropy gating.

    When ``entropy_scale > 0``:
        ``gate(t) = residual_scale * clip((H_base(t) - entropy_threshold) / entropy_scale, 0, 1)``
    so rules stay conservative when the neural backbone is already confident (low entropy)
    and fire at full strength when the backbone is uncertain or out-of-domain (high entropy).
    Default ``entropy_scale = 0.0, residual_scale = 1.0`` matches ungated additive application.
    """
    base = np.asarray(base_logits, dtype=np.float32)
    if not factors or residual_scale == 0.0:
        return base.copy()
    if len(factors) != len(buckets_list):
        raise ValueError("factors and buckets_list length mismatch")
    res = np.zeros_like(base, dtype=np.float32)
    for factor, buckets in zip(factors, buckets_list):
        idx = factor._validate(buckets, len(base))
        res += factor.W[idx]
    if entropy_scale > 0.0:
        sh = base - base.max(axis=1, keepdims=True)
        ex = np.exp(np.clip(sh, -30.0, 0.0))
        p = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        ent = -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1)
        gate = np.clip((ent - float(entropy_threshold)) / float(entropy_scale), 0.0, 1.0)
        gate = (gate * float(residual_scale)).astype(np.float32)
        return base + gate[:, None] * res
    if residual_scale != 1.0:
        return base + float(residual_scale) * res
    return base + res


def tune_entropy_gate(
    val_base_logits,
    val_targets,
    factors: list[SparseFeatureFactorHead],
    val_buckets_list: list[np.ndarray],
    *,
    thresholds: tuple[float, ...] = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0),
    scales: tuple[float, ...] = (0.0, 1.5, 2.5, 3.5),
    residual_scales: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[str, float]:
    """Tune conservative causal entropy gate ``(threshold, scale, residual_scale)`` on validation only."""
    base = np.asarray(val_base_logits, dtype=np.float32)
    tgts = np.asarray(val_targets, dtype=np.int64).reshape(-1)
    vocab = base.shape[1]
    valid = (tgts > 0) & (tgts < vocab)
    idx = np.nonzero(valid)[0]
    if len(idx) == 0 or not factors:
        return {"entropy_threshold": 0.0, "entropy_scale": 0.0, "residual_scale": 0.0, "val_nll": float("nan")}
    b_v = base[idx]
    y_v = tgts[idx]
    res_v = np.zeros_like(b_v, dtype=np.float32)
    for factor, buckets in zip(factors, val_buckets_list):
        bi = factor._validate(buckets, len(base))[idx]
        res_v += factor.W[bi]

    sh_b = b_v - b_v.max(axis=1, keepdims=True)
    ex_b = np.exp(np.clip(sh_b, -30.0, 0.0))
    p_b = ex_b / np.maximum(ex_b.sum(axis=1, keepdims=True), 1e-12)
    ent_v = -np.sum(p_b * np.log(np.maximum(p_b, 1e-12)), axis=1)
    rows = np.arange(len(idx))

    best = {
        "entropy_threshold": 0.0,
        "entropy_scale": 0.0,
        "residual_scale": 0.0,
        "val_nll": float(-np.mean(np.log(np.maximum(p_b[rows, y_v], 1e-12)))),
    }
    for rs in residual_scales:
        if rs == 0.0:
            continue
        for sc in scales:
            th_list = (0.0,) if sc == 0.0 else thresholds
            for th in th_list:
                if sc > 0.0:
                    g = (np.clip((ent_v - th) / sc, 0.0, 1.0) * rs).astype(np.float32)
                    lo = b_v + g[:, None] * res_v
                else:
                    lo = b_v + float(rs) * res_v
                sh = lo - lo.max(axis=1, keepdims=True)
                ex = np.exp(np.clip(sh, -30.0, 0.0))
                p = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
                nll = float(-np.mean(np.log(np.maximum(p[rows, y_v], 1e-12))))
                if nll < best["val_nll"] - 1e-6:
                    best = {
                        "entropy_threshold": float(th),
                        "entropy_scale": float(sc),
                        "residual_scale": float(rs),
                        "val_nll": nll,
                    }
    return best
