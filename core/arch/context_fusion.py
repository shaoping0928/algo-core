"""End-to-end context-feature fusion head for ``SymbolWorldModel``.

Unlike post-hoc probability mixing, this module trains a learned residual
output layer from generic context feature vectors jointly with next-token
cross-entropy on top of the frozen symbol model.  The residual starts at zero
so initial predictions equal the base model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .context_features import ContextVectorConfig, ContextVectorizer
from .contextual_symbol import ContextualSymbolConfig, ContextualSymbolModel
from .symbol_world import _softmax


@dataclass(frozen=True)
class ContextFusionConfig:
    vector: ContextVectorConfig = field(default_factory=ContextVectorConfig)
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


class ContextFusionHead:
    """Trainable residual logits from dense context feature vectors."""

    def __init__(
        self, vocab_size: int, feature_dim: int,
        config: ContextFusionConfig | None = None,
    ):
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        if type(feature_dim) is not int or feature_dim < 1:
            raise ValueError("feature_dim must be a positive integer")
        self.vocab_size = vocab_size
        self.feature_dim = feature_dim
        self.config = config or ContextFusionConfig()
        self.W = np.zeros((feature_dim, vocab_size), dtype=np.float32)
        self.b = np.zeros(vocab_size, dtype=np.float32)
        self._mW = np.zeros_like(self.W)
        self._vW = np.zeros_like(self.W)
        self._mb = np.zeros_like(self.b)
        self._vb = np.zeros_like(self.b)
        self._step = 0
        self.last_loss = float("nan")

    def fit(self, base_logits, context_vectors, targets):
        base = np.asarray(base_logits, dtype=np.float32)
        vectors = np.asarray(context_vectors, dtype=np.float32)
        target_array = np.asarray(targets, dtype=np.int64).reshape(-1)
        if base.ndim != 2 or vectors.ndim != 2:
            raise ValueError("base_logits and context_vectors must be 2D")
        if len(base) != len(vectors) or len(base) != len(target_array):
            raise ValueError("fit arrays must have the same length")
        if base.shape[1] != self.vocab_size:
            raise ValueError("vocab width mismatch")
        if vectors.shape[1] != self.feature_dim:
            raise ValueError("feature width mismatch")
        indices_all = np.nonzero(
            (target_array > 0) & (target_array < self.vocab_size)
        )[0]
        if len(indices_all) == 0:
            return self
        rng = np.random.default_rng(self.config.seed)
        b1, b2, eps = 0.9, 0.999, 1e-8
        batch_size = self.config.batch_size
        for _ in range(self.config.epochs):
            order = rng.permutation(indices_all)
            losses = []
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                batch_vectors = vectors[idx]
                batch_targets = target_array[idx]
                logits = base[idx] + batch_vectors @ self.W + self.b
                shifted = logits - logits.max(axis=1, keepdims=True)
                exp = np.exp(np.clip(shifted, -30.0, 0.0))
                probs = exp / np.maximum(
                    exp.sum(axis=1, keepdims=True), 1e-12,
                )
                rows = np.arange(len(idx))
                losses.append(float(
                    -np.mean(np.log(np.maximum(
                        probs[rows, batch_targets], 1e-12,
                    )))
                ))
                dlogits = probs
                dlogits[rows, batch_targets] -= 1.0
                dlogits /= float(len(idx))
                gW = batch_vectors.T @ dlogits + (
                    self.config.weight_decay * self.W
                )
                gb = dlogits.sum(axis=0)
                self._step += 1
                t = self._step
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                self._mW = b1 * self._mW + (1.0 - b1) * gW
                self._vW = b2 * self._vW + (1.0 - b2) * (gW * gW)
                self.W -= (
                    self.config.lr * (self._mW / bc1)
                    / (np.sqrt(self._vW / bc2) + eps)
                ).astype(np.float32)
                self._mb = b1 * self._mb + (1.0 - b1) * gb
                self._vb = b2 * self._vb + (1.0 - b2) * (gb * gb)
                self.b -= (
                    self.config.lr * (self._mb / bc1)
                    / (np.sqrt(self._vb / bc2) + eps)
                ).astype(np.float32)
            if losses:
                self.last_loss = float(np.mean(losses))
        return self

    def residual_logits(self, context_vectors) -> np.ndarray:
        vectors = np.asarray(context_vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[1] != self.feature_dim:
            raise ValueError("context_vectors shape mismatch")
        return (vectors @ self.W + self.b).astype(np.float32)

    def apply_logits(self, base_logits, context_vectors) -> np.ndarray:
        base = np.asarray(base_logits, dtype=np.float32)
        if base.ndim == 1:
            base = base.reshape(1, -1)
        return base + self.residual_logits(context_vectors)

    def predict_probs(self, base_logits, context_vectors) -> np.ndarray:
        logits = self.apply_logits(base_logits, context_vectors)
        return _softmax(logits).astype(np.float32)


class ContextFusionModel:
    """Contextual symbol wrapper using a trained context-residual head."""

    def __init__(
        self, wrapper: ContextualSymbolModel,
        config: ContextFusionConfig | None = None,
    ):
        if not isinstance(wrapper, ContextualSymbolModel):
            raise TypeError("wrapper must be a ContextualSymbolModel")
        self.wrapper = wrapper
        self.model = wrapper.model
        self.vocab = list(wrapper.vocab)
        self.vocab_size = wrapper.vocab_size
        self.config = config or ContextFusionConfig()
        self.vectorizer = ContextVectorizer(self.vocab, self.config.vector)
        self.head = ContextFusionHead(
            self.vocab_size, self.config.vector.dim, self.config,
        )

    def fit_stream(
        self, tokens, *, epochs: int = 1, stream_chunks: int = 32,
        window_steps: int = 128, log_every: int = 0,
        fit_context: bool = True, fit_fusion: bool = True,
    ):
        self.wrapper.fit_stream(
            tokens, epochs=epochs, stream_chunks=stream_chunks,
            window_steps=window_steps, log_every=log_every,
            fit_context=fit_context,
        )
        if fit_fusion:
            arr = self.model.encoder.normalize_ids(tokens)
            logits, _ = self.wrapper.sequence_logits_hidden(arr)
            vectors = self.vectorizer.encode(arr)
            targets = arr[1:1 + len(logits)]
            self.head.fit(logits, vectors, targets)
        return self

    def predict_stream(
        self, tokens, *, use_fusion: bool = True, use_memory: bool = True,
    ):
        arr = self.model.encoder.normalize_ids(tokens)
        logits, hidden = self.wrapper.sequence_logits_hidden(arr)
        if len(logits) == 0:
            return np.zeros((0, self.vocab_size), dtype=np.float32)
        if use_fusion:
            vectors = self.vectorizer.encode(arr)
            logits = self.head.apply_logits(logits, vectors)
        probs = _softmax(logits).astype(np.float64)
        if use_memory and self.wrapper.memory.size > 0:
            memory_probs, similarity, _, confidence = (
                self.wrapper.memory.retrieve(hidden)
            )
            active = self.wrapper.memory.active_mask(similarity, confidence)
            if np.any(active):
                weight = self.wrapper.memory.config.weight
                probs[active] = (
                    (1.0 - weight) * probs[active]
                    + weight * memory_probs[active].astype(np.float64)
                )
        return probs.astype(np.float32)

    def evaluate_stream(
        self, tokens, *, use_fusion: bool = True, use_memory: bool = True,
    ):
        arr = self.model.encoder.normalize_ids(tokens)
        probs = self.predict_stream(
            arr, use_fusion=use_fusion, use_memory=use_memory,
        )
        targets = arr[1:1 + len(probs)]
        valid = targets > 0
        if not np.any(valid):
            return {
                "tokens": 0, "nll": float("nan"),
                "ppl": float("nan"), "top1": 0.0, "top5": 0.0,
            }
        p = probs[valid].astype(np.float64)
        t = targets[valid]
        rows = np.arange(len(t))
        nll = float(-np.mean(np.log(np.maximum(p[rows, t], 1e-12))))
        top1 = float(np.mean(p.argmax(axis=1) == t))
        k5 = min(5, p.shape[1])
        top5_idx = np.argpartition(-p, k5 - 1, axis=1)[:, :k5]
        top5 = float(np.mean(np.any(top5_idx == t[:, None], axis=1)))
        return {
            "tokens": int(len(t)), "nll": nll, "ppl": float(np.exp(nll)),
            "top1": top1, "top5": top5,
        }

    def generate(
        self, prompt_tokens, *, length: int = 80,
        temperature: float = 0.7, top_k: int = 16,
        rep_penalty: float = 1.25, seed: int = 0,
        use_fusion: bool = True, use_memory: bool = True,
    ):
        rng = np.random.default_rng(seed)
        seq = [self.model.encoder.symbol_id(token) for token in prompt_tokens]
        if not seq:
            raise ValueError("prompt_tokens must be nonempty")
        snapshot = None
        for token in seq:
            snapshot = self.model._step_snapshot(token, snapshot)
        out = []
        for _ in range(int(length)):
            feature = self.model._model_snapshot(snapshot)[None]
            logits, hidden = self.model._batch_logits(
                feature, return_hidden=True,
            )
            base_logits = logits[0].astype(np.float32)
            if use_fusion:
                vector = self.vectorizer.encode_position(
                    np.asarray(seq, dtype=np.int64), len(seq) - 1,
                )
                residual = self.head.residual_logits(vector)[0]
                probs = _softmax(base_logits + residual).astype(np.float64)
            else:
                probs = _softmax(base_logits).astype(np.float64)
            if use_memory and self.wrapper.memory.size > 0:
                memory_probs, similarity, _, confidence = (
                    self.wrapper.memory.retrieve(hidden[0])
                )
                if self.wrapper.memory.active_mask(similarity, confidence)[0]:
                    weight = self.wrapper.memory.config.weight
                    probs = (
                        (1.0 - weight) * probs
                        + weight * memory_probs[0].astype(np.float64)
                    )
            if len(probs) > 1:
                probs[0] = 0.0
                total = float(probs.sum())
                if total > 0.0:
                    probs /= total
            kk = min(max(int(top_k), 1), len(probs))
            top_idx = np.argpartition(-probs, kk - 1)[:kk]
            top_idx = top_idx[np.argsort(-probs[top_idx])]
            recent12 = set(seq[-12:])
            recent_bg = {
                (seq[index], seq[index + 1])
                for index in range(max(0, len(seq) - 36), len(seq) - 1)
            }
            last = seq[-1]
            adjusted = []
            for token in top_idx:
                token = int(token)
                value = float(probs[token])
                if (last, token) in recent_bg:
                    value /= max(rep_penalty, 1e-6) ** 2
                elif token in recent12:
                    value /= max(rep_penalty, 1e-6)
                adjusted.append(max(value, 1e-12))
            adjusted = np.asarray(adjusted, dtype=np.float64)
            weights = np.power(
                adjusted, 1.0 / max(float(temperature), 1e-3),
            )
            weights /= max(float(weights.sum()), 1e-12)
            next_token = int(rng.choice(top_idx, p=weights))
            out.append(next_token)
            seq.append(next_token)
            snapshot = self.model._step_snapshot(next_token, snapshot)
        return out
