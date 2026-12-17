"""Learned gating between a base symbol model and a context-feature expert.

Instead of fixed post-hoc probability mixing, a small logistic gate is trained
self-supervised on next-token likelihood from generic meta-features
(context descriptor vector, entropies, top-1 agreement and margins).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, log

import numpy as np

from .context_features import ContextVectorConfig, ContextVectorizer
from .contextual_symbol import ContextualSymbolModel
from .symbol_world import _softmax


GATE_SCALAR_FEATURES = 7


@dataclass(frozen=True)
class ContextGateConfig:
    vector: ContextVectorConfig = field(default_factory=ContextVectorConfig)
    lr: float = 0.01
    weight_decay: float = 5e-3
    epochs: int = 3
    batch_size: int = 512
    seed: int = 0
    initial_weight: float = 0.3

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
        if (isinstance(self.initial_weight, bool)
                or not isinstance(self.initial_weight, (int, float))
                or not isfinite(self.initial_weight)
                or not 0.0 < self.initial_weight < 1.0):
            raise ValueError("initial_weight must be in (0, 1)")


def build_gate_features(
    base_probs, context_probs, context_vectors,
) -> np.ndarray:
    base = np.asarray(base_probs, dtype=np.float64)
    context = np.asarray(context_probs, dtype=np.float64)
    if base.ndim != 2 or context.ndim != 2:
        raise ValueError("probabilities must be 2D")
    if base.shape != context.shape:
        raise ValueError("base and context probability shapes differ")
    vectors = np.asarray(context_vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(base):
        raise ValueError("context_vectors must align with probabilities")
    vocab = base.shape[1]
    eps = 1e-12
    base_max = base.max(axis=1)
    context_max = context.max(axis=1)
    denom = max(float(np.log(vocab)), 1e-12)
    base_entropy = -np.sum(base * np.log(np.maximum(base, eps)), axis=1) / denom
    context_entropy = (
        -np.sum(context * np.log(np.maximum(context, eps)), axis=1) / denom
    )
    agreement = (base.argmax(axis=1) == context.argmax(axis=1)).astype(float)
    if vocab > 1:
        base_second = np.partition(base, -2, axis=1)[:, -2]
        context_second = np.partition(context, -2, axis=1)[:, -2]
    else:
        base_second = np.zeros(len(base))
        context_second = np.zeros(len(context))
    base_margin = base_max - base_second
    context_margin = context_max - context_second
    scalars = np.stack([
        base_max, context_max, base_entropy, context_entropy,
        agreement, base_margin, context_margin,
    ], axis=1)
    return np.concatenate(
        [vectors, scalars.astype(np.float32)], axis=1,
    ).astype(np.float32)


class ContextGateHead:
    """Logistic scalar gate for blending base and context distributions."""

    def __init__(self, feature_dim: int, config: ContextGateConfig | None = None):
        if type(feature_dim) is not int or feature_dim < 1:
            raise ValueError("feature_dim must be a positive integer")
        self.feature_dim = feature_dim
        self.config = config or ContextGateConfig()
        self.w = np.zeros(feature_dim, dtype=np.float64)
        self.b = float(log(
            self.config.initial_weight / (1.0 - self.config.initial_weight)
        ))
        self._mw = np.zeros_like(self.w)
        self._vw = np.zeros_like(self.w)
        self._mb = 0.0
        self._vb = 0.0
        self._step = 0
        self.last_loss = float("nan")

    def gate_values(self, features) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.feature_dim:
            raise ValueError("feature shape mismatch")
        z = x @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))

    def blend(self, base_probs, context_probs, features):
        base = np.asarray(base_probs, dtype=np.float64)
        context = np.asarray(context_probs, dtype=np.float64)
        squeeze = base.ndim == 1
        if squeeze:
            base = base.reshape(1, -1)
            context = context.reshape(1, -1)
            features = np.asarray(features, dtype=np.float64).reshape(1, -1)
        if base.shape != context.shape:
            raise ValueError("base and context probability shapes differ")
        gates = self.gate_values(features)
        if len(gates) != len(base):
            raise ValueError("gate length mismatch")
        result = (
            (1.0 - gates[:, None]) * base
            + gates[:, None] * context
        )
        return (result[0] if squeeze else result), gates

    def fit(self, features, base_true, context_true, targets):
        x_all = np.asarray(features, dtype=np.float64)
        base = np.asarray(base_true, dtype=np.float64).reshape(-1)
        context = np.asarray(context_true, dtype=np.float64).reshape(-1)
        target_array = np.asarray(targets).reshape(-1)
        if x_all.ndim != 2 or x_all.shape[1] != self.feature_dim:
            raise ValueError("feature shape mismatch")
        if not (len(x_all) == len(base) == len(context) == len(target_array)):
            raise ValueError("fit arrays must have the same length")
        indices = np.nonzero(target_array > 0)[0]
        if len(indices) == 0:
            return self
        rng = np.random.default_rng(self.config.seed)
        b1, b2, eps = 0.9, 0.999, 1e-8
        batch_size = self.config.batch_size
        for _ in range(self.config.epochs):
            order = rng.permutation(indices)
            losses = []
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                x = x_all[idx]
                z = x @ self.w + self.b
                g = 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
                mixed = (1.0 - g) * base[idx] + g * context[idx]
                mixed = np.maximum(mixed, 1e-12)
                losses.append(float(-np.mean(np.log(mixed))))
                grad_g = -(context[idx] - base[idx]) / mixed
                grad_z = np.clip(
                    grad_g * g * (1.0 - g), -10.0, 10.0,
                )
                gw = x.T @ grad_z / float(len(idx))
                gw += self.config.weight_decay * self.w
                gb = float(np.mean(grad_z))
                self._step += 1
                t = self._step
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                self._mw = b1 * self._mw + (1.0 - b1) * gw
                self._vw = b2 * self._vw + (1.0 - b2) * (gw * gw)
                self.w -= (
                    self.config.lr * (self._mw / bc1)
                    / (np.sqrt(self._vw / bc2) + eps)
                )
                self._mb = b1 * self._mb + (1.0 - b1) * gb
                self._vb = b2 * self._vb + (1.0 - b2) * (gb * gb)
                self.b -= (
                    self.config.lr * (self._mb / bc1)
                    / (np.sqrt(self._vb / bc2) + eps)
                )
            if losses:
                self.last_loss = float(np.mean(losses))
        return self


class ContextGateModel:
    """Contextual wrapper using a learned base/context mixture gate."""

    def __init__(
        self, wrapper: ContextualSymbolModel,
        config: ContextGateConfig | None = None,
    ):
        if not isinstance(wrapper, ContextualSymbolModel):
            raise TypeError("wrapper must be a ContextualSymbolModel")
        self.wrapper = wrapper
        self.model = wrapper.model
        self.vocab = list(wrapper.vocab)
        self.vocab_size = wrapper.vocab_size
        self.config = config or ContextGateConfig()
        self.vectorizer = ContextVectorizer(self.vocab, self.config.vector)
        self.gate = ContextGateHead(
            self.config.vector.dim + GATE_SCALAR_FEATURES, self.config,
        )

    def fit_stream(
        self, tokens, *, epochs: int = 1, stream_chunks: int = 32,
        window_steps: int = 128, log_every: int = 0,
        fit_context: bool = True, fit_gate: bool = True,
        gate_tokens=None, structural_weight: float | None = None,
    ):
        if fit_gate and gate_tokens is None:
            raise ValueError(
                "gate_tokens must be an independent calibration stream"
            )
        self.wrapper.fit_stream(
            tokens, epochs=epochs, stream_chunks=stream_chunks,
            window_steps=window_steps, log_every=log_every,
            fit_context=fit_context,
        )
        if fit_gate:
            self.fit_gate(gate_tokens, structural_weight=structural_weight)
        return self

    def fit_gate(self, tokens, *, structural_weight: float | None = None):
        arr = self.model.encoder.normalize_ids(tokens)
        logits, _ = self.wrapper.sequence_logits_hidden(arr)
        if len(logits) == 0:
            return self
        base_probs = _softmax(logits).astype(np.float32)
        context_probs = self.wrapper.context_features.probabilities(
            arr, structural_weight=structural_weight,
        )
        vectors = self.vectorizer.encode(arr)
        features = build_gate_features(base_probs, context_probs, vectors)
        targets = arr[1:1 + len(base_probs)]
        valid = targets > 0
        rows = np.nonzero(valid)[0]
        base_true = np.ones(len(targets), dtype=np.float64)
        context_true = np.ones(len(targets), dtype=np.float64)
        base_true[rows] = base_probs[rows, targets[rows]]
        context_true[rows] = context_probs[rows, targets[rows]]
        self.gate.fit(features, base_true, context_true, targets)
        return self

    def predict_stream(
        self, tokens, *, use_gate: bool = True, use_memory: bool = True,
        structural_weight: float | None = None,
    ):
        arr = self.model.encoder.normalize_ids(tokens)
        logits, hidden = self.wrapper.sequence_logits_hidden(arr)
        if len(logits) == 0:
            return np.zeros((0, self.vocab_size), dtype=np.float32)
        base_probs = _softmax(logits).astype(np.float32)
        if use_gate:
            context_probs = self.wrapper.context_features.probabilities(
                arr, structural_weight=structural_weight,
            )
            vectors = self.vectorizer.encode(arr)
            features = build_gate_features(
                base_probs, context_probs, vectors,
            )
            probs, _ = self.gate.blend(
                base_probs, context_probs, features,
            )
        else:
            probs = base_probs.astype(np.float64)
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
        self, tokens, *, use_gate: bool = True, use_memory: bool = True,
        structural_weight: float | None = None,
    ):
        arr = self.model.encoder.normalize_ids(tokens)
        probs = self.predict_stream(
            arr, use_gate=use_gate, use_memory=use_memory,
            structural_weight=structural_weight,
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
        use_gate: bool = True, use_memory: bool = True,
        structural_weight: float | None = None,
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
            base_probs = _softmax(logits[0]).astype(np.float64)
            if use_gate:
                context_probs = self.wrapper.context_features.distribution(
                    np.asarray(seq, dtype=np.int64), len(seq) - 1,
                    structural_weight=structural_weight,
                )
                vector = self.vectorizer.encode_position(
                    np.asarray(seq, dtype=np.int64), len(seq) - 1,
                )
                gate_features = build_gate_features(
                    base_probs[None, :], context_probs[None, :],
                    vector[None, :],
                )
                blended, _ = self.gate.blend(
                    base_probs, context_probs, gate_features[0],
                )
                probs = blended
            else:
                probs = base_probs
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
