"""Contextual wrapper for ``SymbolWorldModel``.

This is an opt-in companion that keeps the base symbol model unchanged while
adding two generic enhancements:

* ``ContextFeatureModel``: multi-order suffix + structural context features;
* ``VerifiedLongRangeMemory``: hidden-state kNN memory with verification
  statistics and confidence gating.

It supports teacher-forced stream evaluation and open-loop generation with
the same sampling controls as ``SymbolWorldModel.generate``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from typing import Optional

import numpy as np

from .context_copy import ContextCopyHead
from .context_features import ContextFeatureConfig, ContextFeatureModel
from .memory_tree_qkv import MemoryTreeQKV
from .symbol_world import SymbolWorldModel, _softmax
from .verified_memory import VerifiedLongRangeMemory, VerifiedMemoryConfig


@dataclass(frozen=True)
class ContextualSymbolConfig:
    context: ContextFeatureConfig = field(default_factory=ContextFeatureConfig)
    memory: VerifiedMemoryConfig = field(default_factory=VerifiedMemoryConfig)
    context_weight: float = 0.3
    context_entropy_scale: float = 0.0  # >0 gates context_weight by base entropy H / scale in [0, 1]

    def __post_init__(self):
        if not isinstance(self.context, ContextFeatureConfig):
            raise TypeError("context must be a ContextFeatureConfig")
        if not isinstance(self.memory, VerifiedMemoryConfig):
            raise TypeError("memory must be a VerifiedMemoryConfig")
        if (isinstance(self.context_weight, bool)
                or not isinstance(self.context_weight, (int, float))
                or not isfinite(self.context_weight)
                or not 0.0 <= self.context_weight <= 1.0):
            raise ValueError("context_weight must be in [0, 1]")
        if (isinstance(self.context_entropy_scale, bool)
                or not isinstance(self.context_entropy_scale, (int, float))
                or not isfinite(self.context_entropy_scale)
                or self.context_entropy_scale < 0.0):
            raise ValueError("context_entropy_scale must be >= 0")


class ContextualSymbolModel:
    def __init__(
        self, model: SymbolWorldModel,
        config: ContextualSymbolConfig | None = None,
        *,
        memory_tree: Optional[MemoryTreeQKV] = None,
        copy_head: Optional[ContextCopyHead] = None,
    ):
        if not isinstance(model, SymbolWorldModel):
            raise TypeError("model must be a SymbolWorldModel")
        self.model = model
        self.config = config or ContextualSymbolConfig()
        self.vocab = list(model.encoder.itos)
        self.vocab_size = len(self.vocab)
        self.context_features = ContextFeatureModel(
            self.vocab, self.config.context,
        )
        self.memory = VerifiedLongRangeMemory(self.config.memory)
        self.memory_tree: Optional[MemoryTreeQKV] = memory_tree
        self.copy_head: Optional[ContextCopyHead] = copy_head

    def reconfigure(self, config: ContextualSymbolConfig):
        if not isinstance(config, ContextualSymbolConfig):
            raise TypeError("config must be ContextualSymbolConfig")
        # Existing counts remain valid for shared orders. Newly requested
        # orders back off until the next context fit.
        for order in config.context.orders:
            self.context_features.suffix.tables.setdefault(order, {})
        if any(getattr(config.context, k) != getattr(self.config.context, k)
               for k in ("max_line_scan", "line_bucket", "run_limit", "boundary_ids")):
            self.context_features.structural.counts.clear()
        self.config = config
        self.context_features.config = config.context
        self.context_features.suffix.config = config.context
        self.context_features.structural.config = config.context
        self.memory.config = config.memory
        return self

    def sequence_hidden(self, tokens, chunk: int = 512):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("chunk must be a positive integer")
        arr = self.model.encoder.normalize_ids(tokens)
        if len(arr) < 2:
            return np.zeros((0, self.model.hidden_dim), dtype=np.float32)
        state = None
        hidden_parts = []
        for start in range(0, len(arr) - 1, chunk):
            stop = min(start + chunk, len(arr) - 1)
            x, state = self.model._rollout_circuit_window_cpu(
                arr[None, start:stop], state,
            )
            _, hidden = self.model._batch_logits(x[0], return_hidden=True)
            hidden_parts.append(hidden.astype(np.float32))
        return np.concatenate(hidden_parts, axis=0)

    def sequence_logits_hidden(self, tokens, chunk: int = 512):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("chunk must be a positive integer")
        arr = self.model.encoder.normalize_ids(tokens)
        if len(arr) < 2:
            return (
                np.zeros((0, self.vocab_size), dtype=np.float32),
                np.zeros((0, self.model.hidden_dim), dtype=np.float32),
            )
        state = None
        logits_parts = []
        hidden_parts = []
        for start in range(0, len(arr) - 1, chunk):
            stop = min(start + chunk, len(arr) - 1)
            x, state = self.model._rollout_circuit_window_cpu(
                arr[None, start:stop], state,
            )
            logits, hidden = self.model._batch_logits(
                x[0], return_hidden=True,
            )
            logits_parts.append(logits.astype(np.float32))
            hidden_parts.append(hidden.astype(np.float32))
        return (
            np.concatenate(logits_parts, axis=0),
            np.concatenate(hidden_parts, axis=0),
        )

    def _sequence_probs_hidden(self, tokens, chunk: int = 512):
        logits, hidden = self.sequence_logits_hidden(tokens, chunk=chunk)
        if len(logits) == 0:
            return (
                np.zeros((0, self.vocab_size), dtype=np.float32),
                hidden,
            )
        probs = _softmax(logits).astype(np.float32)
        return probs, hidden

    def fit_stream(
        self, tokens, *, epochs: int = 1, stream_chunks: int = 32,
        window_steps: int = 128, log_every: int = 0,
        fit_context: bool = True,
    ):
        self.model.fit_stream(
            tokens, epochs=epochs, stream_chunks=stream_chunks,
            window_steps=window_steps, log_every=log_every,
        )
        if fit_context:
            self.fit_context(tokens)
        return self

    def fit_context(self, tokens, *, stride: int | None = None):
        arr = self.model.encoder.normalize_ids(tokens)
        self.context_features.fit(arr)
        hidden = self.sequence_hidden(arr)
        targets = arr[1:1 + len(hidden)]
        self.memory.build(
            hidden, targets,
            stride=self.config.memory.stride if stride is None else stride,
            vocab_size=self.vocab_size,
        )
        return self

    def baseline_probabilities(self, tokens) -> np.ndarray:
        probs, _ = self._sequence_probs_hidden(tokens)
        return probs

    def components(self, tokens) -> dict:
        arr = self.model.encoder.normalize_ids(tokens)
        base, hidden = self._sequence_probs_hidden(arr)
        suffix, structural = self.context_features.separate_probabilities(
            arr,
        )
        result = {
            "base": base,
            "hidden": hidden,
            "suffix": suffix,
            "structural": structural,
            "memory": None,
            "similarity": None,
            "score_gap": None,
            "confidence": None,
        }
        if self.memory.size > 0 and len(hidden) > 0:
            memory, similarity, gap, confidence = self.memory.retrieve(
                hidden,
            )
            result.update(
                memory=memory, similarity=similarity,
                score_gap=gap, confidence=confidence,
            )
        return result

    def predict_stream(
        self, tokens, *, use_context: bool = True,
        use_memory: bool = True,
        use_memory_tree: bool = True,
        use_copy_head: bool = True,
    ) -> np.ndarray:
        arr = self.model.encoder.normalize_ids(tokens)
        base_logits, hidden = self.sequence_logits_hidden(arr)
        if len(base_logits) == 0:
            return np.zeros((0, self.vocab_size), dtype=np.float32)
        probs = _softmax(base_logits).astype(np.float64)
        if use_memory_tree and self.memory_tree is not None:
            tree_probs, q_pos = self.memory_tree.predict_document_probs(
                arr, base_logits=base_logits,
            )
            if len(q_pos) > 0:
                probs[q_pos] = tree_probs.astype(np.float64)
        if use_context and self.config.context_weight > 0.0:
            context_probs = self.context_features.probabilities(arr).astype(np.float64)
            scale = float(getattr(self.config, "context_entropy_scale", 0.0))
            if scale > 0.0:
                ent = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=-1, keepdims=True)
                w = self.config.context_weight * np.clip(ent / scale, 0.0, 1.0)
            else:
                w = self.config.context_weight
            probs = (1.0 - w) * probs + w * context_probs
        if use_memory and self.memory.size > 0:
            memory_probs, similarity, _, confidence = self.memory.retrieve(
                hidden,
            )
            active = self.memory.active_mask(similarity, confidence)
            if np.any(active):
                weight = self.memory.config.weight
                probs[active] = (
                    (1.0 - weight) * probs[active]
                    + weight * memory_probs[active].astype(np.float64)
                )
        if use_copy_head and self.copy_head is not None and self.copy_head.active_rules:
            probs = self.copy_head.apply_stream_probs(arr, probs).astype(np.float64)
        return probs.astype(np.float32)

    def evaluate_stream(
        self, tokens, *, use_context: bool = True,
        use_memory: bool = True,
        use_memory_tree: bool = True,
        use_copy_head: bool = True,
    ) -> dict:
        arr = self.model.encoder.normalize_ids(tokens)
        probs = self.predict_stream(
            arr, use_context=use_context, use_memory=use_memory,
            use_memory_tree=use_memory_tree, use_copy_head=use_copy_head,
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
            "tokens": int(len(t)),
            "nll": nll,
            "ppl": float(np.exp(nll)),
            "top1": top1,
            "top5": top5,
        }

    def generate(
        self, prompt_tokens, *, length: int = 80,
        temperature: float = 0.7, top_k: int = 16,
        rep_penalty: float = 1.25, seed: int = 0,
        use_context: bool = True, use_memory: bool = True,
        use_memory_tree: bool = True, use_copy_head: bool = True,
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
            if use_memory_tree and self.memory_tree is not None:
                probs = self.memory_tree.predict_next_probs(
                    seq, base_logits=logits[0],
                )
            else:
                probs = _softmax(logits[0]).astype(np.float64)
            if use_context and seq and self.config.context_weight > 0.0:
                context_probs = self.context_features.distribution(
                    np.asarray(seq, dtype=np.int64), len(seq) - 1,
                )
                scale = float(getattr(self.config, "context_entropy_scale", 0.0))
                if scale > 0.0:
                    ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
                    weight = self.config.context_weight * min(max(ent / scale, 0.0), 1.0)
                else:
                    weight = self.config.context_weight
                probs = (1.0 - weight) * probs + weight * context_probs
            if use_memory and seq and self.memory.size > 0:
                memory_probs, similarity, _, confidence = (
                    self.memory.retrieve(hidden[0])
                )
                if self.memory.active_mask(similarity, confidence)[0]:
                    weight = self.memory.config.weight
                    probs = (
                        (1.0 - weight) * probs
                        + weight * memory_probs[0].astype(np.float64)
                    )
            if use_copy_head and self.copy_head is not None and self.copy_head.active_rules:
                probs = self.copy_head.apply_step_probs(seq, probs)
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
            last = seq[-1] if seq else 0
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
                np.clip(adjusted, 1e-12, None),
                1.0 / max(float(temperature), 1e-3),
            )
            weights /= max(float(weights.sum()), 1e-12)
            next_token = int(rng.choice(top_idx, p=weights))
            out.append(next_token)
            seq.append(next_token)
            snapshot = self.model._step_snapshot(next_token, snapshot)
        return out
