"""Content-agnostic pointer-generator context copy and suffix-match heads.

Unlike lookup-table factor heads (``W[bucket, vocab]``) whose parameter count
scales with ``B * V`` and cannot predict entities unseen during training,
each ``PointerCopyRule`` learns only ``C`` scalar copy probabilities
``lambda[ctx] in [0, 1)`` via exact 1D-concave EM with Bayesian prior shrinkage:

    P_out(y | t) = (1 - lambda[ctx(t)]) * P_base(y | t) + lambda[ctx(t)] * 1[y == ptr(t)]

Because copy mass is mixed directly in probability space, a rule learned on
training entities generalizes zero-shot to brand-new entities whose base
probability is near zero.

Two universal, strictly causal, task-agnostic pointer generators are included:
  * ``suffix_match``  : most recent earlier match of the current k-gram suffix
                        within a bounded window, copying its immediate follower;
  * ``anchor_pointer``: strictly causal relative slot around a self-discovered
                        structural anchor token, gated by a compact trigger
                        feature (unsupervised symbol class or anchor distance).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Sequence

import numpy as np

from .context_feature_library import (
    ContextFeatureLibrary,
    ContextFeatureNode,
    FeatureProfiler,
    discover_anchor_tokens,
    discover_symbol_classes,
)


_DEFAULT_DIST_BUCKETS = (8, 24, 64, 256)


def _logits_to_probs(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    shifted = arr - arr.max(axis=-1, keepdims=True)
    exp = np.exp(np.clip(shifted, -30.0, 0.0))
    return (exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def _nll_with_copy(
    base_probs: np.ndarray,
    ptrs: np.ndarray,
    ctxs: np.ndarray,
    lambdas: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray | None = None,
) -> float:
    """Exact NLL on valid non-UNK targets under pointer-generator mixture."""
    vocab = base_probs.shape[1]
    if indices is None:
        idx = np.nonzero((targets > 0) & (targets < vocab))[0]
    else:
        idx = indices[(targets[indices] > 0) & (targets[indices] < vocab)]
    if len(idx) == 0:
        return 0.0
    sub_t = targets[idx]
    p_true = base_probs[idx, sub_t].astype(np.float64)
    sub_ptrs = ptrs[idx]
    active = (sub_ptrs > 0) & (sub_ptrs < vocab)
    if np.any(active):
        lam = lambdas[ctxs[idx[active]]].astype(np.float64)
        hit = (sub_ptrs[active] == sub_t[active]).astype(np.float64)
        p_true[active] = (1.0 - lam) * p_true[active] + lam * hit
    return float(-np.mean(np.log(np.maximum(p_true, 1e-12))))


def suffix_match_pointers(
    stream: Sequence[int],
    *,
    order: int = 2,
    max_window: int = 256,
    dist_buckets: tuple[int, ...] = _DEFAULT_DIST_BUCKETS,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal suffix-match copy pointers and distance context buckets."""
    if type(order) is not int or order < 1:
        raise ValueError("order must be a positive integer")
    if type(max_window) is not int or max_window < 1:
        raise ValueError("max_window must be a positive integer")
    tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
    n = max(len(tokens) - 1, 0)
    ptrs = np.zeros(n, dtype=np.int64)
    ctxs = np.zeros(n, dtype=np.int64)
    if n < order + 1:
        return ptrs, ctxs
    buckets = tuple(int(b) for b in dist_buckets)
    last_pos: dict[tuple[int, ...], int] = {}
    tok_list = tokens.tolist()
    for t in range(order - 1, n):
        # Strictly causal: insert key ending at (t - 1) whose follower is tok_list[t].
        if t >= order:
            prev_end = t - 1
            prev_key = tuple(tok_list[prev_end - order + 1:prev_end + 1])
            if 0 not in prev_key and tok_list[t] > 0:
                last_pos[prev_key] = prev_end
        key = tuple(tok_list[t - order + 1:t + 1])
        if 0 in key:
            continue
        prev = last_pos.get(key)
        if prev is not None:
            dist = t - prev
            if 1 <= dist <= max_window:
                cand = tok_list[prev + 1]
                if cand > 0:
                    ptrs[t] = cand
                    b_idx = len(buckets) - 1
                    for bi, lim in enumerate(buckets):
                        if dist <= lim:
                            b_idx = bi
                            break
                    ctxs[t] = b_idx
    return ptrs, ctxs


def suffix_match_step(
    seq: Sequence[int],
    *,
    order: int = 2,
    max_window: int = 256,
    dist_buckets: tuple[int, ...] = _DEFAULT_DIST_BUCKETS,
) -> tuple[int, int]:
    """Single-step strictly causal suffix-match lookup at the end of ``seq``."""
    n = len(seq)
    if n < order + 1:
        return 0, 0
    key = tuple(int(seq[i]) for i in range(n - order, n))
    if 0 in key:
        return 0, 0
    start = max(order - 1, n - 1 - max_window)
    for j in range(n - 2, start - 1, -1):
        match = True
        for k in range(order):
            if int(seq[j - order + 1 + k]) != key[k]:
                match = False
                break
        if match:
            cand = int(seq[j + 1])
            if cand > 0:
                dist = (n - 1) - j
                b_idx = len(dist_buckets) - 1
                for bi, lim in enumerate(dist_buckets):
                    if dist <= lim:
                        b_idx = bi
                        break
                return cand, b_idx
    return 0, 0


def anchor_slot_pointers(
    stream: Sequence[int],
    *,
    anchor: int,
    occurrence: int = 1,
    slot_offset: int = -1,
) -> np.ndarray:
    """Strictly causal token pointers relative to a discovered structural anchor."""
    tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
    n = max(len(tokens) - 1, 0)
    out = np.zeros(n, dtype=np.int64)
    if n == 0:
        return out
    positions: list[int] = []
    tok_list = tokens.tolist()
    for t in range(n):
        if tok_list[t] == anchor:
            positions.append(t)
        if len(positions) >= occurrence:
            idx = positions[-occurrence] + slot_offset
            if 0 <= idx <= t:
                tok = tok_list[idx]
                if tok > 0:
                    out[t] = tok
    return out


def anchor_slot_step(
    seq: Sequence[int],
    *,
    anchor: int,
    occurrence: int = 1,
    slot_offset: int = -1,
) -> int:
    """Single-step strictly causal anchor-slot pointer at the end of ``seq``."""
    n = len(seq)
    if n == 0:
        return 0
    found = 0
    for pos in range(n - 1, -1, -1):
        if int(seq[pos]) == anchor:
            found += 1
            if found == occurrence:
                idx = pos + slot_offset
                if 0 <= idx <= n - 1:
                    tok = int(seq[idx])
                    return tok if tok > 0 else 0
                return 0
    return 0


@dataclass(frozen=True)
class ContextCopyConfig:
    suffix_orders: tuple[int, ...] = (1, 2, 3, 4)
    max_window: int = 256
    dist_buckets: tuple[int, ...] = _DEFAULT_DIST_BUCKETS
    include_anchor_copy: bool = True
    max_anchors: int = 4
    anchor_occurrences: tuple[int, ...] = (1, 2)
    anchor_slot_offsets: tuple[int, ...] = (-1, 1)
    class_min_similarity: float = 0.80
    prior_strength: float = 2.0
    em_iters: int = 20
    max_lambda: float = 0.995
    promotion_gain: float = 1e-4

    def __post_init__(self):
        orders = tuple(self.suffix_orders)
        if any(type(o) is not int or o < 1 for o in orders):
            raise ValueError("suffix_orders must be positive integers")
        object.__setattr__(self, "suffix_orders", orders)
        if type(self.max_window) is not int or self.max_window < 1:
            raise ValueError("max_window must be a positive integer")
        if (isinstance(self.prior_strength, bool)
                or not isinstance(self.prior_strength, (int, float))
                or not isfinite(self.prior_strength)
                or self.prior_strength < 0.0):
            raise ValueError("prior_strength must be nonnegative and finite")
        if type(self.em_iters) is not int or self.em_iters < 1:
            raise ValueError("em_iters must be a positive integer")


@dataclass
class PointerCopyRule:
    rule_id: str
    kind: str  # "suffix_match" or "anchor_pointer"
    params: dict
    num_contexts: int
    trigger_node: ContextFeatureNode | None = None
    gates: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))
    status: str = "candidate"
    val_gains: list[float] = field(default_factory=list)
    active_hits: int = 0
    active_total: int = 0

    def __post_init__(self):
        if len(self.gates) != self.num_contexts:
            self.gates = np.zeros(self.num_contexts, dtype=np.float32)

    def pointers_and_contexts(
        self, stream: Sequence[int], profiler: FeatureProfiler | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "suffix_match":
            return suffix_match_pointers(
                stream,
                order=int(self.params["order"]),
                max_window=int(self.params["max_window"]),
                dist_buckets=tuple(self.params["dist_buckets"]),
            )
        if self.kind == "anchor_pointer":
            ptrs = anchor_slot_pointers(
                stream,
                anchor=int(self.params["anchor"]),
                occurrence=int(self.params["occurrence"]),
                slot_offset=int(self.params["slot_offset"]),
            )
            if self.trigger_node is not None and profiler is not None:
                ctxs = np.clip(
                    profiler.buckets(stream, self.trigger_node),
                    0, self.num_contexts - 1,
                )
            else:
                ctxs = np.zeros(len(ptrs), dtype=np.int64)
            return ptrs, ctxs
        raise ValueError(f"unknown pointer rule kind: {self.kind!r}")

    def step_pointer_and_context(
        self, seq: Sequence[int], profiler: FeatureProfiler | None = None,
    ) -> tuple[int, int]:
        if self.kind == "suffix_match":
            return suffix_match_step(
                seq,
                order=int(self.params["order"]),
                max_window=int(self.params["max_window"]),
                dist_buckets=tuple(self.params["dist_buckets"]),
            )
        if self.kind == "anchor_pointer":
            ptr = anchor_slot_step(
                seq,
                anchor=int(self.params["anchor"]),
                occurrence=int(self.params["occurrence"]),
                slot_offset=int(self.params["slot_offset"]),
            )
            if ptr == 0:
                return 0, 0
            if self.trigger_node is not None and profiler is not None:
                arr = np.asarray(list(seq) + [0], dtype=np.int64)
                ctx = int(np.clip(profiler.buckets(arr, self.trigger_node)[-1], 0, self.num_contexts - 1))
            else:
                ctx = 0
            return ptr, ctx
        raise ValueError(f"unknown pointer rule kind: {self.kind!r}")

    def fit_gates(
        self,
        base_probs: np.ndarray,
        ptrs: np.ndarray,
        ctxs: np.ndarray,
        targets: np.ndarray,
        config: ContextCopyConfig,
    ) -> None:
        """Fit exact 1D-concave copy probabilities ``lambda[ctx] in [0, 1)`` via EM."""
        probs = np.asarray(base_probs, dtype=np.float32)
        t_arr = np.asarray(targets, dtype=np.int64).reshape(-1)
        vocab = probs.shape[1]
        valid = np.nonzero((t_arr > 0) & (t_arr < vocab) & (ptrs > 0) & (ptrs < vocab))[0]
        self.active_total = int(len(valid))
        self.active_hits = int(np.count_nonzero(ptrs[valid] == t_arr[valid])) if len(valid) else 0
        self.gates = np.zeros(self.num_contexts, dtype=np.float32)
        if len(valid) == 0:
            return
        p_true = np.maximum(probs[valid, t_arr[valid]].astype(np.float64), 1e-12)
        c_act = ctxs[valid]
        hits = (ptrs[valid] == t_arr[valid]).astype(np.float64)
        counts = np.bincount(c_act, minlength=self.num_contexts).astype(np.float64)
        hit_counts = np.bincount(c_act, weights=hits, minlength=self.num_contexts)
        # Initialize at smoothed empirical hit rate per bucket.
        lam = np.where(
            hit_counts > 0.0,
            np.clip(hit_counts / np.maximum(counts + config.prior_strength, 1.0), 1e-4, config.max_lambda),
            0.0,
        )
        # Exact EM iterations for 1D concave mixture log((1-lam)*p + lam*h) with Beta(1, 1+prior) shrinkage.
        for _ in range(config.em_iters):
            lam_row = lam[c_act]
            denom = (1.0 - lam_row) * p_true + lam_row * hits
            resp = np.where(hits > 0.0, lam_row / np.maximum(denom, 1e-12), 0.0)
            resp_sum = np.bincount(c_act, weights=resp, minlength=self.num_contexts)
            lam = np.where(
                counts > 0.0,
                np.clip(resp_sum / (counts + config.prior_strength), 0.0, config.max_lambda),
                0.0,
            )
        # Zero out negligible copy weights to keep active adjustments crisp.
        lam[lam < 1e-3] = 0.0
        self.gates = lam.astype(np.float32)

    def apply_probs_inplace(
        self, probs: np.ndarray, ptrs: np.ndarray, ctxs: np.ndarray,
    ) -> np.ndarray:
        vocab = probs.shape[1]
        active = (ptrs > 0) & (ptrs < vocab)
        if not np.any(active):
            return probs
        lam = self.gates[ctxs[active]]
        nonzero = lam > 0.0
        if not np.any(nonzero):
            return probs
        rows = np.nonzero(active)[0][nonzero]
        p_toks = ptrs[rows]
        lam_nz = lam[nonzero].astype(probs.dtype)
        probs[rows] *= (1.0 - lam_nz)[:, None]
        probs[rows, p_toks] += lam_nz
        return probs

    def summary(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "kind": self.kind,
            "params": dict(self.params),
            "trigger": self.trigger_node.feature_id if self.trigger_node is not None else None,
            "num_contexts": self.num_contexts,
            "status": self.status,
            "val_gains": [round(float(x), 5) for x in self.val_gains],
            "active_hits": self.active_hits,
            "active_total": self.active_total,
            "hit_rate": round(self.active_hits / max(self.active_total, 1), 4),
            "max_lambda": round(float(np.max(self.gates)) if len(self.gates) else 0.0, 4),
        }


class ContextCopyHead:
    """Self-discovering, fold-validated collection of pointer-generator copy rules."""

    def __init__(
        self,
        vocab: Sequence[str],
        config: ContextCopyConfig | None = None,
    ):
        self.vocab = [str(v) for v in vocab]
        self.vocab_size = len(self.vocab)
        self.config = config or ContextCopyConfig()
        self.library = ContextFeatureLibrary(max_nodes=64, vocab_size=self.vocab_size)
        self.profiler = FeatureProfiler(self.library, self.vocab)
        self.rules: list[PointerCopyRule] = []
        self.active_rules: list[PointerCopyRule] = []
        self._frozen = False

    def freeze(self) -> "ContextCopyHead":
        self._frozen = True
        return self

    def fit_and_validate(
        self,
        train_stream: Sequence[int],
        base_train_probs: np.ndarray,
        val_streams: Sequence[tuple[Sequence[int], np.ndarray]],
        *,
        validation_folds: int = 2,
        from_logits: bool = False,
    ) -> list[dict]:
        """Discover pointer rules on train, fit exact EM copy weights, promote fold-validated rules."""
        if self._frozen:
            raise RuntimeError("cannot refit a frozen ContextCopyHead")
        train = np.asarray(train_stream, dtype=np.int64).reshape(-1)
        train_targets = train[1:]
        cur_tr = (
            _logits_to_probs(base_train_probs) if from_logits
            else np.asarray(base_train_probs, dtype=np.float32).copy()
        )

        val_states = []
        for v_stream, v_arr in val_streams:
            vs = np.asarray(v_stream, dtype=np.int64).reshape(-1)
            vt = vs[1:]
            vp = _logits_to_probs(v_arr) if from_logits else np.asarray(v_arr, dtype=np.float32).copy()
            folds = [f for f in np.array_split(np.arange(len(vt)), validation_folds) if len(f)]
            val_states.append({"stream": vs, "targets": vt, "probs": vp, "folds": folds})

        candidates: list[PointerCopyRule] = []
        for order in sorted(self.config.suffix_orders, reverse=True):
            candidates.append(PointerCopyRule(
                rule_id=f"suffix_copy_o{order}",
                kind="suffix_match",
                params={
                    "order": int(order),
                    "max_window": int(self.config.max_window),
                    "dist_buckets": tuple(self.config.dist_buckets),
                },
                num_contexts=len(self.config.dist_buckets),
            ))

        if self.config.include_anchor_copy:
            anchors = discover_anchor_tokens(
                train, self.vocab_size, max_anchors=self.config.max_anchors,
            )
            cmap, num_classes = discover_symbol_classes(
                train, self.vocab_size, min_similarity=self.config.class_min_similarity,
            )
            class_trigger = None
            if 1 < num_classes <= 64:
                class_trigger = ContextFeatureNode(
                    "copy_trigger_class_0", "symbol_class_offset",
                    {"offset": 0, "class_map": cmap, "num_classes": num_classes},
                    level=2,
                )
                self.library.register(class_trigger)
            for anchor in anchors:
                if class_trigger is not None:
                    trigger_node = class_trigger
                    num_ctx = num_classes + 1
                else:
                    dist_id = f"copy_trigger_dist_{anchor}"
                    trigger_node = ContextFeatureNode(
                        dist_id, "anchor_distance",
                        {"anchor": int(anchor), "max_distance": 16},
                        level=2,
                    )
                    self.library.register(trigger_node)
                    num_ctx = 18
                for occ in self.config.anchor_occurrences:
                    for slot_off in self.config.anchor_slot_offsets:
                        tag = f"p{slot_off}" if slot_off >= 0 else f"m{abs(slot_off)}"
                        candidates.append(PointerCopyRule(
                            rule_id=f"anchor_copy_{anchor}_o{occ}_{tag}",
                            kind="anchor_pointer",
                            params={
                                "anchor": int(anchor),
                                "occurrence": int(occ),
                                "slot_offset": int(slot_off),
                            },
                            num_contexts=num_ctx,
                            trigger_node=trigger_node,
                        ))

        self.rules = []
        self.active_rules = []
        summaries = []
        for rule in candidates:
            tr_ptrs, tr_ctxs = rule.pointers_and_contexts(train, self.profiler)
            rule.fit_gates(cur_tr, tr_ptrs, tr_ctxs, train_targets, self.config)
            if rule.active_total == 0 or float(np.max(rule.gates)) < 1e-3:
                rule.status = "rejected"
                self.rules.append(rule)
                summaries.append(rule.summary())
                continue
            all_gains = []
            val_cached = []
            for vs in val_states:
                vp, vc = rule.pointers_and_contexts(vs["stream"], self.profiler)
                val_cached.append((vp, vc))
                for fold in vs["folds"]:
                    before = _nll_with_copy(
                        vs["probs"], vp, vc, np.zeros_like(rule.gates), vs["targets"], fold,
                    )
                    after = _nll_with_copy(
                        vs["probs"], vp, vc, rule.gates, vs["targets"], fold,
                    )
                    all_gains.append(before - after)
            rule.val_gains = all_gains
            if all_gains and all(g > self.config.promotion_gain for g in all_gains):
                rule.status = "active"
                self.active_rules.append(rule)
                rule.apply_probs_inplace(cur_tr, tr_ptrs, tr_ctxs)
                for vs, (vp, vc) in zip(val_states, val_cached):
                    rule.apply_probs_inplace(vs["probs"], vp, vc)
            else:
                rule.status = "rejected"
            self.rules.append(rule)
            summaries.append(rule.summary())
        return summaries

    def apply_stream_probs(
        self, stream: Sequence[int], base_probs: np.ndarray, *, from_logits: bool = False,
    ) -> np.ndarray:
        """Apply all active copy rules to a stream's base probabilities (frozen-safe)."""
        out = (
            _logits_to_probs(base_probs) if from_logits
            else np.asarray(base_probs, dtype=np.float32).copy()
        )
        for rule in self.active_rules:
            ptrs, ctxs = rule.pointers_and_contexts(stream, self.profiler)
            rule.apply_probs_inplace(out, ptrs, ctxs)
        return out

    def apply_step_probs(
        self, seq: Sequence[int], base_vec: np.ndarray, *, from_logits: bool = False,
    ) -> np.ndarray:
        """Apply all active copy rules at the final position of live generation ``seq``."""
        out = (
            _logits_to_probs(np.asarray(base_vec, dtype=np.float32)).astype(np.float64)
            if from_logits else np.asarray(base_vec, dtype=np.float64).copy()
        )
        vocab = len(out)
        for rule in self.active_rules:
            ptr, ctx = rule.step_pointer_and_context(seq, self.profiler)
            if 0 < ptr < vocab:
                lam = float(rule.gates[ctx])
                if lam > 0.0:
                    out *= (1.0 - lam)
                    out[ptr] += lam
        return out
