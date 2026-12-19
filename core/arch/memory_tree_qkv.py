"""Asymmetric multi-hop QKV reasoning over the Memory Compression Tree.

Bridges ``MemoryGraph`` (coarse ``passage`` nodes over fine ``frame`` leaves
with named ``MemoryKeys``) and multi-hop relational sequence understanding:

  1. **Content-gated local segment encoder**: adaptive per-step gating over
     token + local-position embeddings (content-dependent generalization of
     the RC circuit).
  2. **Structure-preserving passage compression**: builds ``level=1`` passage
     nodes from ordered boundary state + learned salience pooling (with an
     ablation switch ``passage_mode='mean'`` matching legacy arithmetic-mean
     summaries).
  3. **Asymmetric multi-hop read-write loop**: runs ``R`` hops of multi-head
     asymmetric ``(W_Q, W_K, W_V)`` addressing with causal recency bias and
     a learnable abstain (null) slot, writing each hop's retrieved semantic
     vector back into the working state before issuing the next hop's query.
     Setting ``symmetric_qk=True`` ties ``W_K = W_Q`` for controlled ablation.
  4. **Coarse-to-fine tree leaf pointer**: optionally zooms from top
     ``coarse_k`` passages down into their child leaf tokens (matching
     ``MemoryGraph.query_tree`` with ``parent_prior``) to support zero-shot
     copying of brand-new entities never seen during training.

Strictly task-agnostic and causal: no task labels, punctuation heuristics, or
hardcoded semantic roles appear anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .memory_nodes import MemoryContext, MemoryGraph, MemoryKeys, MemoryNode


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(np.clip(shifted, -30.0, 0.0))
    return exps / np.maximum(np.sum(exps, axis=axis, keepdims=True), 1e-12)


def _layernorm_fwd(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = diff * inv_std
    out = x_hat * gamma + beta
    return out, (x_hat, inv_std)


def _layernorm_bwd(
    dout: np.ndarray,
    cache: Tuple[np.ndarray, np.ndarray],
    gamma: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std = cache
    axes = tuple(range(dout.ndim - 1))
    dgamma = np.sum(dout * x_hat, axis=axes)
    dbeta = np.sum(dout, axis=axes)
    dx_hat = dout * gamma
    d = x_hat.shape[-1]
    dx = (inv_std / d) * (
        d * dx_hat
        - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


@dataclass(frozen=True)
class MemoryTreeQKVConfig:
    """Configuration for :class:`MemoryTreeQKV`."""

    dim: int = 32
    num_heads: int = 2
    num_hops: int = 3
    max_segment_len: int = 32
    boundary_ids: Tuple[int, ...] = ()
    chunk_size: int = 12
    passage_mode: str = "structured"  # "structured" | "mean"
    symmetric_qk: bool = False
    shared_tree_kv: bool = False
    enable_pointer: bool = False
    pointer_only: bool = False
    pointer_aux_weight: float = 0.0
    coarse_k: int = 0  # 0 = attend all prior passages; >0 = top-k coarse tree pruning
    parent_prior: float = 1.0
    lr: float = 0.004
    weight_decay: float = 1e-3
    grad_clip: float = 5.0
    seed: int = 7

    def __post_init__(self) -> None:
        if type(self.dim) is not int or self.dim < 4:
            raise ValueError("dim must be an integer >= 4")
        if type(self.num_heads) is not int or self.num_heads < 1 or self.dim % self.num_heads != 0:
            raise ValueError("num_heads must positively divide dim")
        if type(self.num_hops) is not int or self.num_hops < 0:
            raise ValueError("num_hops must be a non-negative integer")
        if type(self.max_segment_len) is not int or self.max_segment_len < 2:
            raise ValueError("max_segment_len must be >= 2")
        if type(self.chunk_size) is not int or self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if self.passage_mode not in ("structured", "mean"):
            raise ValueError("passage_mode must be 'structured' or 'mean'")
        if type(self.coarse_k) is not int or self.coarse_k < 0:
            raise ValueError("coarse_k must be >= 0")
        if not isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative and finite")
        if not isfinite(self.grad_clip) or self.grad_clip <= 0.0:
            raise ValueError("grad_clip must be positive and finite")
        object.__setattr__(
            self, "boundary_ids", tuple(sorted(set(int(b) for b in self.boundary_ids))),
        )


def segment_token_stream(
    tokens: Sequence[int],
    boundary_ids: Tuple[int, ...] = (),
    chunk_size: int = 12,
) -> List[np.ndarray]:
    """Split a discrete stream into causal segments using generic boundaries."""
    arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
    if len(arr) == 0:
        return []
    bset = set(int(b) for b in boundary_ids)
    segs: List[np.ndarray] = []
    start = 0
    for i, tok in enumerate(arr):
        if bset:
            if int(tok) in bset:
                segs.append(arr[start:i + 1])
                start = i + 1
        else:
            if (i - start + 1) >= chunk_size:
                segs.append(arr[start:i + 1])
                start = i + 1
    if start < len(arr):
        segs.append(arr[start:])
    return segs


class MemoryTreeQKV:
    """Asymmetric multi-hop QKV reasoner backed by the Memory Compression Tree.

    Each input example is a causal token prefix split into prior completed
    passages ``0 .. P-1`` plus the active query prefix segment ``q``.  The
    model encodes every passage into a ``MemoryNode`` (with child leaf tokens),
    executes ``num_hops`` asymmetric QKV read-write cycles over the tree, and
    predicts the next symbol (optionally mixing in a coarse-to-fine leaf
    pointer distribution for zero-shot unseen-entity generalization).
    """

    def __init__(
        self, vocab_size: int, config: Optional[MemoryTreeQKVConfig] = None,
    ) -> None:
        if type(vocab_size) is not int or vocab_size < 2:
            raise ValueError("vocab_size must be an integer >= 2")
        self.vocab_size = int(vocab_size)
        self.config = config or MemoryTreeQKVConfig()
        self.params: Dict[str, np.ndarray] = {}
        self._m: Dict[str, np.ndarray] = {}
        self._v: Dict[str, np.ndarray] = {}
        self._step: int = 0
        self._init_params()

    def _init_params(self) -> None:
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        d = cfg.dim
        h = cfg.num_heads
        v = self.vocab_size
        s_in = float(1.0 / np.sqrt(d))

        p = self.params
        p["E"] = rng.normal(0.0, s_in, (v, d)).astype(np.float64)
        p["P_pos"] = rng.normal(0.0, 0.5 * s_in, (cfg.max_segment_len, d)).astype(np.float64)

        # Content-gated adaptive RC segment encoder
        p["W_ue"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
        p["W_uh"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
        p["b_u"] = np.zeros(d, dtype=np.float64)
        p["W_ge"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
        p["W_gh"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
        p["b_g"] = np.zeros(d, dtype=np.float64)

        # Structure-preserving passage compressor (level=1 node summary)
        p["w_sal"] = rng.normal(0.0, s_in, (d,)).astype(np.float64)
        p["W_cend"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
        p["W_csal"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
        p["b_c"] = np.zeros(d, dtype=np.float64)
        p["ln_c_g"] = np.ones(d, dtype=np.float64)
        p["ln_c_b"] = np.zeros(d, dtype=np.float64)
        p["ln_out_g"] = np.ones(d, dtype=np.float64)
        p["ln_out_b"] = np.zeros(d, dtype=np.float64)

        # Multi-hop asymmetric QKV + write-back parameters
        if cfg.shared_tree_kv and cfg.num_hops > 0:
            if not cfg.symmetric_qk:
                p["Wk_tree"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["Wv_tree"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
        for r in range(cfg.num_hops):
            p[f"Wq_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            if not cfg.shared_tree_kv:
                if not cfg.symmetric_qk:
                    p[f"Wk_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
                p[f"Wv_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p[f"Wo_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p[f"bo_{r}"] = np.zeros(d, dtype=np.float64)
            p[f"rec_{r}"] = np.zeros(h, dtype=np.float64)
            p[f"null_{r}"] = np.zeros(h, dtype=np.float64)
            p[f"ln1_g_{r}"] = np.ones(d, dtype=np.float64)
            p[f"ln1_b_{r}"] = np.zeros(d, dtype=np.float64)
            p[f"W1_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p[f"b1_{r}"] = np.zeros(d, dtype=np.float64)
            p[f"W2_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p[f"b2_{r}"] = np.zeros(d, dtype=np.float64)
            p[f"ln2_g_{r}"] = np.ones(d, dtype=np.float64)
            p[f"ln2_b_{r}"] = np.zeros(d, dtype=np.float64)

        # Vocabulary readout
        p["W_out"] = rng.normal(0.0, s_in, (d, v)).astype(np.float64)
        p["b_out"] = np.zeros(v, dtype=np.float64)

        # 2-level hierarchical tree leaf pointer: P(p, tau) = A_tree(p) * a_local(tau | p)
        if cfg.enable_pointer:
            p["Wq_tree"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            if not cfg.symmetric_qk:
                p["Wk_tree_ptr"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["rec_tree"] = np.zeros(1, dtype=np.float64)
            p["Wq_ptr"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["Wk_ptr"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["w_ptr_gate"] = np.zeros(d, dtype=np.float64)
            p["b_ptr_gate"] = np.array([-0.5], dtype=np.float64)

        for name, arr in p.items():
            self._m[name] = np.zeros_like(arr)
            self._v[name] = np.zeros_like(arr)

    def _encode_segments_fwd(
        self,
        tok_ids: np.ndarray,  # (N, L) int64
        lengths: np.ndarray,  # (N,) int64 >= 1
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Encode ``N`` padded segments into leaf states ``H`` and passage vectors ``C``."""
        p = self.params
        cfg = self.config
        n, max_l = tok_ids.shape
        d = cfg.dim
        pos_idx = np.minimum(np.arange(max_l), cfg.max_segment_len - 1)
        pos_emb = p["P_pos"][pos_idx]  # (L, d)
        tok_emb = p["E"][tok_ids]  # (N, L, d)
        x_emb = tok_emb + pos_emb[None, :, :]  # (N, L, d)

        mask = (np.arange(max_l)[None, :] < lengths[:, None])  # (N, L)
        h_all = np.zeros((n, max_l, d), dtype=np.float64)
        h_prev_all = np.zeros((n, max_l, d), dtype=np.float64)
        u_all = np.zeros((n, max_l, d), dtype=np.float64)
        g_all = np.zeros((n, max_l, d), dtype=np.float64)

        # Precompute input projections across all timesteps at once
        xe_u = x_emb @ p["W_ue"] + p["b_u"]  # (N, L, d)
        xe_g = x_emb @ p["W_ge"] + p["b_g"]  # (N, L, d)

        h_cur = np.zeros((n, d), dtype=np.float64)
        for t in range(max_l):
            m_t = mask[:, t : t + 1]  # (N, 1)
            h_prev_all[:, t, :] = h_cur
            u_t = np.tanh(xe_u[:, t, :] + h_cur @ p["W_uh"])
            g_t = _sigmoid(xe_g[:, t, :] + h_cur @ p["W_gh"])
            h_next = (1.0 - g_t) * h_cur + g_t * (x_emb[:, t, :] + u_t)
            h_cur = np.where(m_t, h_next, h_cur)
            u_all[:, t, :] = u_t
            g_all[:, t, :] = g_t
            h_all[:, t, :] = np.where(m_t, h_cur, 0.0)

        h_end = h_cur  # (N, d), last valid token state per segment

        if cfg.passage_mode == "mean":
            inv_len = 1.0 / np.maximum(lengths[:, None].astype(np.float64), 1.0)
            c_vec = h_all.sum(axis=1) * inv_len
            sal_alpha = None
            sal_pool = None
            c_nonlin = None
        else:
            sal_logits = np.einsum("nld,d->nl", h_all, p["w_sal"])  # (N, L)
            sal_logits = np.where(mask, sal_logits, -1e9)
            sal_alpha = _softmax(sal_logits, axis=1) * mask.astype(np.float64)
            sal_pool = np.einsum("nl,nld->nd", sal_alpha, h_all)  # (N, d)
            c_nonlin = np.tanh(h_end @ p["W_cend"] + sal_pool @ p["W_csal"] + p["b_c"])
            c_vec = h_end + sal_pool + c_nonlin

        cache = {
            "tok_ids": tok_ids,
            "lengths": lengths,
            "mask": mask,
            "pos_idx": pos_idx,
            "x_emb": x_emb,
            "h_all": h_all,
            "h_prev_all": h_prev_all,
            "u_all": u_all,
            "g_all": g_all,
            "h_end": h_end,
            "sal_alpha": sal_alpha,
            "sal_pool": sal_pool,
            "c_nonlin": c_nonlin,
            "c_vec": c_vec,
        }
        return h_all, c_vec, cache

    def _encode_segments_bwd(
        self,
        dh_all_ext: Optional[np.ndarray],  # (N, L, d) or None
        dc_vec: Optional[np.ndarray],  # (N, d) or None
        dh_end_ext: Optional[np.ndarray],  # (N, d) or None
        cache: Dict[str, Any],
        grads: Dict[str, np.ndarray],
    ) -> None:
        p = self.params
        cfg = self.config
        tok_ids = cache["tok_ids"]
        lengths = cache["lengths"]
        mask = cache["mask"]
        pos_idx = cache["pos_idx"]
        x_emb = cache["x_emb"]
        h_all = cache["h_all"]
        h_prev_all = cache["h_prev_all"]
        u_all = cache["u_all"]
        g_all = cache["g_all"]
        h_end = cache["h_end"]
        n, max_l, d = h_all.shape

        dh_all = (
            np.zeros_like(h_all)
            if dh_all_ext is None
            else dh_all_ext * mask[:, :, None]
        )
        dh_end = np.zeros((n, d), dtype=np.float64) if dh_end_ext is None else dh_end_ext.copy()

        if dc_vec is not None:
            if cfg.passage_mode == "mean":
                inv_len = 1.0 / np.maximum(lengths[:, None].astype(np.float64), 1.0)
                dh_all += (dc_vec * inv_len)[:, None, :] * mask[:, :, None]
            else:
                c_nonlin = cache["c_nonlin"]
                sal_alpha = cache["sal_alpha"]
                sal_pool = cache["sal_pool"]
                dc_pre = dc_vec * (1.0 - c_nonlin * c_nonlin)  # (N, d)
                grads["W_cend"] += h_end.T @ dc_pre
                grads["W_csal"] += sal_pool.T @ dc_pre
                grads["b_c"] += dc_pre.sum(axis=0)
                dh_end += dc_vec + dc_pre @ p["W_cend"].T
                dsal_pool = dc_vec + dc_pre @ p["W_csal"].T  # (N, d)

                # Backprop through salience pooling
                dh_all += sal_alpha[:, :, None] * dsal_pool[:, None, :]
                dsal_alpha = np.einsum("nd,nld->nl", dsal_pool, h_all)  # (N, L)
                dot = np.sum(dsal_alpha * sal_alpha, axis=1, keepdims=True)
                dsal_logits = sal_alpha * (dsal_alpha - dot) * mask  # (N, L)
                grads["w_sal"] += np.einsum("nl,nld->d", dsal_logits, h_all)
                dh_all += dsal_logits[:, :, None] * p["w_sal"][None, None, :]

        # Backprop through gated causal recurrence
        last_idx = np.maximum(lengths - 1, 0)
        dh_all[np.arange(n), last_idx, :] += dh_end

        dx_emb = np.zeros_like(x_emb)
        dh_next = np.zeros((n, d), dtype=np.float64)
        for t in range(max_l - 1, -1, -1):
            m_t = mask[:, t : t + 1]  # (N, 1)
            dh_t = np.where(m_t, dh_all[:, t, :] + dh_next, 0.0)
            u_t = u_all[:, t, :]
            g_t = g_all[:, t, :]
            hp_t = h_prev_all[:, t, :]
            xe_t = x_emb[:, t, :]

            du_t = dh_t * g_t
            dg_t = dh_t * (xe_t + u_t - hp_t)
            da_t = du_t * (1.0 - u_t * u_t)
            dz_t = dg_t * g_t * (1.0 - g_t)

            grads["W_ue"] += xe_t.T @ da_t
            grads["W_uh"] += hp_t.T @ da_t
            grads["b_u"] += da_t.sum(axis=0)
            grads["W_ge"] += xe_t.T @ dz_t
            grads["W_gh"] += hp_t.T @ dz_t
            grads["b_g"] += dz_t.sum(axis=0)

            dx_emb[:, t, :] = dh_t * g_t + da_t @ p["W_ue"].T + dz_t @ p["W_ge"].T
            dh_prev_active = dh_t * (1.0 - g_t) + da_t @ p["W_uh"].T + dz_t @ p["W_gh"].T
            dh_next = np.where(m_t, dh_prev_active, dh_next)

        # Scatter gradients back to token & position embeddings
        flat_toks = tok_ids[mask]
        flat_dx = dx_emb[mask]
        np.add.at(grads["E"], flat_toks, flat_dx)
        pos_grad = (dx_emb * mask[:, :, None]).sum(axis=0)  # (L, d)
        np.add.at(grads["P_pos"], pos_idx, pos_grad)

    def _pack_batch(
        self,
        examples: Sequence[Tuple[Sequence[Sequence[int]], Sequence[int]]],
    ) -> Dict[str, Any]:
        """Pack variable-length ``(prior_passages, query_tokens)`` into padded tensors."""
        b = len(examples)
        max_p = max((len(ex[0]) for ex in examples), default=0)
        max_pl = 1
        for passages, _ in examples:
            for seg in passages:
                if len(seg) > max_pl:
                    max_pl = len(seg)
        max_ql = max((len(ex[1]) for ex in examples), default=1)
        max_p = max(max_p, 1)

        p_toks = np.zeros((b, max_p, max_pl), dtype=np.int64)
        p_lens = np.ones((b, max_p), dtype=np.int64)
        p_mask = np.zeros((b, max_p), dtype=bool)
        p_recency = np.zeros((b, max_p), dtype=np.float64)

        q_toks = np.zeros((b, max_ql), dtype=np.int64)
        q_lens = np.ones(b, dtype=np.int64)

        for i, (passages, q_seg) in enumerate(examples):
            n_p = len(passages)
            for j, seg in enumerate(passages):
                arr = np.asarray(seg, dtype=np.int64).reshape(-1)
                if len(arr) == 0:
                    continue
                p_toks[i, j, : len(arr)] = np.clip(arr, 0, self.vocab_size - 1)
                p_lens[i, j] = len(arr)
                p_mask[i, j] = True
                # Strictly causal relative passage distance: most recent passage has dist=1
                p_recency[i, j] = np.log(1.0 + float(n_p - j))
            q_arr = np.asarray(q_seg, dtype=np.int64).reshape(-1)
            q_len = max(len(q_arr), 1)
            if len(q_arr) > 0:
                q_toks[i, : len(q_arr)] = np.clip(q_arr, 0, self.vocab_size - 1)
            q_lens[i] = q_len

        return {
            "B": b,
            "P": max_p,
            "PL": max_pl,
            "QL": max_ql,
            "p_toks": p_toks,
            "p_lens": p_lens,
            "p_mask": p_mask,
            "p_recency": p_recency,
            "q_toks": q_toks,
            "q_lens": q_lens,
        }

    def _forward_batch(
        self,
        batch: Dict[str, Any],
        *,
        record_trace: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Forward pass returning next-token probabilities ``(B, V)`` and cache."""
        p = self.params
        cfg = self.config
        b, n_p, pl = batch["B"], batch["P"], batch["PL"]
        d = cfg.dim
        h = cfg.num_heads
        dk = d // h
        scale = 1.0 / np.sqrt(float(dk))

        # 1. Encode all prior passages into leaf states & compressed passage vectors
        p_toks_flat = batch["p_toks"].reshape(b * n_p, pl)
        p_lens_flat = batch["p_lens"].reshape(b * n_p)
        p_leaf_h_flat, c_flat, p_enc_cache = self._encode_segments_fwd(p_toks_flat, p_lens_flat)
        p_leaf_h = p_leaf_h_flat.reshape(b, n_p, pl, d)
        c_raw = c_flat.reshape(b, n_p, d)  # (B, P, d)
        c_mat, ln_c_cache = _layernorm_fwd(c_raw, p["ln_c_g"], p["ln_c_b"])
        p_mask = batch["p_mask"]  # (B, P)
        p_rec = batch["p_recency"]  # (B, P)

        # 2. Encode active query segment
        _, _, q_enc_cache = self._encode_segments_fwd(batch["q_toks"], batch["q_lens"])
        s = q_enc_cache["h_end"].copy()  # (B, d)

        # 3. Multi-hop asymmetric QKV read-write loop (Pre-LN residual highway)
        hop_caches: List[Dict[str, Any]] = []
        hop_traces: List[np.ndarray] = []
        last_coarse_scores = np.zeros((b, n_p), dtype=np.float64)

        for r in range(cfg.num_hops):
            wq = p[f"Wq_{r}"]
            if cfg.symmetric_qk:
                wk = wq
            else:
                wk = p["Wk_tree"] if cfg.shared_tree_kv else p[f"Wk_{r}"]
            wv = p["Wv_tree"] if cfg.shared_tree_kv else p[f"Wv_{r}"]
            wo = p[f"Wo_{r}"]
            bo = p[f"bo_{r}"]
            rec_w = p[f"rec_{r}"]  # (H,)
            null_b = p[f"null_{r}"]  # (H,)

            s_norm1, ln1_cache = _layernorm_fwd(s, p[f"ln1_g_{r}"], p[f"ln1_b_{r}"])
            q_proj = (s_norm1 @ wq).reshape(b, h, dk)  # (B, H, dk)
            k_proj = (c_mat @ wk).reshape(b, n_p, h, dk).transpose(0, 2, 1, 3)  # (B, H, P, dk)
            v_proj = (c_mat @ wv).reshape(b, n_p, h, dk).transpose(0, 2, 1, 3)  # (B, H, P, dk)

            # Raw asymmetric scores + causal recency bias
            raw_scores = np.einsum("bhd,bhpd->bhp", q_proj, k_proj) * scale  # (B, H, P)
            scores = raw_scores - rec_w[None, :, None] * p_rec[:, None, :]
            scores = np.where(p_mask[:, None, :], scores, -1e9)

            # Optional coarse_k tree pruning per hop
            active_mask = np.broadcast_to(p_mask[:, None, :], (b, h, n_p)).copy()
            if cfg.coarse_k > 0 and n_p > cfg.coarse_k:
                topk_idx = np.argpartition(-scores, cfg.coarse_k - 1, axis=-1)[..., : cfg.coarse_k]
                pruned = np.zeros((b, h, n_p), dtype=bool)
                b_ix = np.arange(b)[:, None, None]
                h_ix = np.arange(h)[None, :, None]
                pruned[b_ix, h_ix, topk_idx] = True
                active_mask = active_mask & pruned
                scores = np.where(active_mask, scores, -1e9)

            last_coarse_scores = np.where(p_mask, scores.max(axis=1), -1e9)

            # Append learnable abstain (null) slot so empty/irrelevant memory returns ~0
            null_col = np.broadcast_to(null_b[None, :, None], (b, h, 1))
            full_logits = np.concatenate([scores, null_col], axis=-1)  # (B, H, P+1)
            full_attn = _softmax(full_logits, axis=-1)
            attn_p = full_attn[:, :, :n_p]  # (B, H, P)

            if record_trace:
                hop_traces.append(attn_p.copy())

            m_heads = np.einsum("bhp,bhpd->bhd", attn_p, v_proj)  # (B, H, dk)
            m_flat = m_heads.reshape(b, d)
            u_hop = m_flat @ wo + bo  # (B, d)

            s_mid = s + u_hop
            s_norm2, ln2_cache = _layernorm_fwd(s_mid, p[f"ln2_g_{r}"], p[f"ln2_b_{r}"])
            ff_h = np.tanh(s_norm2 @ p[f"W1_{r}"] + p[f"b1_{r}"])
            ff_out = ff_h @ p[f"W2_{r}"] + p[f"b2_{r}"]
            s_next = s_mid + ff_out

            hop_caches.append({
                "s_norm1": s_norm1,
                "q_proj": q_proj,
                "k_proj": k_proj,
                "v_proj": v_proj,
                "active_mask": active_mask,
                "full_attn": full_attn,
                "attn_p": attn_p,
                "m_flat": m_flat,
                "ln1_cache": ln1_cache,
                "s_norm2": s_norm2,
                "ff_h": ff_h,
                "ln2_cache": ln2_cache,
            })
            s = s_next

        # 4. Final norm & vocabulary distribution
        s_out, ln_out_cache = _layernorm_fwd(s, p["ln_out_g"], p["ln_out_b"])
        vocab_logits = s_out @ p["W_out"] + p["b_out"]  # (B, V)
        p_vocab = _softmax(vocab_logits, axis=-1)

        ptr_cache: Optional[Dict[str, Any]] = None
        if cfg.enable_pointer:
            # Exact 2-level tree factorization: P(p, tau) = A_tree(p) * a_local(tau | p)
            inv_sqrt_d = 1.0 / np.sqrt(float(d))
            wk_tp = p["Wq_tree"] if cfg.symmetric_qk else p["Wk_tree_ptr"]
            q_tree = s_out @ p["Wq_tree"]  # (B, d)
            k_tree = c_mat @ wk_tp  # (B, P, d)
            tree_scores = np.einsum("bd,bpd->bp", q_tree, k_tree) * inv_sqrt_d - p["rec_tree"][0] * p_rec
            tree_mask = p_mask.copy()
            if cfg.coarse_k > 0 and n_p > cfg.coarse_k:
                topk_p = np.argpartition(-np.where(tree_mask, tree_scores, -1e9), cfg.coarse_k - 1, axis=-1)[:, : cfg.coarse_k]
                pruned_p = np.zeros((b, n_p), dtype=bool)
                pruned_p[np.arange(b)[:, None], topk_p] = True
                tree_mask = tree_mask & pruned_p
            tree_scores_masked = np.where(tree_mask, tree_scores, -1e9)
            has_any_p = tree_mask.any(axis=-1)
            a_tree = _softmax(tree_scores_masked, axis=-1) * tree_mask.astype(np.float64)  # (B, P)

            # Level-0 fine leaf slot selector within each passage
            leaf_mask = tree_mask[:, :, None] & (
                np.arange(pl)[None, None, :] < batch["p_lens"][:, :, None]
            )  # (B, P, PL)
            q_ptr = s_out @ p["Wq_ptr"]  # (B, d)
            k_leaf = p_leaf_h @ p["Wk_ptr"]  # (B, P, PL, d)
            leaf_scores = np.einsum("bd,bpld->bpl", q_ptr, k_leaf) * inv_sqrt_d
            leaf_scores_masked = np.where(leaf_mask, leaf_scores, -1e9)
            a_local = _softmax(leaf_scores_masked, axis=-1) * leaf_mask.astype(np.float64)  # (B, P, PL)

            joint_w = a_tree[:, :, None] * a_local  # (B, P, PL)
            joint_flat = joint_w.reshape(b, n_p * pl)

            gate_raw = s_out @ p["w_ptr_gate"] + p["b_ptr_gate"][0]  # (B,)
            if cfg.pointer_only:
                ptr_gate = np.where(has_any_p, 1.0, 0.0)
            else:
                ptr_gate = np.where(has_any_p, _sigmoid(gate_raw), 0.0)  # (B,)

            p_copy = np.zeros((b, self.vocab_size), dtype=np.float64)
            flat_leaf_toks = batch["p_toks"].reshape(b, n_p * pl)
            row_idx = np.broadcast_to(np.arange(b)[:, None], (b, n_p * pl))
            np.add.at(p_copy, (row_idx, flat_leaf_toks), joint_flat)

            probs = (1.0 - ptr_gate[:, None]) * p_vocab + ptr_gate[:, None] * p_copy
            ptr_cache = {
                "tree_mask": tree_mask,
                "q_tree": q_tree,
                "k_tree": k_tree,
                "a_tree": a_tree,
                "leaf_mask": leaf_mask,
                "q_ptr": q_ptr,
                "k_leaf": k_leaf,
                "a_local": a_local,
                "leaf_attn_flat": joint_flat,
                "ptr_gate": ptr_gate,
                "has_any_leaf": has_any_p,
                "p_copy": p_copy,
                "flat_leaf_toks": flat_leaf_toks,
            }
        else:
            probs = p_vocab

        cache = {
            "batch": batch,
            "p_enc_cache": p_enc_cache,
            "q_enc_cache": q_enc_cache,
            "p_leaf_h": p_leaf_h,
            "c_mat": c_mat,
            "ln_c_cache": ln_c_cache,
            "hop_caches": hop_caches,
            "s_final": s_out,
            "ln_out_cache": ln_out_cache,
            "p_vocab": p_vocab,
            "probs": probs,
            "ptr_cache": ptr_cache,
            "hop_traces": hop_traces,
        }
        return probs, cache

    def _backward_batch(
        self, targets: np.ndarray, cache: Dict[str, Any],
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        p = self.params
        cfg = self.config
        batch = cache["batch"]
        b, n_p, pl = batch["B"], batch["P"], batch["PL"]
        d = cfg.dim
        h = cfg.num_heads
        dk = d // h
        scale = 1.0 / np.sqrt(float(dk))

        grads = {name: np.zeros_like(arr) for name, arr in p.items()}
        probs = cache["probs"]
        p_vocab = cache["p_vocab"]
        s_final = cache["s_final"]
        c_mat = cache["c_mat"]
        p_leaf_h = cache["p_leaf_h"]
        p_rec = batch["p_recency"]

        rows = np.arange(b)
        y = np.asarray(targets, dtype=np.int64).reshape(b)
        p_true = np.maximum(probs[rows, y], 1e-12)
        loss = float(-np.mean(np.log(p_true)))

        ds = np.zeros_like(s_final)
        dc_mat = np.zeros_like(c_mat)
        dp_leaf_h: Optional[np.ndarray] = None

        if cfg.enable_pointer and cache["ptr_cache"] is not None:
            pc = cache["ptr_cache"]
            ptr_gate = pc["ptr_gate"]
            p_copy = pc["p_copy"]
            flat_toks = pc["flat_leaf_toks"]  # (B, P*PL)
            hit_mask = (flat_toks == y[:, None]).astype(np.float64)

            if cfg.pointer_aux_weight > 0.0 and not cfg.pointer_only:
                # Joint single-pass objective: L_vocab(p_vocab, y) + aux * L_copy(p_copy, y)
                p_v_true = np.maximum(p_vocab[rows, y], 1e-12)
                has_hit = (hit_mask.sum(axis=-1) > 0) & pc["has_any_leaf"]
                p_c_true = np.maximum(p_copy[rows, y], 1e-12)
                l_vocab = float(-np.mean(np.log(p_v_true)))
                l_copy = float(-np.mean(np.where(has_hit, np.log(p_c_true), 0.0)))
                loss = l_vocab + float(cfg.pointer_aux_weight) * l_copy

                d_vlogits = p_vocab.copy()
                d_vlogits[rows, y] -= 1.0
                d_vlogits /= float(b)
                grads["W_out"] += s_final.T @ d_vlogits
                grads["b_out"] += d_vlogits.sum(axis=0)
                ds += d_vlogits @ p["W_out"].T

                coeff = np.where(has_hit, -float(cfg.pointer_aux_weight) / (float(b) * p_c_true), 0.0)
                dw = (coeff[:, None] * hit_mask).reshape(b, n_p, pl)
            else:
                inv_b_pt = -1.0 / (float(b) * p_true)  # dL / d(probs[i, y_i])
                pv_y = p_vocab[rows, y]
                if not cfg.pointer_only:
                    d_pv_y = inv_b_pt * (1.0 - ptr_gate)  # (B,)
                    d_vlogits = -(d_pv_y * pv_y)[:, None] * p_vocab
                    d_vlogits[rows, y] += d_pv_y * pv_y
                    grads["W_out"] += s_final.T @ d_vlogits
                    grads["b_out"] += d_vlogits.sum(axis=0)
                    ds += d_vlogits @ p["W_out"].T

                    d_gate = inv_b_pt * (p_copy[rows, y] - pv_y)
                    d_gate_raw = np.where(
                        pc["has_any_leaf"], d_gate * ptr_gate * (1.0 - ptr_gate), 0.0,
                    )
                    grads["w_ptr_gate"] += s_final.T @ d_gate_raw
                    grads["b_ptr_gate"][0] += float(d_gate_raw.sum())
                    ds += d_gate_raw[:, None] * p["w_ptr_gate"][None, :]

                dw = ((inv_b_pt * ptr_gate)[:, None] * hit_mask).reshape(b, n_p, pl)

            # Exact 2-level tree pointer backward: w_{p,tau} = a_tree_p * a_local_{p,tau}
            a_tree = pc["a_tree"]  # (B, P)
            a_local = pc["a_local"]  # (B, P, PL)
            inv_sqrt_d = 1.0 / np.sqrt(float(d))

            # Level-1 passage selector backward
            d_a_tree = np.sum(dw * a_local, axis=-1)  # (B, P)
            dot_tree = np.sum(d_a_tree * a_tree, axis=-1, keepdims=True)
            d_tree_scores = np.where(pc["tree_mask"], a_tree * (d_a_tree - dot_tree), 0.0)
            grads["rec_tree"][0] += float(np.sum(-d_tree_scores * p_rec))
            d_q_tree = np.einsum("bp,bpd->bd", d_tree_scores, pc["k_tree"]) * inv_sqrt_d
            d_k_tree = np.einsum("bp,bd->bpd", d_tree_scores, pc["q_tree"]) * inv_sqrt_d
            wk_tp = p["Wq_tree"] if cfg.symmetric_qk else p["Wk_tree_ptr"]
            grads["Wq_tree"] += s_final.T @ d_q_tree
            if cfg.symmetric_qk:
                grads["Wq_tree"] += np.einsum("bpd,bpe->de", c_mat, d_k_tree)
            else:
                grads["Wk_tree_ptr"] += np.einsum("bpd,bpe->de", c_mat, d_k_tree)
            ds += d_q_tree @ p["Wq_tree"].T
            dc_mat += np.einsum("bpd,ed->bpe", d_k_tree, wk_tp)

            # Level-0 within-passage leaf slot selector backward
            d_a_local = dw * a_tree[:, :, None]  # (B, P, PL)
            dot_local = np.sum(d_a_local * a_local, axis=-1, keepdims=True)
            d_leaf_scores = np.where(pc["leaf_mask"], a_local * (d_a_local - dot_local), 0.0)
            d_q_ptr = np.einsum("bpl,bpld->bd", d_leaf_scores, pc["k_leaf"]) * inv_sqrt_d
            d_k_leaf = np.einsum("bpl,bd->bpld", d_leaf_scores, pc["q_ptr"]) * inv_sqrt_d
            grads["Wq_ptr"] += s_final.T @ d_q_ptr
            ds += d_q_ptr @ p["Wq_ptr"].T
            grads["Wk_ptr"] += np.einsum("bpld,bple->de", p_leaf_h, d_k_leaf)
            dp_leaf_h = np.einsum("bpld,ed->bple", d_k_leaf, p["Wk_ptr"])
        else:
            d_vlogits = p_vocab.copy()
            d_vlogits[rows, y] -= 1.0
            d_vlogits /= float(b)
            grads["W_out"] += s_final.T @ d_vlogits
            grads["b_out"] += d_vlogits.sum(axis=0)
            ds += d_vlogits @ p["W_out"].T

        # Backprop through final LayerNorm
        ds, dg_out, db_out = _layernorm_bwd(ds, cache["ln_out_cache"], p["ln_out_g"])
        grads["ln_out_g"] += dg_out
        grads["ln_out_b"] += db_out

        # Backprop through multi-hop Pre-LN read-write loop
        for r in range(cfg.num_hops - 1, -1, -1):
            hc = cache["hop_caches"][r]
            s_norm1 = hc["s_norm1"]
            q_proj = hc["q_proj"]
            k_proj = hc["k_proj"]
            v_proj = hc["v_proj"]
            full_attn = hc["full_attn"]
            attn_p = hc["attn_p"]
            m_flat = hc["m_flat"]
            s_norm2 = hc["s_norm2"]
            ff_h = hc["ff_h"]

            wq = p[f"Wq_{r}"]
            if cfg.symmetric_qk:
                wk = wq
            else:
                wk = p["Wk_tree"] if cfg.shared_tree_kv else p[f"Wk_{r}"]
            wv = p["Wv_tree"] if cfg.shared_tree_kv else p[f"Wv_{r}"]
            wo = p[f"Wo_{r}"]

            # FFN residual branch: s_next = s_mid + ff_out
            grads[f"W2_{r}"] += ff_h.T @ ds
            grads[f"b2_{r}"] += ds.sum(axis=0)
            dff_h = ds @ p[f"W2_{r}"].T
            dff_pre = dff_h * (1.0 - ff_h * ff_h)
            grads[f"W1_{r}"] += s_norm2.T @ dff_pre
            grads[f"b1_{r}"] += dff_pre.sum(axis=0)
            ds_norm2 = dff_pre @ p[f"W1_{r}"].T
            ds_mid_ln, dg2, db2 = _layernorm_bwd(ds_norm2, hc["ln2_cache"], p[f"ln2_g_{r}"])
            grads[f"ln2_g_{r}"] += dg2
            grads[f"ln2_b_{r}"] += db2
            ds_mid = ds + ds_mid_ln

            # Attention residual branch: s_mid = s + u_hop
            grads[f"Wo_{r}"] += m_flat.T @ ds_mid
            grads[f"bo_{r}"] += ds_mid.sum(axis=0)
            dm_heads = (ds_mid @ wo.T).reshape(b, h, dk)

            d_attn_p = np.einsum("bhd,bhpd->bhp", dm_heads, v_proj)
            dv_proj = np.einsum("bhp,bhd->bhpd", attn_p, dm_heads)

            # Softmax over [P passages, 1 null slot] (null slot has V=0 so d_attn_null=0)
            dot = np.sum(d_attn_p * attn_p, axis=-1, keepdims=True)  # (B, H, 1)
            d_scores = attn_p * (d_attn_p - dot)  # (B, H, P)
            d_scores = np.where(hc["active_mask"], d_scores, 0.0)
            d_null = full_attn[:, :, n_p : n_p + 1] * (0.0 - dot)  # (B, H, 1)

            grads[f"null_{r}"] += d_null.sum(axis=(0, 2))
            grads[f"rec_{r}"] += np.sum(-d_scores * p_rec[:, None, :], axis=(0, 2))

            dq_proj = np.einsum("bhp,bhpd->bhd", d_scores, k_proj) * scale
            dk_proj = np.einsum("bhp,bhd->bhpd", d_scores, q_proj) * scale

            dq_flat = dq_proj.reshape(b, d)
            dk_flat = dk_proj.transpose(0, 2, 1, 3).reshape(b, n_p, d)
            dv_flat = dv_proj.transpose(0, 2, 1, 3).reshape(b, n_p, d)

            grads[f"Wq_{r}"] += s_norm1.T @ dq_flat
            if cfg.symmetric_qk:
                grads[f"Wq_{r}"] += np.einsum("bpd,bpe->de", c_mat, dk_flat)
            elif cfg.shared_tree_kv:
                grads["Wk_tree"] += np.einsum("bpd,bpe->de", c_mat, dk_flat)
            else:
                grads[f"Wk_{r}"] += np.einsum("bpd,bpe->de", c_mat, dk_flat)
            if cfg.shared_tree_kv:
                grads["Wv_tree"] += np.einsum("bpd,bpe->de", c_mat, dv_flat)
            else:
                grads[f"Wv_{r}"] += np.einsum("bpd,bpe->de", c_mat, dv_flat)

            dc_mat += np.einsum("bpd,ed->bpe", dk_flat, wk)
            dc_mat += np.einsum("bpd,ed->bpe", dv_flat, wv)
            ds_norm1 = dq_flat @ wq.T
            ds_ln1, dg1, db1 = _layernorm_bwd(ds_norm1, hc["ln1_cache"], p[f"ln1_g_{r}"])
            grads[f"ln1_g_{r}"] += dg1
            grads[f"ln1_b_{r}"] += db1
            ds = ds_mid + ds_ln1

        # Backprop through passage LayerNorm into encoders
        dc_raw, dg_c, db_c = _layernorm_bwd(dc_mat, cache["ln_c_cache"], p["ln_c_g"])
        grads["ln_c_g"] += dg_c
        grads["ln_c_b"] += db_c

        self._encode_segments_bwd(None, None, ds, cache["q_enc_cache"], grads)
        dp_leaf_flat = None if dp_leaf_h is None else dp_leaf_h.reshape(b * n_p, pl, d)
        self._encode_segments_bwd(
            dp_leaf_flat, dc_raw.reshape(b * n_p, d), None, cache["p_enc_cache"], grads,
        )
        return loss, grads

    def _adam_step(
        self, grads: Dict[str, np.ndarray], *, lr_scale: float = 1.0,
    ) -> None:
        cfg = self.config
        self._step += 1
        t = self._step
        b1, b2, eps = 0.9, 0.999, 1e-6
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = float(np.sqrt(total_sq))
        clip_scale = min(1.0, cfg.grad_clip / max(norm, 1e-12))
        lr_t = (cfg.lr * float(lr_scale)) * np.sqrt(1.0 - b2 ** t) / (1.0 - b1 ** t)

        for name, param in self.params.items():
            g = grads[name] * clip_scale
            if cfg.weight_decay > 0.0 and param.ndim >= 2:
                g = g + cfg.weight_decay * param
            m = self._m[name]
            v = self._v[name]
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            param -= lr_t * m / (np.sqrt(v) + eps)

    def fit_examples(
        self,
        examples: Sequence[Tuple[Sequence[Sequence[int]], Sequence[int], int]],
        *,
        epochs: int = 30,
        batch_size: int = 32,
        seed: Optional[int] = None,
        cosine_lr: bool = True,
    ) -> List[float]:
        """Train on causal ``(prior_passages, query_tokens, target_token)`` tuples."""
        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        n = len(examples)
        if n == 0:
            return []
        history: List[float] = []
        for ep in range(epochs):
            if cosine_lr and epochs > 1:
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / float(epochs - 1)))
            else:
                lr_scale = 1.0
            order = rng.permutation(n)
            losses = []
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                sub_ex = [(examples[i][0], examples[i][1]) for i in idx]
                targets = np.array([examples[i][2] for i in idx], dtype=np.int64)
                batch = self._pack_batch(sub_ex)
                _, cache = self._forward_batch(batch)
                loss, grads = self._backward_batch(targets, cache)
                self._adam_step(grads, lr_scale=lr_scale)
                losses.append(loss)
            history.append(float(np.mean(losses)))
        return history

    def predict_examples(
        self,
        examples: Sequence[Tuple[Sequence[Sequence[int]], Sequence[int]]],
        *,
        batch_size: int = 128,
        use_pointer_only: bool = False,
        coarse_k: Optional[int] = None,
    ) -> np.ndarray:
        """Return next-token probability matrix ``(N, V)`` without mutating weights."""
        if not examples:
            return np.zeros((0, self.vocab_size), dtype=np.float64)
        orig_cfg = self.config
        if coarse_k is not None or use_pointer_only:
            from dataclasses import replace
            self.config = replace(
                orig_cfg,
                coarse_k=orig_cfg.coarse_k if coarse_k is None else int(coarse_k),
                pointer_only=True if use_pointer_only else orig_cfg.pointer_only,
            )
        try:
            chunks = []
            for start in range(0, len(examples), batch_size):
                batch = self._pack_batch(examples[start : start + batch_size])
                probs, _ = self._forward_batch(batch)
                chunks.append(probs)
            return np.vstack(chunks)
        finally:
            self.config = orig_cfg

    def build_memory_graph(
        self,
        passages: Sequence[Sequence[int]],
        *,
        episode: int = 0,
    ) -> MemoryGraph:
        """Materialize the learned 2-level compression tree inside ``MemoryGraph``.

        Level-1 ``passage`` nodes store multi-space ``MemoryKeys`` (first hop
        head keys mapped to ``content`` / ``entity`` / ``context`` / ``hidden``)
        and semantic payload vectors; Level-0 ``frame`` leaf nodes attach as
        children storing leaf state vectors and raw token IDs.
        """
        graph = MemoryGraph()
        if not passages:
            return graph
        max_l = max(max(len(seg), 1) for seg in passages)
        p_toks = np.zeros((len(passages), max_l), dtype=np.int64)
        p_lens = np.ones(len(passages), dtype=np.int64)
        for i, seg in enumerate(passages):
            arr = np.asarray(seg, dtype=np.int64).reshape(-1)
            if len(arr) > 0:
                p_toks[i, : len(arr)] = np.clip(arr, 0, self.vocab_size - 1)
                p_lens[i] = len(arr)

        leaf_h, c_raw, _ = self._encode_segments_fwd(p_toks, p_lens)
        c_vec, _ = _layernorm_fwd(c_raw, self.params["ln_c_g"], self.params["ln_c_b"])
        cfg = self.config
        h = cfg.num_heads
        dk = cfg.dim // h
        space_names = ("content", "entity", "context", "hidden")

        step_cursor = 0
        for p_idx, seg in enumerate(passages):
            arr = np.asarray(seg, dtype=np.int64).reshape(-1)
            key_kwargs: Dict[str, np.ndarray] = {"hidden": c_vec[p_idx].copy()}
            if cfg.num_hops > 0:
                if cfg.symmetric_qk:
                    wk0 = self.params["Wq_0"]
                elif cfg.shared_tree_kv:
                    wk0 = self.params["Wk_tree"]
                else:
                    wk0 = self.params["Wk_0"]
                k_heads = (c_vec[p_idx] @ wk0).reshape(h, dk)
                for m in range(min(h, len(space_names))):
                    key_kwargs[space_names[m]] = k_heads[m].copy()
            p_node = graph.add(
                "passage",
                keys=MemoryKeys(**key_kwargs),
                value={"vec": c_vec[p_idx].copy(), "tokens": arr.tolist()},
                context=MemoryContext(episode=episode, step=step_cursor, level=1),
            )
            for t_local in range(len(arr)):
                leaf_key = leaf_h[p_idx, t_local].copy()
                graph.add(
                    "frame",
                    keys=MemoryKeys(hidden=leaf_key),
                    value={"vec": leaf_key, "token": int(arr[t_local])},
                    parent=p_node.id,
                    context=MemoryContext(episode=episode, step=step_cursor, level=0),
                )
                step_cursor += 1
        return graph

    def trace_example(
        self,
        passages: Sequence[Sequence[int]],
        query_tokens: Sequence[int],
    ) -> Dict[str, Any]:
        """Inspect hop-by-hop tree attention, pointer weights, and top predictions."""
        batch = self._pack_batch([(passages, query_tokens)])
        probs, cache = self._forward_batch(batch, record_trace=True)
        hops = []
        n_p = len(passages)
        for r, attn_p in enumerate(cache["hop_traces"]):
            # attn_p shape: (1, H, P_pad)
            per_head = attn_p[0, :, :n_p]
            mean_attn = per_head.mean(axis=0)
            top_p = int(np.argmax(mean_attn)) if n_p > 0 else -1
            hops.append({
                "hop": r + 1,
                "top_passage": top_p,
                "top_weight": float(mean_attn[top_p]) if top_p >= 0 else 0.0,
                "passage_weights": [round(float(x), 4) for x in mean_attn],
                "abstain_mass": round(float(1.0 - mean_attn.sum()), 4),
            })
        ptr_info = None
        if self.config.enable_pointer and cache["ptr_cache"] is not None:
            pc = cache["ptr_cache"]
            flat_attn = pc["leaf_attn_flat"][0]
            flat_toks = pc["flat_leaf_toks"][0]
            best_i = int(np.argmax(flat_attn)) if len(flat_attn) else -1
            a_tree_0 = pc["a_tree"][0, :n_p]
            top_ptr_p = int(np.argmax(a_tree_0)) if n_p > 0 else -1
            ptr_info = {
                "gate": round(float(pc["ptr_gate"][0]), 4),
                "top_passage": top_ptr_p,
                "top_passage_weight": round(float(a_tree_0[top_ptr_p]), 4) if top_ptr_p >= 0 else 0.0,
                "top_leaf_token": int(flat_toks[best_i]) if best_i >= 0 else 0,
                "top_leaf_weight": round(float(flat_attn[best_i]), 4) if best_i >= 0 else 0.0,
            }
        return {
            "probs": probs[0],
            "pred": int(np.argmax(probs[0])),
            "hops": hops,
            "pointer": ptr_info,
        }
