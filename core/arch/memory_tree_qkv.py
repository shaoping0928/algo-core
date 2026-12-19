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
    enable_prev_link: bool = False
    symmetric_qk: bool = False
    shared_tree_kv: bool = False
    enable_pointer: bool = False
    pointer_only: bool = False
    pointer_aux_weight: float = 0.0
    residual_zero_init: bool = False
    max_prior_passages: int = 16
    coarse_k: int = 0  # 0 = attend all prior passages; >0 = top-k coarse tree pruning
    section_size: int = 0  # 0 = 2-level tree; >0 = 3-level Section(level=2)->Passage->Frame
    section_k: int = 0  # 0 = soft section prior; >0 = top-k section pruning at inference
    section_prior: float = 0.5
    chunk_vocab_size: int = 0  # >0 enables strictly causal chunk-augmented embeddings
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
        if type(self.section_size) is not int or self.section_size < 0:
            raise ValueError("section_size must be >= 0")
        if type(self.section_k) is not int or self.section_k < 0:
            raise ValueError("section_k must be >= 0")
        if type(self.chunk_vocab_size) is not int or self.chunk_vocab_size < 0:
            raise ValueError("chunk_vocab_size must be >= 0")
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
        if cfg.chunk_vocab_size > 0:
            p["E_chunk"] = np.zeros((cfg.chunk_vocab_size, d), dtype=np.float64)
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
        if cfg.section_size > 0:
            p["w_sec_sal"] = rng.normal(0.0, s_in, (d,)).astype(np.float64)
            p["W_sec"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["b_sec"] = np.zeros(d, dtype=np.float64)
            p["ln_sec_g"] = np.ones(d, dtype=np.float64)
            p["ln_sec_b"] = np.zeros(d, dtype=np.float64)
        if cfg.enable_prev_link:
            p["W_prev_u"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["b_prev_u"] = np.zeros(d, dtype=np.float64)
            p["W_prev_gc"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["W_prev_gp"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["b_prev_g"] = np.zeros(d, dtype=np.float64)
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

        # Vocabulary readout (optional zero init for residual-over-base stability)
        if cfg.residual_zero_init:
            p["W_out"] = np.zeros((d, v), dtype=np.float64)
        else:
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
        chunk_ids: Optional[np.ndarray] = None,  # (N, L) int64 optional causal chunk IDs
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
        if chunk_ids is not None and cfg.chunk_vocab_size > 0:
            c_idx = np.clip(chunk_ids, 0, cfg.chunk_vocab_size - 1)
            x_emb = x_emb + np.where(c_idx[:, :, None] > 0, p["E_chunk"][c_idx], 0.0)
        else:
            c_idx = None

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
            "chunk_ids": c_idx,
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

        # Scatter gradients back to token, chunk & position embeddings
        flat_toks = tok_ids[mask]
        flat_dx = dx_emb[mask]
        np.add.at(grads["E"], flat_toks, flat_dx)
        c_idx = cache.get("chunk_ids")
        if c_idx is not None and cfg.chunk_vocab_size > 0:
            c_valid = mask & (c_idx > 0)
            if np.any(c_valid):
                np.add.at(grads["E_chunk"], c_idx[c_valid], dx_emb[c_valid])
        pos_grad = (dx_emb * mask[:, :, None]).sum(axis=0)  # (L, d)
        np.add.at(grads["P_pos"], pos_idx, pos_grad)

    def _build_sections_fwd(
        self,
        c_mat: np.ndarray,  # (B, P, d)
        p_mask: np.ndarray,  # (B, P)
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Compress contiguous passages into Level-2 Section nodes ``(B, G, d)``."""
        p = self.params
        m = self.config.section_size
        b, n_p, d = c_mat.shape
        n_g = (n_p + m - 1) // m
        pad = n_g * m - n_p
        if pad > 0:
            c_pad = np.pad(c_mat, ((0, 0), (0, pad), (0, 0)), mode="constant")
            m_pad = np.pad(p_mask, ((0, 0), (0, pad)), mode="constant", constant_values=False)
        else:
            c_pad = c_mat
            m_pad = p_mask
        c_grp = c_pad.reshape(b, n_g, m, d)
        g_mask = m_pad.reshape(b, n_g, m)  # (B, G, M)
        sec_valid = g_mask.any(axis=2)  # (B, G)
        inv_sqrt_cnt = 1.0 / np.sqrt(np.maximum(g_mask.sum(axis=2, keepdims=True).astype(np.float64), 1.0))
        sec_sum = np.sum(c_grp * g_mask[:, :, :, None], axis=2) * inv_sqrt_cnt  # (B, G, d)

        sal_logits = np.einsum("bgmd,d->bgm", c_grp, p["w_sec_sal"])
        sal_logits = np.where(g_mask, sal_logits, -1e9)
        sal_alpha = _softmax(sal_logits, axis=2) * g_mask.astype(np.float64)
        sal_pool = np.einsum("bgm,bgmd->bgd", sal_alpha, c_grp)
        sec_nl = np.tanh(sal_pool @ p["W_sec"] + p["b_sec"])
        sec_raw = np.where(sec_valid[:, :, None], sec_sum + sec_nl, 0.0)
        sec_mat, ln_sec_cache = _layernorm_fwd(sec_raw, p["ln_sec_g"], p["ln_sec_b"])

        cache = {
            "n_p": n_p,
            "n_g": n_g,
            "m": m,
            "c_grp": c_grp,
            "g_mask": g_mask,
            "sec_valid": sec_valid,
            "inv_sqrt_cnt": inv_sqrt_cnt,
            "sal_alpha": sal_alpha,
            "sal_pool": sal_pool,
            "sec_nl": sec_nl,
            "ln_sec_cache": ln_sec_cache,
        }
        return sec_mat, sec_valid, cache

    def _build_sections_bwd(
        self,
        dsec_mat: np.ndarray,  # (B, G, d)
        cache: Dict[str, Any],
        grads: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Backprop from Level-2 Section representations into Level-1 ``c_mat``."""
        p = self.params
        n_p, n_g, m = cache["n_p"], cache["n_g"], cache["m"]
        c_grp = cache["c_grp"]
        g_mask = cache["g_mask"]
        sec_valid = cache["sec_valid"]
        inv_sqrt_cnt = cache["inv_sqrt_cnt"]
        sal_alpha = cache["sal_alpha"]
        sal_pool = cache["sal_pool"]
        sec_nl = cache["sec_nl"]
        b, _, _, d = c_grp.shape

        dsec_raw, dg_s, db_s = _layernorm_bwd(dsec_mat, cache["ln_sec_cache"], p["ln_sec_g"])
        grads["ln_sec_g"] += dg_s
        grads["ln_sec_b"] += db_s
        dsec_raw = np.where(sec_valid[:, :, None], dsec_raw, 0.0)

        # Residual sum branch
        dc_grp = (dsec_raw * inv_sqrt_cnt)[:, :, None, :] * g_mask[:, :, :, None]

        # Salience tanh branch
        dsec_pre = dsec_raw * (1.0 - sec_nl * sec_nl)
        grads["W_sec"] += np.einsum("bgd,bge->de", sal_pool, dsec_pre)
        grads["b_sec"] += dsec_pre.sum(axis=(0, 1))
        dsal_pool = np.einsum("bgd,ed->bge", dsec_pre, p["W_sec"])
        dc_grp += sal_alpha[:, :, :, None] * dsal_pool[:, :, None, :]
        dsal_alpha = np.einsum("bgd,bgmd->bgm", dsal_pool, c_grp)
        dot = np.sum(dsal_alpha * sal_alpha, axis=2, keepdims=True)
        dsal_logits = sal_alpha * (dsal_alpha - dot) * g_mask
        grads["w_sec_sal"] += np.einsum("bgm,bgmd->d", dsal_logits, c_grp)
        dc_grp += dsal_logits[:, :, :, None] * p["w_sec_sal"][None, None, None, :]

        return dc_grp.reshape(b, n_g * m, d)[:, :n_p, :]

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
        p_mask = batch["p_mask"]  # (B, P)
        p_rec = batch["p_recency"]  # (B, P)

        # Optional strictly causal prev_passage adjacency link (ExperienceTree.previous)
        prev_cache: Optional[Dict[str, Any]] = None
        if cfg.enable_prev_link:
            c_prev = np.zeros_like(c_raw)
            has_prev = np.zeros((b, n_p), dtype=bool)
            if n_p > 1:
                c_prev[:, 1:, :] = c_raw[:, :-1, :]
                has_prev[:, 1:] = p_mask[:, :-1] & p_mask[:, 1:]
            u_prev = np.tanh(c_prev @ p["W_prev_u"] + p["b_prev_u"])
            g_prev = _sigmoid(c_raw @ p["W_prev_gc"] + c_prev @ p["W_prev_gp"] + p["b_prev_g"])
            c_linked = np.where(has_prev[:, :, None], c_raw + g_prev * u_prev, c_raw)
            prev_cache = {
                "c_raw": c_raw,
                "c_prev": c_prev,
                "has_prev": has_prev,
                "u_prev": u_prev,
                "g_prev": g_prev,
            }
        else:
            c_linked = c_raw

        c_mat, ln_c_cache = _layernorm_fwd(c_linked, p["ln_c_g"], p["ln_c_b"])

        # Optional Level-2 Section compression (Section -> Passage -> Frame 3-level tree)
        sec_cache: Optional[Dict[str, Any]] = None
        sec_mat: Optional[np.ndarray] = None
        sec_valid: Optional[np.ndarray] = None
        p_to_g: Optional[np.ndarray] = None
        sec_rec: Optional[np.ndarray] = None
        if cfg.section_size > 0:
            sec_mat, sec_valid, sec_cache = self._build_sections_fwd(c_mat, p_mask)
            n_g = sec_cache["n_g"]
            m_sec = cfg.section_size
            p_to_g = np.arange(n_p, dtype=np.int64) // m_sec
            # Section recency = min recency (most recent passage) inside each section
            pad_r = n_g * m_sec - n_p
            r_pad = np.pad(np.where(p_mask, p_rec, 1e9), ((0, 0), (0, pad_r)), constant_values=1e9)
            sec_rec = np.where(sec_valid, r_pad.reshape(b, n_g, m_sec).min(axis=2), 0.0)

        # 2. Encode active query segment
        _, _, q_enc_cache = self._encode_segments_fwd(batch["q_toks"], batch["q_lens"])
        s = q_enc_cache["h_end"].copy()  # (B, d)

        # 3. Multi-hop QKV read-write loop (Pre-LN residual highway + optional 3-level section routing)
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

            # Raw passage scores + causal recency bias
            raw_scores = np.einsum("bhd,bhpd->bhp", q_proj, k_proj) * scale  # (B, H, P)
            scores = raw_scores - rec_w[None, :, None] * p_rec[:, None, :]

            active_mask = np.broadcast_to(p_mask[:, None, :], (b, h, n_p)).copy()
            k_sec_r = None
            if cfg.section_size > 0 and sec_mat is not None and sec_valid is not None and p_to_g is not None and sec_rec is not None:
                n_g = sec_mat.shape[1]
                k_sec_r = (sec_mat @ wk).reshape(b, n_g, h, dk).transpose(0, 2, 1, 3)  # (B, H, G, dk)
                sec_scores = np.einsum("bhd,bhgd->bhg", q_proj, k_sec_r) * scale - rec_w[None, :, None] * sec_rec[:, None, :]
                sec_scores = np.where(sec_valid[:, None, :], sec_scores, -1e9)
                # Optional hard Level-2 tree pruning (always keep most recent valid section!)
                if cfg.section_k > 0 and n_g > cfg.section_k:
                    top_g = np.argpartition(-sec_scores, cfg.section_k - 1, axis=-1)[..., : cfg.section_k]
                    keep_g = np.zeros((b, h, n_g), dtype=bool)
                    b_ix = np.arange(b)[:, None, None]
                    h_ix = np.arange(h)[None, :, None]
                    keep_g[b_ix, h_ix, top_g] = True
                    # Always keep the latest valid section per example
                    last_g = np.maximum(sec_valid.sum(axis=1) - 1, 0)
                    keep_g[np.arange(b), :, last_g] = True
                    active_mask = active_mask & keep_g[:, :, p_to_g]
                scores = scores + float(cfg.section_prior) * sec_scores[:, :, p_to_g]

            scores = np.where(active_mask, scores, -1e9)

            # Optional coarse_k passage pruning per hop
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
                "k_sec_r": k_sec_r,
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
            "prev_cache": prev_cache,
            "sec_mat": sec_mat,
            "sec_rec": sec_rec,
            "sec_cache": sec_cache,
            "p_to_g": p_to_g,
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
        sec_mat = cache.get("sec_mat")
        dsec_mat = None if sec_mat is None else np.zeros_like(sec_mat)
        p_to_g = cache.get("p_to_g")
        sec_rec = cache.get("sec_rec")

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

            # Level-2 Section prior backward
            k_sec_r = hc.get("k_sec_r")
            if k_sec_r is not None and sec_mat is not None and dsec_mat is not None and p_to_g is not None and sec_rec is not None:
                n_g = sec_mat.shape[1]
                d_sec_scores = np.zeros((b, h, n_g), dtype=np.float64)
                np.add.at(d_sec_scores, (slice(None), slice(None), p_to_g), float(cfg.section_prior) * d_scores)
                grads[f"rec_{r}"] += np.sum(-d_sec_scores * sec_rec[:, None, :], axis=(0, 2))
                dq_proj += np.einsum("bhg,bhgd->bhd", d_sec_scores, k_sec_r) * scale
                dk_sec_proj = np.einsum("bhg,bhd->bhgd", d_sec_scores, q_proj) * scale
                dk_sec_flat = dk_sec_proj.transpose(0, 2, 1, 3).reshape(b, n_g, d)
                if cfg.symmetric_qk:
                    grads[f"Wq_{r}"] += np.einsum("bgd,bge->de", sec_mat, dk_sec_flat)
                elif cfg.shared_tree_kv:
                    grads["Wk_tree"] += np.einsum("bgd,bge->de", sec_mat, dk_sec_flat)
                else:
                    grads[f"Wk_{r}"] += np.einsum("bgd,bge->de", sec_mat, dk_sec_flat)
                dsec_mat += np.einsum("bgd,ed->bge", dk_sec_flat, wk)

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

        # Backprop from Level-2 sections into Level-1 c_mat
        if dsec_mat is not None and cache.get("sec_cache") is not None:
            dc_mat += self._build_sections_bwd(dsec_mat, cache["sec_cache"], grads)

        # Backprop through passage LayerNorm & optional prev_passage adjacency link
        dc_linked, dg_c, db_c = _layernorm_bwd(dc_mat, cache["ln_c_cache"], p["ln_c_g"])
        grads["ln_c_g"] += dg_c
        grads["ln_c_b"] += db_c

        if cfg.enable_prev_link and cache["prev_cache"] is not None:
            pvc = cache["prev_cache"]
            hp_m = pvc["has_prev"][:, :, None]  # (B, P, 1)
            dc_act = np.where(hp_m, dc_linked, 0.0)
            u_prev = pvc["u_prev"]
            g_prev = pvc["g_prev"]
            du_prev = dc_act * g_prev
            dg_prev = dc_act * u_prev
            da_prev = du_prev * (1.0 - u_prev * u_prev)
            dz_prev = dg_prev * g_prev * (1.0 - g_prev)

            grads["W_prev_u"] += np.einsum("bpd,bpe->de", pvc["c_prev"], da_prev)
            grads["b_prev_u"] += da_prev.sum(axis=(0, 1))
            grads["W_prev_gc"] += np.einsum("bpd,bpe->de", pvc["c_raw"], dz_prev)
            grads["W_prev_gp"] += np.einsum("bpd,bpe->de", pvc["c_prev"], dz_prev)
            grads["b_prev_g"] += dz_prev.sum(axis=(0, 1))

            dc_raw = dc_linked + np.einsum("bpd,ed->bpe", dz_prev, p["W_prev_gc"])
            dc_prev = (
                np.einsum("bpd,ed->bpe", da_prev, p["W_prev_u"])
                + np.einsum("bpd,ed->bpe", dz_prev, p["W_prev_gp"])
            )
            if n_p > 1:
                dc_raw[:, :-1, :] += dc_prev[:, 1:, :]
        else:
            dc_raw = dc_linked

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
        section_k: Optional[int] = None,
    ) -> np.ndarray:
        """Return next-token probability matrix ``(N, V)`` without mutating weights."""
        if not examples:
            return np.zeros((0, self.vocab_size), dtype=np.float64)
        orig_cfg = self.config
        if coarse_k is not None or section_k is not None or use_pointer_only:
            from dataclasses import replace
            self.config = replace(
                orig_cfg,
                coarse_k=orig_cfg.coarse_k if coarse_k is None else int(coarse_k),
                section_k=orig_cfg.section_k if section_k is None else int(section_k),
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
        if self.config.enable_prev_link and len(passages) > 1:
            p_p = self.params
            c_prev = np.zeros_like(c_raw)
            c_prev[1:] = c_raw[:-1]
            u_prev = np.tanh(c_prev @ p_p["W_prev_u"] + p_p["b_prev_u"])
            g_prev = _sigmoid(c_raw @ p_p["W_prev_gc"] + c_prev @ p_p["W_prev_gp"] + p_p["b_prev_g"])
            c_linked = c_raw.copy()
            c_linked[1:] = c_raw[1:] + g_prev[1:] * u_prev[1:]
        else:
            c_linked = c_raw
        c_vec, _ = _layernorm_fwd(c_linked, self.params["ln_c_g"], self.params["ln_c_b"])
        cfg = self.config
        h = cfg.num_heads
        dk = cfg.dim // h
        space_names = ("content", "entity", "context", "hidden")

        step_cursor = 0
        # Optional Level-2 section nodes (Section -> Passage -> Frame 3-level tree)
        sec_node_ids: List[Optional[int]] = []
        if cfg.section_size > 0:
            sec_mat_g, _, _ = self._build_sections_fwd(
                c_vec[None, :, :], np.ones((1, len(passages)), dtype=bool),
            )
            wk0_s = None
            if cfg.num_hops > 0:
                if cfg.symmetric_qk:
                    wk0_s = self.params["Wq_0"]
                elif cfg.shared_tree_kv:
                    wk0_s = self.params["Wk_tree"]
                else:
                    wk0_s = self.params["Wk_0"]
            for g_idx in range(sec_mat_g.shape[1]):
                sv = sec_mat_g[0, g_idx]
                s_keys: Dict[str, np.ndarray] = {"hidden": sv.copy()}
                if wk0_s is not None:
                    k_h = (sv @ wk0_s).reshape(h, dk)
                    for m_i in range(min(h, len(space_names))):
                        s_keys[space_names[m_i]] = k_h[m_i].copy()
                s_node = graph.add(
                    "section",
                    keys=MemoryKeys(**s_keys),
                    value={"vec": sv.copy(), "section_index": g_idx},
                    context=MemoryContext(episode=episode, step=g_idx * cfg.section_size, level=2),
                )
                sec_node_ids.append(s_node.id)

        prev_p_node_id: Optional[int] = None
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
            links = [("previous", prev_p_node_id)] if (cfg.enable_prev_link and prev_p_node_id is not None) else []
            parent_sec = sec_node_ids[p_idx // cfg.section_size] if cfg.section_size > 0 else None
            p_node = graph.add(
                "passage",
                keys=MemoryKeys(**key_kwargs),
                value={"vec": c_vec[p_idx].copy(), "tokens": arr.tolist()},
                parent=parent_sec,
                context=MemoryContext(episode=episode, step=step_cursor, level=1),
                links=links,
            )
            prev_p_node_id = p_node.id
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

    # ---------------- Document-level Shared KV-Cache (P0-2 & P0-3) ----------------

    def _prepare_document(
        self,
        doc_tokens: Sequence[int],
        base_logits: Optional[np.ndarray] = None,
        chunk_ids: Optional[Sequence[int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Segment one document once for shared-KV multi-hop causal rollout."""
        cfg = self.config
        arr = np.asarray(doc_tokens, dtype=np.int64).reshape(-1)
        t_len = len(arr)
        if t_len < 2:
            return None
        c_arr = None if chunk_ids is None else np.asarray(chunk_ids, dtype=np.int64).reshape(-1)
        if c_arr is not None and len(c_arr) != t_len:
            raise ValueError("chunk_ids length must match doc_tokens length")
        raw_segs = segment_token_stream(
            arr, boundary_ids=cfg.boundary_ids, chunk_size=cfg.chunk_size,
        )
        segs: List[np.ndarray] = []
        for s in raw_segs:
            for st in range(0, len(s), cfg.max_segment_len):
                segs.append(s[st : st + cfg.max_segment_len])
        n_s = len(segs)
        if n_s == 0:
            return None
        max_l = max(len(s) for s in segs)
        seg_toks = np.zeros((n_s, max_l), dtype=np.int64)
        seg_chunks = np.zeros((n_s, max_l), dtype=np.int64) if c_arr is not None else None
        seg_lens = np.zeros(n_s, dtype=np.int64)

        q_seg: List[int] = []
        q_loc: List[int] = []
        q_pos: List[int] = []
        q_tgt: List[int] = []
        pos = 0
        for p_idx, s in enumerate(segs):
            slen = len(s)
            seg_toks[p_idx, :slen] = np.clip(s, 0, self.vocab_size - 1)
            if seg_chunks is not None and c_arr is not None:
                seg_chunks[p_idx, :slen] = c_arr[pos : pos + slen]
            seg_lens[p_idx] = slen
            for loc in range(slen):
                g_t = pos + loc
                if g_t < t_len - 1:
                    nxt = int(arr[g_t + 1])
                    if 0 < nxt < self.vocab_size:
                        q_seg.append(p_idx)
                        q_loc.append(loc)
                        q_pos.append(g_t)
                        q_tgt.append(nxt)
            pos += slen

        if not q_pos:
            return None
        q_seg_arr = np.asarray(q_seg, dtype=np.int64)
        q_loc_arr = np.asarray(q_loc, dtype=np.int64)
        q_pos_arr = np.asarray(q_pos, dtype=np.int64)
        q_tgt_arr = np.asarray(q_tgt, dtype=np.int64)
        diff = q_seg_arr[:, None] - np.arange(n_s, dtype=np.int64)[None, :]
        causal_mask = (diff > 0) & (diff <= cfg.max_prior_passages)
        rec_mat = np.where(causal_mask, np.log(1.0 + np.maximum(diff, 0.0)), 0.0)

        b_slice = None
        if base_logits is not None:
            b_arr = np.asarray(base_logits, dtype=np.float64)
            b_slice = b_arr[q_pos_arr]

        return {
            "S": n_s,
            "L": max_l,
            "N": len(q_pos_arr),
            "seg_toks": seg_toks,
            "seg_chunks": seg_chunks,
            "seg_lens": seg_lens,
            "q_seg": q_seg_arr,
            "q_loc": q_loc_arr,
            "q_pos": q_pos_arr,
            "q_tgt": q_tgt_arr,
            "causal_mask": causal_mask,
            "rec_mat": rec_mat,
            "base_logits": b_slice,
        }

    def _forward_document(
        self, doc: Dict[str, Any],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Single-encode shared-KV forward pass over all valid positions of one document."""
        p = self.params
        cfg = self.config
        n_s, max_l, n_q = doc["S"], doc["L"], doc["N"]
        d = cfg.dim
        h = cfg.num_heads
        dk = d // h
        scale = 1.0 / np.sqrt(float(dk))

        # 1. Encode all S segments ONCE!
        h_all, c_raw, seg_enc_cache = self._encode_segments_fwd(
            doc["seg_toks"], doc["seg_lens"], chunk_ids=doc.get("seg_chunks"),
        )

        prev_cache: Optional[Dict[str, Any]] = None
        if cfg.enable_prev_link:
            c_prev = np.zeros_like(c_raw)
            has_prev = np.zeros(n_s, dtype=bool)
            if n_s > 1:
                c_prev[1:] = c_raw[:-1]
                has_prev[1:] = True
            u_prev = np.tanh(c_prev @ p["W_prev_u"] + p["b_prev_u"])
            g_prev = _sigmoid(c_raw @ p["W_prev_gc"] + c_prev @ p["W_prev_gp"] + p["b_prev_g"])
            c_linked = np.where(has_prev[:, None], c_raw + g_prev * u_prev, c_raw)
            prev_cache = {
                "c_raw": c_raw,
                "c_prev": c_prev,
                "has_prev": has_prev,
                "u_prev": u_prev,
                "g_prev": g_prev,
            }
        else:
            c_linked = c_raw

        c_mat, ln_c_cache = _layernorm_fwd(c_linked, p["ln_c_g"], p["ln_c_b"])  # (S, d)

        # 2. Gather strictly causal local states for all N query positions
        s = h_all[doc["q_seg"], doc["q_loc"]].copy()  # (N, d)
        causal_mask = doc["causal_mask"]  # (N, S)
        rec_mat = doc["rec_mat"]  # (N, S)

        # 3. Multi-hop shared-KV attention over c_mat (precomputed ONCE per hop!)
        hop_caches: List[Dict[str, Any]] = []
        for r in range(cfg.num_hops):
            wq = p[f"Wq_{r}"]
            if cfg.symmetric_qk:
                wk = wq
            else:
                wk = p["Wk_tree"] if cfg.shared_tree_kv else p[f"Wk_{r}"]
            wv = p["Wv_tree"] if cfg.shared_tree_kv else p[f"Wv_{r}"]
            wo = p[f"Wo_{r}"]
            bo = p[f"bo_{r}"]
            rec_w = p[f"rec_{r}"]
            null_b = p[f"null_{r}"]

            s_norm1, ln1_cache = _layernorm_fwd(s, p[f"ln1_g_{r}"], p[f"ln1_b_{r}"])
            q_proj = (s_norm1 @ wq).reshape(n_q, h, dk)  # (N, H, dk)
            k_all = (c_mat @ wk).reshape(n_s, h, dk).transpose(1, 0, 2)  # (H, S, dk)
            v_all = (c_mat @ wv).reshape(n_s, h, dk).transpose(1, 0, 2)  # (H, S, dk)

            raw_scores = np.einsum("nhd,hsd->nhs", q_proj, k_all) * scale  # (N, H, S)
            scores = raw_scores - rec_w[None, :, None] * rec_mat[:, None, :]
            active_mask = np.broadcast_to(causal_mask[:, None, :], (n_q, h, n_s)).copy()
            scores = np.where(active_mask, scores, -1e9)

            if cfg.coarse_k > 0 and n_s > cfg.coarse_k:
                topk_idx = np.argpartition(-scores, cfg.coarse_k - 1, axis=-1)[..., : cfg.coarse_k]
                pruned = np.zeros((n_q, h, n_s), dtype=bool)
                n_ix = np.arange(n_q)[:, None, None]
                h_ix = np.arange(h)[None, :, None]
                pruned[n_ix, h_ix, topk_idx] = True
                active_mask = active_mask & pruned
                scores = np.where(active_mask, scores, -1e9)

            null_col = np.broadcast_to(null_b[None, :, None], (n_q, h, 1))
            full_logits = np.concatenate([scores, null_col], axis=-1)  # (N, H, S+1)
            full_attn = _softmax(full_logits, axis=-1)
            attn_p = full_attn[:, :, :n_s]  # (N, H, S)

            m_heads = np.einsum("nhs,hsd->nhd", attn_p, v_all)  # (N, H, dk)
            m_flat = m_heads.reshape(n_q, d)
            u_hop = m_flat @ wo + bo

            s_mid = s + u_hop
            s_norm2, ln2_cache = _layernorm_fwd(s_mid, p[f"ln2_g_{r}"], p[f"ln2_b_{r}"])
            ff_h = np.tanh(s_norm2 @ p[f"W1_{r}"] + p[f"b1_{r}"])
            ff_out = ff_h @ p[f"W2_{r}"] + p[f"b2_{r}"]
            s_next = s_mid + ff_out

            hop_caches.append({
                "s_norm1": s_norm1,
                "q_proj": q_proj,
                "k_all": k_all,
                "v_all": v_all,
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

        # 4. Final readout (optional residual over frozen base_logits!)
        s_out, ln_out_cache = _layernorm_fwd(s, p["ln_out_g"], p["ln_out_b"])
        tree_logits = s_out @ p["W_out"] + p["b_out"]
        total_logits = tree_logits if doc["base_logits"] is None else (doc["base_logits"] + tree_logits)
        p_vocab = _softmax(total_logits, axis=-1)

        ptr_cache: Optional[Dict[str, Any]] = None
        if cfg.enable_pointer:
            inv_sqrt_d = 1.0 / np.sqrt(float(d))
            wk_tp = p["Wq_tree"] if cfg.symmetric_qk else p["Wk_tree_ptr"]
            q_tree = s_out @ p["Wq_tree"]  # (N, d)
            k_tree = c_mat @ wk_tp  # (S, d)
            tree_scores = (q_tree @ k_tree.T) * inv_sqrt_d - p["rec_tree"][0] * rec_mat
            tree_mask = causal_mask.copy()
            if cfg.coarse_k > 0 and n_s > cfg.coarse_k:
                topk_p = np.argpartition(-np.where(tree_mask, tree_scores, -1e9), cfg.coarse_k - 1, axis=-1)[:, : cfg.coarse_k]
                pruned_p = np.zeros((n_q, n_s), dtype=bool)
                pruned_p[np.arange(n_q)[:, None], topk_p] = True
                tree_mask = tree_mask & pruned_p
            has_any_p = tree_mask.any(axis=-1)
            a_tree = _softmax(np.where(tree_mask, tree_scores, -1e9), axis=-1) * tree_mask.astype(np.float64)

            seg_tok_mask = np.arange(max_l)[None, :] < doc["seg_lens"][:, None]  # (S, L)
            leaf_mask = tree_mask[:, :, None] & seg_tok_mask[None, :, :]  # (N, S, L)
            q_ptr = s_out @ p["Wq_ptr"]  # (N, d)
            k_leaf = h_all @ p["Wk_ptr"]  # (S, L, d)
            leaf_scores = np.einsum("nd,sld->nsl", q_ptr, k_leaf) * inv_sqrt_d
            a_local = _softmax(np.where(leaf_mask, leaf_scores, -1e9), axis=-1) * leaf_mask.astype(np.float64)

            joint_w = a_tree[:, :, None] * a_local  # (N, S, L)
            joint_flat = joint_w.reshape(n_q, n_s * max_l)

            gate_raw = s_out @ p["w_ptr_gate"] + p["b_ptr_gate"][0]
            if cfg.pointer_only:
                ptr_gate = np.where(has_any_p, 1.0, 0.0)
            else:
                ptr_gate = np.where(has_any_p, _sigmoid(gate_raw), 0.0)

            p_copy = np.zeros((n_q, self.vocab_size), dtype=np.float64)
            flat_toks = doc["seg_toks"].reshape(n_s * max_l)
            row_idx = np.broadcast_to(np.arange(n_q)[:, None], (n_q, n_s * max_l))
            col_idx = np.broadcast_to(flat_toks[None, :], (n_q, n_s * max_l))
            np.add.at(p_copy, (row_idx, col_idx), joint_flat)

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
                "ptr_gate": ptr_gate,
                "has_any_leaf": has_any_p,
                "p_copy": p_copy,
                "flat_toks": flat_toks,
            }
        else:
            probs = p_vocab

        cache = {
            "doc": doc,
            "seg_enc_cache": seg_enc_cache,
            "h_all": h_all,
            "c_mat": c_mat,
            "ln_c_cache": ln_c_cache,
            "prev_cache": prev_cache,
            "hop_caches": hop_caches,
            "s_final": s_out,
            "ln_out_cache": ln_out_cache,
            "p_vocab": p_vocab,
            "probs": probs,
            "ptr_cache": ptr_cache,
        }
        return probs, cache

    def _backward_document(
        self, cache: Dict[str, Any],
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        p = self.params
        cfg = self.config
        doc = cache["doc"]
        n_s, max_l, n_q = doc["S"], doc["L"], doc["N"]
        d = cfg.dim
        h = cfg.num_heads
        dk = d // h
        scale = 1.0 / np.sqrt(float(dk))

        grads = {name: np.zeros_like(arr) for name, arr in p.items()}
        probs = cache["probs"]
        p_vocab = cache["p_vocab"]
        s_final = cache["s_final"]
        c_mat = cache["c_mat"]
        h_all = cache["h_all"]
        rec_mat = doc["rec_mat"]

        rows = np.arange(n_q)
        y = doc["q_tgt"]
        p_true = np.maximum(probs[rows, y], 1e-12)
        loss = float(-np.mean(np.log(p_true)))

        ds = np.zeros_like(s_final)
        dc_mat = np.zeros_like(c_mat)  # (S, d)
        dh_all_ext = np.zeros_like(h_all)  # (S, L, d)

        if cfg.enable_pointer and cache["ptr_cache"] is not None:
            pc = cache["ptr_cache"]
            ptr_gate = pc["ptr_gate"]
            p_copy = pc["p_copy"]
            flat_toks = pc["flat_toks"]  # (S*L,)
            hit_mask = (flat_toks[None, :] == y[:, None]).astype(np.float64)  # (N, S*L)

            if cfg.pointer_aux_weight > 0.0 and not cfg.pointer_only:
                p_v_true = np.maximum(p_vocab[rows, y], 1e-12)
                has_hit = (hit_mask.sum(axis=-1) > 0) & pc["has_any_leaf"]
                p_c_true = np.maximum(p_copy[rows, y], 1e-12)
                l_vocab = float(-np.mean(np.log(p_v_true)))
                l_copy = float(-np.mean(np.where(has_hit, np.log(p_c_true), 0.0)))
                loss = l_vocab + float(cfg.pointer_aux_weight) * l_copy

                d_vlogits = p_vocab.copy()
                d_vlogits[rows, y] -= 1.0
                d_vlogits /= float(n_q)
                grads["W_out"] += s_final.T @ d_vlogits
                grads["b_out"] += d_vlogits.sum(axis=0)
                ds += d_vlogits @ p["W_out"].T

                coeff = np.where(has_hit, -float(cfg.pointer_aux_weight) / (float(n_q) * p_c_true), 0.0)
                dw = (coeff[:, None] * hit_mask).reshape(n_q, n_s, max_l)
            else:
                inv_n_pt = -1.0 / (float(n_q) * p_true)
                pv_y = p_vocab[rows, y]
                if not cfg.pointer_only:
                    d_pv_y = inv_n_pt * (1.0 - ptr_gate)
                    d_vlogits = -(d_pv_y * pv_y)[:, None] * p_vocab
                    d_vlogits[rows, y] += d_pv_y * pv_y
                    grads["W_out"] += s_final.T @ d_vlogits
                    grads["b_out"] += d_vlogits.sum(axis=0)
                    ds += d_vlogits @ p["W_out"].T

                    d_gate = inv_n_pt * (p_copy[rows, y] - pv_y)
                    d_gate_raw = np.where(
                        pc["has_any_leaf"], d_gate * ptr_gate * (1.0 - ptr_gate), 0.0,
                    )
                    grads["w_ptr_gate"] += s_final.T @ d_gate_raw
                    grads["b_ptr_gate"][0] += float(d_gate_raw.sum())
                    ds += d_gate_raw[:, None] * p["w_ptr_gate"][None, :]

                dw = ((inv_n_pt * ptr_gate)[:, None] * hit_mask).reshape(n_q, n_s, max_l)

            a_tree = pc["a_tree"]
            a_local = pc["a_local"]
            inv_sqrt_d = 1.0 / np.sqrt(float(d))

            d_a_tree = np.sum(dw * a_local, axis=-1)
            dot_tree = np.sum(d_a_tree * a_tree, axis=-1, keepdims=True)
            d_tree_scores = np.where(pc["tree_mask"], a_tree * (d_a_tree - dot_tree), 0.0)
            grads["rec_tree"][0] += float(np.sum(-d_tree_scores * rec_mat))
            d_q_tree = (d_tree_scores @ pc["k_tree"]) * inv_sqrt_d  # (N, d)
            d_k_tree = (d_tree_scores.T @ pc["q_tree"]) * inv_sqrt_d  # (S, d)
            wk_tp = p["Wq_tree"] if cfg.symmetric_qk else p["Wk_tree_ptr"]
            grads["Wq_tree"] += s_final.T @ d_q_tree
            if cfg.symmetric_qk:
                grads["Wq_tree"] += c_mat.T @ d_k_tree
            else:
                grads["Wk_tree_ptr"] += c_mat.T @ d_k_tree
            ds += d_q_tree @ p["Wq_tree"].T
            dc_mat += d_k_tree @ wk_tp.T

            d_a_local = dw * a_tree[:, :, None]
            dot_local = np.sum(d_a_local * a_local, axis=-1, keepdims=True)
            d_leaf_scores = np.where(pc["leaf_mask"], a_local * (d_a_local - dot_local), 0.0)
            d_q_ptr = np.einsum("nsl,sld->nd", d_leaf_scores, pc["k_leaf"]) * inv_sqrt_d
            d_k_leaf = np.einsum("nsl,nd->sld", d_leaf_scores, pc["q_ptr"]) * inv_sqrt_d
            grads["Wq_ptr"] += s_final.T @ d_q_ptr
            ds += d_q_ptr @ p["Wq_ptr"].T
            grads["Wk_ptr"] += np.einsum("sld,sle->de", h_all, d_k_leaf)
            dh_all_ext += np.einsum("sld,ed->sle", d_k_leaf, p["Wk_ptr"])
        else:
            d_vlogits = p_vocab.copy()
            d_vlogits[rows, y] -= 1.0
            d_vlogits /= float(n_q)
            grads["W_out"] += s_final.T @ d_vlogits
            grads["b_out"] += d_vlogits.sum(axis=0)
            ds += d_vlogits @ p["W_out"].T

        ds, dg_out, db_out = _layernorm_bwd(ds, cache["ln_out_cache"], p["ln_out_g"])
        grads["ln_out_g"] += dg_out
        grads["ln_out_b"] += db_out

        # Multi-hop shared-KV backward
        for r in range(cfg.num_hops - 1, -1, -1):
            hc = cache["hop_caches"][r]
            s_norm1 = hc["s_norm1"]
            q_proj = hc["q_proj"]
            k_all = hc["k_all"]
            v_all = hc["v_all"]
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

            grads[f"Wo_{r}"] += m_flat.T @ ds_mid
            grads[f"bo_{r}"] += ds_mid.sum(axis=0)
            dm_heads = (ds_mid @ wo.T).reshape(n_q, h, dk)

            d_attn_p = np.einsum("nhd,hsd->nhs", dm_heads, v_all)
            dv_all = np.einsum("nhs,nhd->hsd", attn_p, dm_heads)

            dot = np.sum(d_attn_p * attn_p, axis=-1, keepdims=True)
            d_scores = np.where(hc["active_mask"], attn_p * (d_attn_p - dot), 0.0)
            d_null = full_attn[:, :, n_s : n_s + 1] * (0.0 - dot)

            grads[f"null_{r}"] += d_null.sum(axis=(0, 2))
            grads[f"rec_{r}"] += np.sum(-d_scores * rec_mat[:, None, :], axis=(0, 2))

            dq_proj = np.einsum("nhs,hsd->nhd", d_scores, k_all) * scale
            dk_all = np.einsum("nhs,nhd->hsd", d_scores, q_proj) * scale

            dq_flat = dq_proj.reshape(n_q, d)
            dk_flat = dk_all.transpose(1, 0, 2).reshape(n_s, d)
            dv_flat = dv_all.transpose(1, 0, 2).reshape(n_s, d)

            grads[f"Wq_{r}"] += s_norm1.T @ dq_flat
            if cfg.symmetric_qk:
                grads[f"Wq_{r}"] += c_mat.T @ dk_flat
            elif cfg.shared_tree_kv:
                grads["Wk_tree"] += c_mat.T @ dk_flat
            else:
                grads[f"Wk_{r}"] += c_mat.T @ dk_flat
            if cfg.shared_tree_kv:
                grads["Wv_tree"] += c_mat.T @ dv_flat
            else:
                grads[f"Wv_{r}"] += c_mat.T @ dv_flat

            dc_mat += dk_flat @ wk.T + dv_flat @ wv.T
            ds_norm1 = dq_flat @ wq.T
            ds_ln1, dg1, db1 = _layernorm_bwd(ds_norm1, hc["ln1_cache"], p[f"ln1_g_{r}"])
            grads[f"ln1_g_{r}"] += dg1
            grads[f"ln1_b_{r}"] += db1
            ds = ds_mid + ds_ln1

        # Backprop through passage LayerNorm & optional prev_passage link
        dc_linked, dg_c, db_c = _layernorm_bwd(dc_mat, cache["ln_c_cache"], p["ln_c_g"])
        grads["ln_c_g"] += dg_c
        grads["ln_c_b"] += db_c

        if cfg.enable_prev_link and cache["prev_cache"] is not None:
            pvc = cache["prev_cache"]
            dc_act = np.where(pvc["has_prev"][:, None], dc_linked, 0.0)
            u_prev = pvc["u_prev"]
            g_prev = pvc["g_prev"]
            du_prev = dc_act * g_prev
            dg_prev = dc_act * u_prev
            da_prev = du_prev * (1.0 - u_prev * u_prev)
            dz_prev = dg_prev * g_prev * (1.0 - g_prev)

            grads["W_prev_u"] += pvc["c_prev"].T @ da_prev
            grads["b_prev_u"] += da_prev.sum(axis=0)
            grads["W_prev_gc"] += pvc["c_raw"].T @ dz_prev
            grads["W_prev_gp"] += pvc["c_prev"].T @ dz_prev
            grads["b_prev_g"] += dz_prev.sum(axis=0)

            dc_raw = dc_linked + dz_prev @ p["W_prev_gc"].T
            dc_prev = da_prev @ p["W_prev_u"].T + dz_prev @ p["W_prev_gp"].T
            if n_s > 1:
                dc_raw[:-1] += dc_prev[1:]
        else:
            dc_raw = dc_linked

        # Scatter query initial-state gradients back into shared leaf encoder h_all!
        np.add.at(dh_all_ext, (doc["q_seg"], doc["q_loc"]), ds)
        self._encode_segments_bwd(dh_all_ext, dc_raw, None, cache["seg_enc_cache"], grads)
        return loss, grads

    def fit_documents(
        self,
        docs: Sequence[Sequence[int]],
        *,
        base_logits_list: Optional[Sequence[np.ndarray]] = None,
        chunk_ids_list: Optional[Sequence[Sequence[int]]] = None,
        epochs: int = 8,
        docs_per_step: int = 8,
        seed: Optional[int] = None,
        cosine_lr: bool = True,
    ) -> List[float]:
        """Train directly on full documents via shared-KV encoding (10x-30x faster)."""
        prepared = []
        for i, d_toks in enumerate(docs):
            b_log = None if base_logits_list is None else base_logits_list[i]
            c_ids = None if chunk_ids_list is None else chunk_ids_list[i]
            item = self._prepare_document(d_toks, base_logits=b_log, chunk_ids=c_ids)
            if item is not None:
                prepared.append(item)
        if not prepared:
            return []
        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        history: List[float] = []
        step_size = max(int(docs_per_step), 1)
        for ep in range(epochs):
            if cosine_lr and epochs > 1:
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / float(epochs - 1)))
            else:
                lr_scale = 1.0
            order = rng.permutation(len(prepared))
            ep_losses = []
            for start in range(0, len(order), step_size):
                batch_idx = order[start : start + step_size]
                acc_grads = {name: np.zeros_like(arr) for name, arr in self.params.items()}
                tot_toks = 0
                tot_loss = 0.0
                for bi in batch_idx:
                    doc = prepared[int(bi)]
                    _, cache = self._forward_document(doc)
                    loss_d, g_d = self._backward_document(cache)
                    w_n = float(doc["N"])
                    tot_toks += doc["N"]
                    tot_loss += loss_d * w_n
                    for k in acc_grads:
                        acc_grads[k] += g_d[k] * w_n
                if tot_toks > 0:
                    inv_t = 1.0 / float(tot_toks)
                    for k in acc_grads:
                        acc_grads[k] *= inv_t
                    self._adam_step(acc_grads, lr_scale=lr_scale)
                    ep_losses.append(tot_loss * inv_t)
            if ep_losses:
                history.append(float(np.mean(ep_losses)))
        return history

    def predict_document_probs(
        self,
        doc_tokens: Sequence[int],
        *,
        base_logits: Optional[np.ndarray] = None,
        chunk_ids: Optional[Sequence[int]] = None,
        coarse_k: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(probs[N, V], q_pos[N])`` over all valid causal positions in one document."""
        doc = self._prepare_document(doc_tokens, base_logits=base_logits, chunk_ids=chunk_ids)
        if doc is None:
            return np.zeros((0, self.vocab_size), dtype=np.float64), np.zeros(0, dtype=np.int64)
        orig_cfg = self.config
        if coarse_k is not None:
            from dataclasses import replace
            self.config = replace(orig_cfg, coarse_k=int(coarse_k))
        try:
            probs, _ = self._forward_document(doc)
            return probs, doc["q_pos"]
        finally:
            self.config = orig_cfg
