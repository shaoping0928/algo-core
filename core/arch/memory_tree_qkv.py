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

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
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
    dt = x.dtype
    mean = x.mean(axis=-1, keepdims=True)
    diff = x - mean
    var = (diff * diff).mean(axis=-1, keepdims=True)
    inv_std = (np.asarray(1.0, dtype=dt) / np.sqrt(var + np.asarray(eps, dtype=dt))).astype(dt, copy=False)
    x_hat = diff * inv_std
    out = x_hat * gamma + beta
    return out, (x_hat, inv_std)


def _layernorm_bwd(
    dout: np.ndarray,
    cache: Tuple[np.ndarray, np.ndarray],
    gamma: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std = cache
    dt = x_hat.dtype
    axes = tuple(range(dout.ndim - 1))
    dgamma = np.sum(dout * x_hat, axis=axes).astype(dt, copy=False)
    dbeta = np.sum(dout, axis=axes).astype(dt, copy=False)
    dx_hat = dout * gamma
    d = np.asarray(x_hat.shape[-1], dtype=dt)
    dx = (inv_std / d) * (
        d * dx_hat
        - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    )
    return dx.astype(dt, copy=False), dgamma, dbeta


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
    enable_local_attn: bool = False  # unified within-passage causal leaves + cross-passage tree
    include_prev_leaves: bool = False  # also include immediately prior passage's leaves in local QKV (no boundary amnesia)
    deep_local_layers: bool = False  # propagate per-hop updated leaf states to upper hops (true multi-layer depth)
    symmetric_qk: bool = False
    shared_tree_kv: bool = False
    enable_pointer: bool = False
    pointer_only: bool = False
    pointer_aux_weight: float = 0.0
    residual_zero_init: bool = False
    bypass_empty_memory: bool = False  # zero residual delta on queries with no prior passages
    max_prior_passages: int = 16
    coarse_k: int = 0  # 0 = attend all prior passages; >0 = top-k coarse tree pruning
    section_size: int = 0  # 0 = 2-level tree; >0 = 3-level Section(level=2)->Passage->Frame
    section_k: int = 0  # 0 = soft section prior; >0 = top-k section pruning at inference
    section_prior: float = 0.5
    enable_topdown_plan: bool = False  # active Level-2 macro planner -> top-down query demand + state anchor
    macro_pred_weight: float = 0.0  # >0 enables strictly causal JEPA next-passage cosine prediction loss
    auto_section_threshold: float = 0.0  # >0 enables causal surprise-driven autonomous stage boundaries
    chunk_vocab_size: int = 0  # >0 enables strictly causal chunk-augmented embeddings
    parent_prior: float = 1.0
    dtype: str = "float64"  # "float64" | "float32" (fast AVX SGEMM training)
    lr: float = 0.004
    weight_decay: float = 1e-3
    grad_clip: float = 5.0
    dropout: float = 0.0
    ff_mult: int = 1
    ff_act: str = "tanh"  # "tanh" | "silu"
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
        if self.dtype not in ("float64", "float32"):
            raise ValueError("dtype must be 'float64' or 'float32'")
        if not isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError("lr must be positive and finite")
        if not isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative and finite")
        if not isfinite(self.grad_clip) or self.grad_clip <= 0.0:
            raise ValueError("grad_clip must be positive and finite")
        if not isfinite(self.dropout) or self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError("dropout must be finite and in [0.0, 1.0)")
        if type(self.ff_mult) is not int or self.ff_mult < 1:
            raise ValueError("ff_mult must be an integer >= 1")
        if self.ff_act not in ("tanh", "silu"):
            raise ValueError("ff_act must be 'tanh' or 'silu'")
        if not isfinite(self.macro_pred_weight) or self.macro_pred_weight < 0.0:
            raise ValueError("macro_pred_weight must be non-negative and finite")
        if not isfinite(self.auto_section_threshold) or self.auto_section_threshold < 0.0:
            raise ValueError("auto_section_threshold must be non-negative and finite")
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
        self._dtype = np.float32 if self.config.dtype == "float32" else np.float64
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
        if cfg.enable_topdown_plan:
            # Passage-timescale slow macro planner -> next-passage expectation hat_c
            p["W_mp_x"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["W_mp_h"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["b_mp_u"] = np.zeros(d, dtype=np.float64)
            p["W_mg_x"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["W_mg_h"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["b_mg"] = np.zeros(d, dtype=np.float64)
            p["W_plan"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["b_plan"] = np.zeros(d, dtype=np.float64)
            p["ln_plan_g"] = np.ones(d, dtype=np.float64)
            p["ln_plan_b"] = np.zeros(d, dtype=np.float64)
            # Top-down gated state anchor (conservative gate init b_td_g = -1.0)
            p["W_td_s"] = rng.normal(0.0, 0.5 * s_in, (d, d)).astype(np.float64)
            p["b_td_s"] = np.zeros(d, dtype=np.float64)
            p["W_td_gs"] = rng.normal(0.0, 0.5 * s_in, (d, d)).astype(np.float64)
            p["W_td_gp"] = rng.normal(0.0, 0.5 * s_in, (d, d)).astype(np.float64)
            p["b_td_g"] = np.full(d, -1.0, dtype=np.float64)
        p["ln_out_g"] = np.ones(d, dtype=np.float64)
        p["ln_out_b"] = np.zeros(d, dtype=np.float64)

        # Multi-hop asymmetric QKV + write-back parameters
        if cfg.shared_tree_kv and cfg.num_hops > 0:
            if not cfg.symmetric_qk:
                p["Wk_tree"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p["Wv_tree"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
        ff = d * cfg.ff_mult
        s_ff_out = float(1.0 / np.sqrt(ff))
        for r in range(cfg.num_hops):
            p[f"Wq_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            if cfg.enable_topdown_plan:
                # Top-down retrieval demand projection: high-level plan steers hop-r QKV query
                p[f"W_td_q_{r}"] = rng.normal(0.0, 0.25 * s_in, (d, d)).astype(np.float64)
            if not cfg.shared_tree_kv:
                if not cfg.symmetric_qk:
                    p[f"Wk_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
                p[f"Wv_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p[f"Wo_{r}"] = rng.normal(0.0, s_in, (d, d)).astype(np.float64)
            p[f"bo_{r}"] = np.zeros(d, dtype=np.float64)
            p[f"rec_{r}"] = np.zeros(h, dtype=np.float64)
            if cfg.enable_local_attn:
                p[f"loc_rec_{r}"] = np.zeros(h, dtype=np.float64)
            p[f"null_{r}"] = np.zeros(h, dtype=np.float64)
            p[f"ln1_g_{r}"] = np.ones(d, dtype=np.float64)
            p[f"ln1_b_{r}"] = np.zeros(d, dtype=np.float64)
            p[f"W1_{r}"] = rng.normal(0.0, s_in, (d, ff)).astype(np.float64)
            p[f"b1_{r}"] = np.zeros(ff, dtype=np.float64)
            p[f"W2_{r}"] = rng.normal(0.0, s_ff_out, (ff, d)).astype(np.float64)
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

        for name, arr in list(p.items()):
            p[name] = arr.astype(self._dtype, copy=False)
            self._m[name] = np.zeros_like(p[name])
            self._v[name] = np.zeros_like(p[name])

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

        dt = self._dtype
        mask = (np.arange(max_l)[None, :] < lengths[:, None])  # (N, L)
        h_all = np.zeros((n, max_l, d), dtype=dt)
        h_prev_all = np.zeros((n, max_l, d), dtype=dt)
        u_all = np.zeros((n, max_l, d), dtype=dt)
        g_all = np.zeros((n, max_l, d), dtype=dt)

        # Precompute input projections across all timesteps at once
        xe_u = x_emb @ p["W_ue"] + p["b_u"]  # (N, L, d)
        xe_g = x_emb @ p["W_ge"] + p["b_g"]  # (N, L, d)

        one = dt(1.0)
        zero = dt(0.0)
        h_cur = np.zeros((n, d), dtype=dt)
        for t in range(max_l):
            m_t = mask[:, t : t + 1]  # (N, 1)
            h_prev_all[:, t, :] = h_cur
            u_t = np.tanh(xe_u[:, t, :] + h_cur @ p["W_uh"])
            g_t = _sigmoid(xe_g[:, t, :] + h_cur @ p["W_gh"]).astype(dt, copy=False)
            h_next = (one - g_t) * h_cur + g_t * (x_emb[:, t, :] + u_t)
            h_cur = np.where(m_t, h_next, h_cur)
            u_all[:, t, :] = u_t
            g_all[:, t, :] = g_t
            h_all[:, t, :] = np.where(m_t, h_cur, zero)

        h_end = h_cur  # (N, d), last valid token state per segment

        if cfg.passage_mode == "mean":
            inv_len = (one / np.maximum(lengths[:, None].astype(dt), one))
            c_vec = h_all.sum(axis=1) * inv_len
            sal_alpha = None
            sal_pool = None
            c_nonlin = None
        else:
            sal_logits = h_all @ p["w_sal"]  # (N, L)
            sal_logits = np.where(mask, sal_logits, dt(-1e9))
            sal_alpha = (_softmax(sal_logits, axis=1) * mask.astype(dt)).astype(dt, copy=False)
            sal_pool = np.matmul(sal_alpha[:, None, :], h_all).squeeze(1)  # (N, d)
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

        dt = self._dtype
        one = dt(1.0)
        zero = dt(0.0)
        dh_all = (
            np.zeros_like(h_all)
            if dh_all_ext is None
            else dh_all_ext * mask[:, :, None]
        )
        dh_end = np.zeros((n, d), dtype=dt) if dh_end_ext is None else dh_end_ext.astype(dt, copy=True)

        if dc_vec is not None:
            dc_v = dc_vec.astype(dt, copy=False)
            if cfg.passage_mode == "mean":
                inv_len = one / np.maximum(lengths[:, None].astype(dt), one)
                dh_all += (dc_v * inv_len)[:, None, :] * mask[:, :, None]
            else:
                c_nonlin = cache["c_nonlin"]
                sal_alpha = cache["sal_alpha"]
                sal_pool = cache["sal_pool"]
                dc_pre = dc_v * (one - c_nonlin * c_nonlin)  # (N, d)
                grads["W_cend"] += h_end.T @ dc_pre
                grads["W_csal"] += sal_pool.T @ dc_pre
                grads["b_c"] += dc_pre.sum(axis=0)
                dh_end += dc_v + dc_pre @ p["W_cend"].T
                dsal_pool = dc_v + dc_pre @ p["W_csal"].T  # (N, d)

                # Backprop through salience pooling
                dh_all += sal_alpha[:, :, None] * dsal_pool[:, None, :]
                dsal_alpha = np.matmul(h_all, dsal_pool[:, :, None]).squeeze(-1)  # (N, L)
                dot = np.sum(dsal_alpha * sal_alpha, axis=1, keepdims=True)
                dsal_logits = sal_alpha * (dsal_alpha - dot) * mask  # (N, L)
                grads["w_sal"] += (dsal_logits.reshape(-1) @ h_all.reshape(-1, d))
                dh_all += dsal_logits[:, :, None] * p["w_sal"][None, None, :]

        # Backprop through gated causal recurrence
        last_idx = np.maximum(lengths - 1, 0)
        dh_all[np.arange(n), last_idx, :] += dh_end

        dx_emb = np.zeros_like(x_emb)
        dh_next = np.zeros((n, d), dtype=dt)
        for t in range(max_l - 1, -1, -1):
            m_t = mask[:, t : t + 1]  # (N, 1)
            dh_t = np.where(m_t, dh_all[:, t, :] + dh_next, zero)
            u_t = u_all[:, t, :]
            g_t = g_all[:, t, :]
            hp_t = h_prev_all[:, t, :]
            xe_t = x_emb[:, t, :]

            du_t = dh_t * g_t
            dg_t = dh_t * (xe_t + u_t - hp_t)
            da_t = du_t * (one - u_t * u_t)
            dz_t = dg_t * g_t * (one - g_t)

            grads["W_ue"] += xe_t.T @ da_t
            grads["W_uh"] += hp_t.T @ da_t
            grads["b_u"] += da_t.sum(axis=0)
            grads["W_ge"] += xe_t.T @ dz_t
            grads["W_gh"] += hp_t.T @ dz_t
            grads["b_g"] += dz_t.sum(axis=0)

            dx_emb[:, t, :] = dh_t * g_t + da_t @ p["W_ue"].T + dz_t @ p["W_ge"].T
            dh_prev_active = dh_t * (one - g_t) + da_t @ p["W_uh"].T + dz_t @ p["W_gh"].T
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
        dt = self._dtype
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
        inv_sqrt_cnt = (dt(1.0) / np.sqrt(np.maximum(g_mask.sum(axis=2, keepdims=True).astype(dt), dt(1.0)))).astype(dt)
        sec_sum = np.sum(c_grp * g_mask[:, :, :, None], axis=2) * inv_sqrt_cnt  # (B, G, d)

        sal_logits = c_grp @ p["w_sec_sal"]
        sal_logits = np.where(g_mask, sal_logits, dt(-1e9))
        sal_alpha = (_softmax(sal_logits, axis=2) * g_mask.astype(dt)).astype(dt, copy=False)
        sal_pool = np.matmul(sal_alpha[:, :, None, :], c_grp).squeeze(2)
        sec_nl = np.tanh(sal_pool @ p["W_sec"] + p["b_sec"])
        sec_raw = np.where(sec_valid[:, :, None], sec_sum + sec_nl, dt(0.0))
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

    def _build_sections_spans_fwd(
        self,
        c_mat: np.ndarray,  # (S, d)
        spans: Sequence[Tuple[int, int]],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Compress variable-length autonomous stage spans ``[st, en)`` into ``(G, d)``."""
        p = self.params
        dt = self._dtype
        n_s, d = c_mat.shape
        n_g = len(spans)
        max_m = max((en - st for st, en in spans), default=1)
        c_grp = np.zeros((1, n_g, max_m, d), dtype=dt)
        g_mask = np.zeros((1, n_g, max_m), dtype=bool)
        for g_i, (st, en) in enumerate(spans):
            ln = en - st
            c_grp[0, g_i, :ln, :] = c_mat[st:en]
            g_mask[0, g_i, :ln] = True
        sec_valid = g_mask.any(axis=2)
        inv_sqrt_cnt = (dt(1.0) / np.sqrt(np.maximum(g_mask.sum(axis=2, keepdims=True).astype(dt), dt(1.0)))).astype(dt)
        sec_sum = np.sum(c_grp * g_mask[:, :, :, None], axis=2) * inv_sqrt_cnt
        sal_logits = np.where(g_mask, c_grp @ p["w_sec_sal"], dt(-1e9))
        sal_alpha = (_softmax(sal_logits, axis=2) * g_mask.astype(dt)).astype(dt, copy=False)
        sal_pool = np.matmul(sal_alpha[:, :, None, :], c_grp).squeeze(2)
        sec_nl = np.tanh(sal_pool @ p["W_sec"] + p["b_sec"])
        sec_raw = np.where(sec_valid[:, :, None], sec_sum + sec_nl, dt(0.0))
        sec_mat_3d, ln_sec_cache = _layernorm_fwd(sec_raw, p["ln_sec_g"], p["ln_sec_b"])
        cache = {
            "n_s": n_s,
            "spans": list(spans),
            "c_grp": c_grp,
            "g_mask": g_mask,
            "sec_valid": sec_valid,
            "inv_sqrt_cnt": inv_sqrt_cnt,
            "sal_alpha": sal_alpha,
            "sal_pool": sal_pool,
            "sec_nl": sec_nl,
            "ln_sec_cache": ln_sec_cache,
        }
        return sec_mat_3d[0], cache

    def _build_sections_spans_bwd(
        self,
        dsec_mat: np.ndarray,  # (G, d)
        cache: Dict[str, Any],
        grads: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Backprop from variable-length Level-2 stage representations into ``c_mat (S, d)``."""
        p = self.params
        dt = self._dtype
        n_s = cache["n_s"]
        spans = cache["spans"]
        c_grp = cache["c_grp"]
        g_mask = cache["g_mask"]
        sec_valid = cache["sec_valid"]
        inv_sqrt_cnt = cache["inv_sqrt_cnt"]
        sal_alpha = cache["sal_alpha"]
        sal_pool = cache["sal_pool"]
        sec_nl = cache["sec_nl"]
        d = c_grp.shape[-1]

        dsec_raw, dg_s, db_s = _layernorm_bwd(dsec_mat[None, :, :], cache["ln_sec_cache"], p["ln_sec_g"])
        grads["ln_sec_g"] += dg_s
        grads["ln_sec_b"] += db_s
        dsec_raw = np.where(sec_valid[:, :, None], dsec_raw, dt(0.0))
        dc_grp = (dsec_raw * inv_sqrt_cnt)[:, :, None, :] * g_mask[:, :, :, None]
        dsec_pre = dsec_raw * (dt(1.0) - sec_nl * sec_nl)
        grads["W_sec"] += np.einsum("bgd,bge->de", sal_pool, dsec_pre).astype(dt, copy=False)
        grads["b_sec"] += dsec_pre.sum(axis=(0, 1)).astype(dt, copy=False)
        dsal_pool = np.einsum("bgd,ed->bge", dsec_pre, p["W_sec"]).astype(dt, copy=False)
        dc_grp += sal_alpha[:, :, :, None] * dsal_pool[:, :, None, :]
        dsal_alpha = np.einsum("bgd,bgmd->bgm", dsal_pool, c_grp).astype(dt, copy=False)
        dot = np.sum(dsal_alpha * sal_alpha, axis=2, keepdims=True)
        dsal_logits = sal_alpha * (dsal_alpha - dot) * g_mask
        grads["w_sec_sal"] += np.einsum("bgm,bgmd->d", dsal_logits, c_grp).astype(dt, copy=False)
        dc_grp += dsal_logits[:, :, :, None] * p["w_sec_sal"][None, None, None, :]

        dc_mat = np.zeros((n_s, d), dtype=dt)
        for g_i, (st, en) in enumerate(spans):
            dc_mat[st:en] = dc_grp[0, g_i, : en - st, :]
        return dc_mat

    @staticmethod
    def _compute_auto_stage_spans(
        c_mat: np.ndarray,
        plan_vec: Optional[np.ndarray],
        max_len: int,
        threshold: float,
    ) -> Tuple[List[Tuple[int, int]], np.ndarray]:
        """Strictly causal surprise-driven stage segmentation.

        Closes the active stage AFTER passage ``p`` whenever ``cur_len >= max_len``
        or causal surprise ``1 - cos(ref[p], c_mat[p]) > threshold`` (using ONLY
        completed passages ``0..p`` — zero peeking into passage ``p+1``!).
        """
        n_s = c_mat.shape[0]
        surprise = np.zeros(n_s, dtype=np.float32)
        if n_s == 0:
            return [], surprise
        c64 = c_mat.astype(np.float64)
        c_norm = np.maximum(np.linalg.norm(c64, axis=-1), 1e-8)
        ref64 = None if plan_vec is None else plan_vec.astype(np.float64)
        ref_norm = None if ref64 is None else np.maximum(np.linalg.norm(ref64, axis=-1), 1e-8)

        spans: List[Tuple[int, int]] = []
        st = 0
        for p_i in range(n_s):
            if p_i > 0:
                if ref64 is not None and ref_norm is not None:
                    cos_v = float(np.dot(ref64[p_i], c64[p_i]) / (ref_norm[p_i] * c_norm[p_i]))
                else:
                    cos_v = float(np.dot(c64[p_i - 1], c64[p_i]) / (c_norm[p_i - 1] * c_norm[p_i]))
                surprise[p_i] = float(np.clip(1.0 - cos_v, 0.0, 2.0))
            cur_len = p_i - st + 1
            if cur_len >= max_len or (p_i > st and surprise[p_i] > threshold):
                spans.append((st, p_i + 1))
                st = p_i + 1
        if st < n_s:
            spans.append((st, n_s))
        return spans, surprise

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
            ff_pre = s_norm2 @ p[f"W1_{r}"] + p[f"b1_{r}"]
            if getattr(cfg, "ff_act", "tanh") == "silu":
                ff_h = ff_pre * _sigmoid(ff_pre)
            else:
                ff_h = np.tanh(ff_pre)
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
                "ff_pre": ff_pre if getattr(cfg, "ff_act", "tanh") == "silu" else None,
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
            if getattr(cfg, "ff_act", "tanh") == "silu":
                ff_pre = hc["ff_pre"]
                sig_ff = _sigmoid(ff_pre)
                dff_pre = dff_h * sig_ff * (1.0 + ff_pre * (1.0 - sig_ff))
            else:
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
        dt = self._dtype
        self._step += 1
        t = self._step
        b1, b2, eps = dt(0.9), dt(0.999), dt(1e-6)
        one = dt(1.0)
        total_sq = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())
        norm = float(np.sqrt(total_sq))
        clip_scale = dt(min(1.0, cfg.grad_clip / max(norm, 1e-12)))
        lr_t = dt((cfg.lr * float(lr_scale)) * np.sqrt(1.0 - 0.999 ** t) / (1.0 - 0.9 ** t))
        wd = dt(cfg.weight_decay)

        for name, param in self.params.items():
            g = grads[name].astype(dt, copy=False) * clip_scale
            if cfg.weight_decay > 0.0 and param.ndim >= 2:
                g = g + wd * param
            m = self._m[name]
            v = self._v[name]
            m[:] = b1 * m + (one - b1) * g
            v[:] = b2 * v + (one - b2) * (g * g)
            param -= (lr_t * m / (np.sqrt(v) + eps)).astype(dt, copy=False)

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
        teacher_probs: Optional[np.ndarray] = None,
        teacher_weight: float = 0.0,
        lightweight: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Segment one document once for shared-KV multi-hop causal rollout.

        When ``lightweight=True`` (used by the OpenCL GPU trainer), dense CPU
        attention masks/recency matrices are skipped and index arrays are stored
        as ``int32``, reducing host RAM ~10x on multi-million-token corpora.
        """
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
        idx_dt = np.int32 if lightweight else np.int64
        seg_toks = np.zeros((n_s, max_l), dtype=idx_dt)
        seg_chunks = np.zeros((n_s, max_l), dtype=idx_dt) if c_arr is not None else None
        seg_lens = np.zeros(n_s, dtype=idx_dt)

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
                    q_seg.append(p_idx)
                    q_loc.append(loc)
                    q_pos.append(g_t)
                    q_tgt.append(nxt if (0 < nxt < self.vocab_size) else 0)
            pos += slen

        if not q_pos:
            return None
        q_seg_arr = np.asarray(q_seg, dtype=idx_dt)
        q_loc_arr = np.asarray(q_loc, dtype=idx_dt)
        q_pos_arr = np.asarray(q_pos, dtype=idx_dt)
        q_tgt_arr = np.asarray(q_tgt, dtype=idx_dt)
        n_valid = int(np.count_nonzero(q_tgt_arr > 0))
        if n_valid == 0:
            return None

        t_slice = None
        t_weight = float(teacher_weight)
        if teacher_probs is not None and t_weight > 0.0:
            t_arr = np.asarray(teacher_probs, dtype=self._dtype)
            t_slice = t_arr[q_pos_arr]

        # Precompute zero-copy contiguous segment query slices [a, b) for fast per-segment BLAS / GPU packing
        seg_starts = np.searchsorted(q_seg_arr, np.arange(n_s, dtype=idx_dt), side="left")
        seg_ends = np.searchsorted(q_seg_arr, np.arange(n_s, dtype=idx_dt), side="right")
        seg_slices = [(int(seg_starts[s]), int(seg_ends[s])) for s in range(n_s)]

        if lightweight:
            return {
                "S": n_s,
                "L": max_l,
                "N": len(q_pos_arr),
                "N_valid": n_valid,
                "seg_toks": seg_toks,
                "seg_lens": seg_lens,
                "seg_slices": seg_slices,
                "q_seg": q_seg_arr,
                "q_loc": q_loc_arr,
                "q_tgt": q_tgt_arr,
                "teacher_probs": t_slice,
                "teacher_weight": t_weight if t_slice is not None else 0.0,
            }

        diff = q_seg_arr[:, None] - np.arange(n_s, dtype=np.int64)[None, :]
        causal_mask = (diff > 0) & (diff <= cfg.max_prior_passages)
        rec_mat = np.where(causal_mask, np.log(1.0 + np.maximum(diff, 0.0)), 0.0)

        b_slice = None
        if base_logits is not None:
            b_arr = np.asarray(base_logits, dtype=self._dtype)
            b_slice = b_arr[q_pos_arr]

        # Precompute strictly causal within-passage leaf mask & recency
        loc_idx = np.arange(max_l, dtype=np.int64)[None, :]
        local_mask = loc_idx <= q_loc_arr[:, None]  # (N, L)
        local_rec = np.where(
            local_mask, np.log(1.0 + np.maximum(q_loc_arr[:, None] - loc_idx, 0.0)), 0.0,
        ).astype(self._dtype)

        # Precompute strictly causal previous-passage leaf mask & distance (eliminates turn-boundary amnesia)
        prev_seg_arr = np.maximum(q_seg_arr - 1, 0)
        has_prev_seg = q_seg_arr > 0
        prev_lens = seg_lens[prev_seg_arr]
        prev_loc_mask = has_prev_seg[:, None] & (loc_idx < prev_lens[:, None])  # (N, L)
        prev_dist = (q_loc_arr[:, None] + prev_lens[:, None] - loc_idx).astype(np.float64)
        prev_loc_rec = np.where(
            prev_loc_mask, np.log(1.0 + np.maximum(prev_dist, 0.0)), 0.0,
        ).astype(self._dtype)

        return {
            "S": n_s,
            "L": max_l,
            "N": len(q_pos_arr),
            "N_valid": n_valid,
            "seg_toks": seg_toks,
            "seg_chunks": seg_chunks,
            "seg_lens": seg_lens,
            "seg_slices": seg_slices,
            "q_seg": q_seg_arr,
            "q_loc": q_loc_arr,
            "q_pos": q_pos_arr,
            "q_tgt": q_tgt_arr,
            "causal_mask": causal_mask,
            "rec_mat": rec_mat.astype(self._dtype),
            "local_mask": local_mask,
            "local_rec": local_rec,
            "prev_seg": prev_seg_arr,
            "prev_loc_mask": prev_loc_mask,
            "prev_loc_rec": prev_loc_rec,
            "base_logits": b_slice,
            "teacher_probs": t_slice,
            "teacher_weight": t_weight if t_slice is not None else 0.0,
        }

    def _forward_document(
        self,
        doc: Dict[str, Any],
        *,
        dropout_rng: Optional[np.random.Generator] = None,
        plan_override: Optional[np.ndarray] = None,
        perceptual_only: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Single-encode shared-KV forward pass with optional local leaf QKV & 3-level sections."""
        p = self.params
        cfg = self.config
        dt = self._dtype
        n_s, max_l, n_q = doc["S"], doc["L"], doc["N"]
        d = cfg.dim
        h = cfg.num_heads
        dk = d // h
        scale = dt(1.0 / np.sqrt(float(dk)))
        neg_inf = dt(-1e9)
        zero = dt(0.0)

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
            g_prev = _sigmoid(c_raw @ p["W_prev_gc"] + c_prev @ p["W_prev_gp"] + p["b_prev_g"]).astype(dt, copy=False)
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

        # Optional strictly causal Active Level-2 Macro Planner (predicts next passage hat_c from 0..p-1)
        use_topdown = bool(getattr(cfg, "enable_topdown_plan", False))
        plan_vec: Optional[np.ndarray] = None
        macro_cache: Optional[Dict[str, Any]] = None
        if use_topdown:
            p_macro = np.zeros((n_s, d), dtype=dt)
            u_mp = np.zeros((n_s, d), dtype=dt)
            g_mp = np.zeros((n_s, d), dtype=dt)
            if n_s > 1:
                cx_u = c_mat[:-1] @ p["W_mp_x"] + p["b_mp_u"]  # (S-1, d)
                cx_g = c_mat[:-1] @ p["W_mg_x"] + p["b_mg"]  # (S-1, d)
                h_m = np.zeros(d, dtype=dt)
                for p_i in range(1, n_s):
                    x_prev = c_mat[p_i - 1]
                    u_i = np.tanh(cx_u[p_i - 1] + h_m @ p["W_mp_h"])
                    g_i = _sigmoid(cx_g[p_i - 1] + h_m @ p["W_mg_h"]).astype(dt, copy=False)
                    h_m = (dt(1.0) - g_i) * h_m + g_i * (x_prev + u_i)
                    u_mp[p_i] = u_i
                    g_mp[p_i] = g_i
                    p_macro[p_i] = h_m
            plan_raw = p_macro @ p["W_plan"] + p["b_plan"]
            plan_ln, ln_plan_cache = _layernorm_fwd(plan_raw, p["ln_plan_g"], p["ln_plan_b"])
            plan_vec = plan_ln.copy()
            plan_vec[0] = zero
            if plan_override is not None and n_s > 1:
                ov = np.asarray(plan_override, dtype=dt)
                if ov.ndim == 1:
                    plan_vec[1:] = ov[None, :]
                else:
                    plan_vec[1:] = ov[: n_s - 1]
            macro_cache = {
                "p_macro": p_macro,
                "u_mp": u_mp,
                "g_mp": g_mp,
                "ln_plan_cache": ln_plan_cache,
                "plan_vec": plan_vec,
            }

        # Optional strictly causal Level-2 Section compression (fixed M or autonomous surprise stages)
        sec_mat: Optional[np.ndarray] = None
        sec_cache: Optional[Dict[str, Any]] = None
        p_to_g: Optional[np.ndarray] = None
        sec_causal_mask: Optional[np.ndarray] = None
        has_sec_prior: Optional[np.ndarray] = None
        sec_rec: Optional[np.ndarray] = None
        sec_spans: Optional[List[Tuple[int, int]]] = None
        stage_surprise: Optional[np.ndarray] = None
        auto_th = float(getattr(cfg, "auto_section_threshold", 0.0))
        if cfg.section_size > 0:
            if auto_th > 0.0:
                sec_spans, stage_surprise = self._compute_auto_stage_spans(
                    c_mat, plan_vec if use_topdown else None, cfg.section_size, auto_th,
                )
                sec_mat, sec_cache = self._build_sections_spans_fwd(c_mat, sec_spans)
                n_g = len(sec_spans)
                p_to_g = np.zeros(n_s, dtype=np.int64)
                sec_end_arr = np.zeros(n_g, dtype=np.int64)
                for g_i, (st, en) in enumerate(sec_spans):
                    p_to_g[st:en] = g_i
                    sec_end_arr[g_i] = en - 1
                q_sec = p_to_g[doc["q_seg"]]
                g_idx = np.arange(n_g, dtype=np.int64)[None, :]
                sec_causal_mask = g_idx < q_sec[:, None]  # (N, G), strictly completed prior stages only!
                has_sec_prior = doc["causal_mask"] & sec_causal_mask[:, p_to_g]
                sec_diff = np.maximum(doc["q_seg"][:, None] - sec_end_arr[None, :], 0)
                sec_rec = np.where(sec_causal_mask, np.log(1.0 + sec_diff.astype(np.float64)), 0.0).astype(dt)
            else:
                sec_mat_3d, _, sec_cache = self._build_sections_fwd(
                    c_mat[None, :, :], np.ones((1, n_s), dtype=bool),
                )
                sec_mat = sec_mat_3d[0]  # (G, d)
                n_g = sec_mat.shape[0]
                m_sec = cfg.section_size
                p_to_g = np.arange(n_s, dtype=np.int64) // m_sec
                q_sec = doc["q_seg"] // m_sec
                g_idx = np.arange(n_g, dtype=np.int64)[None, :]
                # Strictly completed prior sections only (never peeks inside query's current section!)
                sec_causal_mask = g_idx < q_sec[:, None]  # (N, G)
                has_sec_prior = doc["causal_mask"] & sec_causal_mask[:, p_to_g]  # (N, S)
                # Distance from query passage to end of section g
                sec_end_p = np.minimum((g_idx + 1) * m_sec - 1, n_s - 1)
                sec_diff = np.maximum(doc["q_seg"][:, None] - sec_end_p, 0)
                sec_rec = np.where(sec_causal_mask, np.log(1.0 + sec_diff.astype(np.float64)), 0.0).astype(dt)

        # 2. Gather strictly causal local states for all N query positions
        q_seg = doc["q_seg"]
        seg_slices = doc["seg_slices"]
        s_init = h_all[q_seg, doc["q_loc"]].copy()  # (N, d)
        plan_q: Optional[np.ndarray] = None
        has_plan_q: Optional[np.ndarray] = None
        td_anchor_cache: Optional[Dict[str, Any]] = None
        if use_topdown and plan_vec is not None:
            plan_q = plan_vec[q_seg]  # (N, d)
            has_plan_q = q_seg > 0
            u_td = np.tanh(plan_q @ p["W_td_s"] + p["b_td_s"])
            g_td = _sigmoid(s_init @ p["W_td_gs"] + plan_q @ p["W_td_gp"] + p["b_td_g"]).astype(dt, copy=False)
            s = np.where(has_plan_q[:, None], s_init + g_td * u_td, s_init)
            td_anchor_cache = {
                "s_init": s_init,
                "plan_q": plan_q,
                "has_plan_q": has_plan_q,
                "u_td": u_td,
                "g_td": g_td,
            }
        else:
            s = s_init
        causal_mask = doc["causal_mask"]  # (N, S)
        rec_mat = doc["rec_mat"]  # (N, S)
        local_mask = doc["local_mask"]  # (N, L)
        local_rec = doc["local_rec"]  # (N, L)
        use_prev_leaves = bool(cfg.enable_local_attn and cfg.include_prev_leaves)
        prev_seg = doc.get("prev_seg")
        prev_loc_mask = doc.get("prev_loc_mask")
        prev_loc_rec = doc.get("prev_loc_rec")

        # 3. Multi-hop unified BLAS QKV (Prior Passages + optional Level-2 Sections + optional Local Leaves)
        hop_caches: List[Dict[str, Any]] = []
        h_cur = h_all
        use_deep_local = bool(cfg.deep_local_layers and cfg.enable_local_attn)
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
            q_raw = s_norm1 @ wq
            if use_topdown and plan_q is not None and has_plan_q is not None:
                q_raw = q_raw + np.where(has_plan_q[:, None], plan_q @ p[f"W_td_q_{r}"], zero)
            q_proj = q_raw.reshape(n_q, h, dk)  # (N, H, dk)
            q_hnd = q_proj.transpose(1, 0, 2)  # (H, N, dk)
            k_all = (c_mat @ wk).reshape(n_s, h, dk).transpose(1, 0, 2)  # (H, S, dk)
            v_all = (c_mat @ wv).reshape(n_s, h, dk).transpose(1, 0, 2)  # (H, S, dk)

            # Fast batched BLAS GEMM: (H, N, dk) @ (H, dk, S) -> (H, N, S) -> (N, H, S)
            raw_scores = (np.matmul(q_hnd, k_all.swapaxes(-1, -2)) * scale).transpose(1, 0, 2)
            scores = raw_scores - rec_w[None, :, None] * rec_mat[:, None, :]
            active_mask = np.broadcast_to(causal_mask[:, None, :], (n_q, h, n_s)).copy()

            k_sec_r = None
            if cfg.section_size > 0 and sec_mat is not None and sec_causal_mask is not None and has_sec_prior is not None and p_to_g is not None and sec_rec is not None:
                n_g = sec_mat.shape[0]
                k_sec_r = (sec_mat @ wk).reshape(n_g, h, dk).transpose(1, 0, 2)  # (H, G, dk)
                sec_scores = (np.matmul(q_hnd, k_sec_r.swapaxes(-1, -2)) * scale).transpose(1, 0, 2)
                sec_scores = sec_scores - rec_w[None, :, None] * sec_rec[:, None, :]
                sec_scores = np.where(sec_causal_mask[:, None, :], sec_scores, neg_inf)
                if cfg.section_k > 0 and n_g > cfg.section_k:
                    top_g = np.argpartition(-sec_scores, cfg.section_k - 1, axis=-1)[..., : cfg.section_k]
                    keep_g = np.zeros((n_q, h, n_g), dtype=bool)
                    n_ix = np.arange(n_q)[:, None, None]
                    h_ix = np.arange(h)[None, :, None]
                    keep_g[n_ix, h_ix, top_g] = True
                    # Always keep passages in the current incomplete section (not in sec_causal_mask)
                    in_completed = sec_causal_mask[:, p_to_g][:, None, :]
                    active_mask = active_mask & ((~in_completed) | keep_g[:, :, p_to_g])
                scores = scores + np.where(
                    has_sec_prior[:, None, :], dt(cfg.section_prior) * sec_scores[:, :, p_to_g], zero,
                )

            scores = np.where(active_mask, scores, neg_inf)

            if cfg.coarse_k > 0 and n_s > cfg.coarse_k:
                topk_idx = np.argpartition(-scores, cfg.coarse_k - 1, axis=-1)[..., : cfg.coarse_k]
                pruned = np.zeros((n_q, h, n_s), dtype=bool)
                n_ix = np.arange(n_q)[:, None, None]
                h_ix = np.arange(h)[None, :, None]
                pruned[n_ix, h_ix, topk_idx] = True
                active_mask = active_mask & pruned
                scores = np.where(active_mask, scores, neg_inf)

            null_col = np.broadcast_to(null_b[None, :, None], (n_q, h, 1))

            # Optional within-passage (and optional immediately prior passage) causal leaf attention!
            # Uses zero-copy per-segment BLAS GEMM (eliminates giant 4D (N, H, L, dk) copies).
            k_loc_all = None
            v_loc_all = None
            attn_loc = None
            attn_prev_loc = None
            h_loc_in = h_cur if use_deep_local else h_all
            if cfg.enable_local_attn:
                loc_rec_w = p[f"loc_rec_{r}"]
                k_loc_all = (h_loc_in @ wk).reshape(n_s, max_l, h, dk).transpose(0, 2, 1, 3)  # (S, H, L, dk)
                v_loc_all = (h_loc_in @ wv).reshape(n_s, max_l, h, dk).transpose(0, 2, 1, 3)  # (S, H, L, dk)
                loc_raw_hnl = np.empty((h, n_q, max_l), dtype=dt)
                for s_i, (a_i, b_i) in enumerate(seg_slices):
                    if b_i > a_i:
                        loc_raw_hnl[:, a_i:b_i, :] = np.matmul(
                            q_hnd[:, a_i:b_i, :], k_loc_all[s_i].swapaxes(-1, -2),
                        )
                loc_raw = loc_raw_hnl.transpose(1, 0, 2) * scale  # (N, H, L)
                loc_scores = np.where(
                    local_mask[:, None, :],
                    loc_raw - loc_rec_w[None, :, None] * local_rec[:, None, :],
                    neg_inf,
                )
                if use_prev_leaves and prev_seg is not None and prev_loc_mask is not None and prev_loc_rec is not None:
                    prev_raw_hnl = np.zeros((h, n_q, max_l), dtype=dt)
                    for s_i, (a_i, b_i) in enumerate(seg_slices):
                        if s_i > 0 and b_i > a_i:
                            prev_raw_hnl[:, a_i:b_i, :] = np.matmul(
                                q_hnd[:, a_i:b_i, :], k_loc_all[s_i - 1].swapaxes(-1, -2),
                            )
                    prev_raw = prev_raw_hnl.transpose(1, 0, 2) * scale
                    prev_scores = np.where(
                        prev_loc_mask[:, None, :],
                        prev_raw - loc_rec_w[None, :, None] * prev_loc_rec[:, None, :],
                        neg_inf,
                    )
                    full_logits = np.concatenate([scores, loc_scores, prev_scores, null_col], axis=-1)
                    full_attn = _softmax(full_logits, axis=-1).astype(dt, copy=False)
                    attn_p = full_attn[:, :, :n_s]
                    attn_loc = full_attn[:, :, n_s : n_s + max_l]
                    attn_prev_loc = full_attn[:, :, n_s + max_l : n_s + 2 * max_l]
                    m_pass = np.matmul(attn_p.transpose(1, 0, 2), v_all).transpose(1, 0, 2)
                    attn_loc_hnl = attn_loc.transpose(1, 0, 2)
                    attn_prev_hnl = attn_prev_loc.transpose(1, 0, 2)
                    m_loc_hnd = np.zeros((h, n_q, dk), dtype=dt)
                    for s_i, (a_i, b_i) in enumerate(seg_slices):
                        if b_i > a_i:
                            m_loc_hnd[:, a_i:b_i, :] = np.matmul(attn_loc_hnl[:, a_i:b_i, :], v_loc_all[s_i])
                            if s_i > 0:
                                m_loc_hnd[:, a_i:b_i, :] += np.matmul(attn_prev_hnl[:, a_i:b_i, :], v_loc_all[s_i - 1])
                    m_heads = m_pass + m_loc_hnd.transpose(1, 0, 2)
                else:
                    full_logits = np.concatenate([scores, loc_scores, null_col], axis=-1)  # (N, H, S+L+1)
                    full_attn = _softmax(full_logits, axis=-1).astype(dt, copy=False)
                    attn_p = full_attn[:, :, :n_s]
                    attn_loc = full_attn[:, :, n_s : n_s + max_l]
                    m_pass = np.matmul(attn_p.transpose(1, 0, 2), v_all).transpose(1, 0, 2)  # (N, H, dk)
                    attn_loc_hnl = attn_loc.transpose(1, 0, 2)
                    m_loc_hnd = np.zeros((h, n_q, dk), dtype=dt)
                    for s_i, (a_i, b_i) in enumerate(seg_slices):
                        if b_i > a_i:
                            m_loc_hnd[:, a_i:b_i, :] = np.matmul(attn_loc_hnl[:, a_i:b_i, :], v_loc_all[s_i])
                    m_heads = m_pass + m_loc_hnd.transpose(1, 0, 2)
            else:
                full_logits = np.concatenate([scores, null_col], axis=-1)  # (N, H, S+1)
                full_attn = _softmax(full_logits, axis=-1).astype(dt, copy=False)
                attn_p = full_attn[:, :, :n_s]
                m_heads = np.matmul(attn_p.transpose(1, 0, 2), v_all).transpose(1, 0, 2)  # (N, H, dk)

            m_flat = m_heads.reshape(n_q, d)
            u_hop = m_flat @ wo + bo
            drop_attn_mask = None
            if dropout_rng is not None and cfg.dropout > 0.0:
                inv_keep = dt(1.0 / (1.0 - cfg.dropout))
                drop_attn_mask = (dropout_rng.random((n_q, d)) >= cfg.dropout).astype(dt) * inv_keep
                u_hop = u_hop * drop_attn_mask

            s_mid = s + u_hop
            s_norm2, ln2_cache = _layernorm_fwd(s_mid, p[f"ln2_g_{r}"], p[f"ln2_b_{r}"])
            ff_pre = s_norm2 @ p[f"W1_{r}"] + p[f"b1_{r}"]
            use_silu = getattr(cfg, "ff_act", "tanh") == "silu"
            if use_silu:
                ff_h = (ff_pre * _sigmoid(ff_pre)).astype(dt, copy=False)
            else:
                ff_h = np.tanh(ff_pre)
            ff_out = ff_h @ p[f"W2_{r}"] + p[f"b2_{r}"]
            drop_ff_mask = None
            if dropout_rng is not None and cfg.dropout > 0.0:
                inv_keep = dt(1.0 / (1.0 - cfg.dropout))
                drop_ff_mask = (dropout_rng.random((n_q, d)) >= cfg.dropout).astype(dt) * inv_keep
                ff_out = ff_out * drop_ff_mask
            s_next = s_mid + ff_out

            hop_caches.append({
                "s_norm1": s_norm1,
                "q_proj": q_proj,
                "q_hnd": q_hnd,
                "k_all": k_all,
                "v_all": v_all,
                "k_sec_r": k_sec_r,
                "h_loc_in": h_loc_in if use_deep_local else None,
                "k_loc_all": k_loc_all,
                "v_loc_all": v_loc_all,
                "active_mask": active_mask,
                "full_attn": full_attn,
                "attn_p": attn_p,
                "attn_loc": attn_loc,
                "attn_prev_loc": attn_prev_loc,
                "m_flat": m_flat,
                "ln1_cache": ln1_cache,
                "s_norm2": s_norm2,
                "ff_pre": ff_pre if use_silu else None,
                "ff_h": ff_h,
                "ln2_cache": ln2_cache,
                "drop_attn_mask": drop_attn_mask,
                "drop_ff_mask": drop_ff_mask,
            })
            s = s_next
            if use_deep_local and (r + 1 < cfg.num_hops):
                h_next = h_cur.copy()
                h_next[q_seg, doc["q_loc"]] = s_next
                h_cur = h_next

        # 4. Final readout (optional residual over frozen base_logits!)
        s_out, ln_out_cache = _layernorm_fwd(s, p["ln_out_g"], p["ln_out_b"])
        if perceptual_only:
            # No token scores, pointer readout or V-wide allocations on this path.
            return np.empty((n_q, 0), dtype=dt), {
                "s_final": s_out, "c_mat": c_mat, "hop_caches": hop_caches,
                "macro_cache": macro_cache, "sec_spans": sec_spans, "stage_surprise": stage_surprise,
            }
        tree_logits = s_out @ p["W_out"] + p["b_out"]
        use_res_mask = bool(
            cfg.bypass_empty_memory
            and doc["base_logits"] is not None
            and not cfg.enable_local_attn
        )
        active_res = causal_mask.any(axis=-1) if use_res_mask else None
        if doc["base_logits"] is None:
            total_logits = tree_logits
        elif active_res is not None:
            total_logits = doc["base_logits"] + np.where(active_res[:, None], tree_logits, zero)
        else:
            total_logits = doc["base_logits"] + tree_logits
        p_vocab = _softmax(total_logits, axis=-1).astype(dt, copy=False)

        ptr_cache: Optional[Dict[str, Any]] = None
        if cfg.enable_pointer:
            inv_sqrt_d = dt(1.0 / np.sqrt(float(d)))
            wk_tp = p["Wq_tree"] if cfg.symmetric_qk else p["Wk_tree_ptr"]
            q_tree = s_out @ p["Wq_tree"]  # (N, d)
            k_tree = c_mat @ wk_tp  # (S, d)
            tree_scores = (q_tree @ k_tree.T) * inv_sqrt_d - p["rec_tree"][0] * rec_mat
            tree_mask = causal_mask.copy()
            if cfg.coarse_k > 0 and n_s > cfg.coarse_k:
                topk_p = np.argpartition(-np.where(tree_mask, tree_scores, neg_inf), cfg.coarse_k - 1, axis=-1)[:, : cfg.coarse_k]
                pruned_p = np.zeros((n_q, n_s), dtype=bool)
                pruned_p[np.arange(n_q)[:, None], topk_p] = True
                tree_mask = tree_mask & pruned_p
            has_any_p = tree_mask.any(axis=-1)
            a_tree = (_softmax(np.where(tree_mask, tree_scores, neg_inf), axis=-1) * tree_mask.astype(dt)).astype(dt, copy=False)

            seg_tok_mask = np.arange(max_l)[None, :] < doc["seg_lens"][:, None]  # (S, L)
            leaf_mask = tree_mask[:, :, None] & seg_tok_mask[None, :, :]  # (N, S, L)
            q_ptr = s_out @ p["Wq_ptr"]  # (N, d)
            k_leaf = h_all @ p["Wk_ptr"]  # (S, L, d)
            # Fast BLAS matmul: (N, d) @ (d, S*L) -> (N, S, L)
            leaf_scores = (q_ptr @ k_leaf.reshape(n_s * max_l, d).T).reshape(n_q, n_s, max_l) * inv_sqrt_d
            a_local = (_softmax(np.where(leaf_mask, leaf_scores, neg_inf), axis=-1) * leaf_mask.astype(dt)).astype(dt, copy=False)

            joint_w = a_tree[:, :, None] * a_local  # (N, S, L)
            joint_flat = joint_w.reshape(n_q, n_s * max_l)

            gate_raw = s_out @ p["w_ptr_gate"] + p["b_ptr_gate"][0]
            if cfg.pointer_only:
                ptr_gate = np.where(has_any_p, dt(1.0), zero)
            else:
                ptr_gate = np.where(has_any_p, _sigmoid(gate_raw).astype(dt, copy=False), zero)

            p_copy = np.zeros((n_q, self.vocab_size), dtype=dt)
            flat_toks = doc["seg_toks"].reshape(n_s * max_l)
            # Fast BLAS scatter over document-unique tokens (exact equivalent of np.add.at, ~10x faster)
            uniq_toks, inv_tok = np.unique(flat_toks, return_inverse=True)
            tok_mat = np.zeros((n_s * max_l, len(uniq_toks)), dtype=dt)
            tok_mat[np.arange(n_s * max_l), inv_tok] = dt(1.0)
            p_copy[:, uniq_toks] = joint_flat @ tok_mat

            probs = (dt(1.0) - ptr_gate[:, None]) * p_vocab + ptr_gate[:, None] * p_copy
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
            "sec_mat": sec_mat,
            "sec_cache": sec_cache,
            "sec_spans": sec_spans,
            "stage_surprise": stage_surprise,
            "macro_cache": macro_cache,
            "td_anchor_cache": td_anchor_cache,
            "p_to_g": p_to_g,
            "has_sec_prior": has_sec_prior,
            "sec_rec": sec_rec,
            "hop_caches": hop_caches,
            "s_final": s_out,
            "ln_out_cache": ln_out_cache,
            "p_vocab": p_vocab,
            "active_res": active_res,
            "probs": probs,
            "ptr_cache": ptr_cache,
        }
        return probs, cache

    def _backward_document(
        self,
        cache: Dict[str, Any],
        *,
        out_grads: Optional[Dict[str, np.ndarray]] = None,
        sum_loss: bool = False,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        p = self.params
        cfg = self.config
        dt = self._dtype
        doc = cache["doc"]
        n_s, max_l, n_q = doc["S"], doc["L"], doc["N"]
        d = cfg.dim
        h = cfg.num_heads
        dk = d // h
        scale = dt(1.0 / np.sqrt(float(dk)))
        zero = dt(0.0)
        one = dt(1.0)
        denom = 1.0 if sum_loss else float(n_q)

        grads = {name: np.zeros_like(arr) for name, arr in p.items()} if out_grads is None else out_grads
        probs = cache["probs"]
        p_vocab = cache["p_vocab"]
        s_final = cache["s_final"]
        c_mat = cache["c_mat"]
        h_all = cache["h_all"]
        rec_mat = doc["rec_mat"]
        q_seg = doc["q_seg"]
        seg_slices = doc["seg_slices"]
        local_mask = doc["local_mask"]
        local_rec = doc["local_rec"]
        use_prev_leaves = bool(cfg.enable_local_attn and cfg.include_prev_leaves)
        prev_seg = doc.get("prev_seg")
        prev_loc_mask = doc.get("prev_loc_mask")
        prev_loc_rec = doc.get("prev_loc_rec")

        rows = np.arange(n_q)
        y = doc["q_tgt"]
        valid = (y > 0) & (y < self.vocab_size)
        n_valid = int(np.count_nonzero(valid))
        if n_valid == 0:
            return 0.0, grads
        denom = 1.0 if sum_loss else float(n_valid)
        y_safe = np.where(valid, y, 0)
        p_true = np.maximum(probs[rows, y_safe].astype(np.float64), 1e-12)
        hard_loss = float(-np.sum(np.where(valid, np.log(p_true), 0.0)) / float(n_valid))
        t_probs = doc.get("teacher_probs")
        w_soft = float(doc.get("teacher_weight", 0.0)) if t_probs is not None else 0.0
        w_hard = 1.0 - w_soft
        if w_soft > 0.0 and t_probs is not None:
            soft_rows = -np.sum(t_probs.astype(np.float64) * np.log(np.maximum(p_vocab.astype(np.float64), 1e-12)), axis=-1)
            soft_loss = float(np.sum(np.where(valid, soft_rows, 0.0)) / float(n_valid))
            loss = w_hard * hard_loss + w_soft * soft_loss
        else:
            loss = hard_loss

        ds = np.zeros_like(s_final)
        dc_mat = np.zeros_like(c_mat)  # (S, d)
        dh_all_ext = np.zeros_like(h_all)  # (S, L, d)

        active_res = cache.get("active_res")
        if cfg.enable_pointer and cache["ptr_cache"] is not None:
            pc = cache["ptr_cache"]
            ptr_gate = pc["ptr_gate"]
            p_copy = pc["p_copy"]
            flat_toks = pc["flat_toks"]  # (S*L,)
            hit_mask = (valid[:, None] & (flat_toks[None, :] == y_safe[:, None])).astype(dt)  # (N, S*L)

            if cfg.pointer_aux_weight > 0.0 and not cfg.pointer_only:
                p_v_true = np.maximum(p_vocab[rows, y_safe].astype(np.float64), 1e-12)
                has_hit = valid & (hit_mask.sum(axis=-1) > 0) & pc["has_any_leaf"]
                p_c_true = np.maximum(p_copy[rows, y_safe].astype(np.float64), 1e-12)
                l_vocab = float(-np.sum(np.where(valid, np.log(p_v_true), 0.0)) / float(n_valid))
                l_copy = float(-np.sum(np.where(has_hit, np.log(p_c_true), 0.0)) / float(n_valid))
                loss = l_vocab + float(cfg.pointer_aux_weight) * l_copy

                d_vlogits = p_vocab.copy()
                d_vlogits[rows[valid], y_safe[valid]] -= one
                d_vlogits = np.where(valid[:, None], d_vlogits, zero)
                if denom != 1.0:
                    d_vlogits /= dt(denom)
                if active_res is not None:
                    d_vlogits = np.where(active_res[:, None], d_vlogits, zero)
                grads["W_out"] += s_final.T @ d_vlogits
                grads["b_out"] += d_vlogits.sum(axis=0)
                ds += d_vlogits @ p["W_out"].T

                coeff = np.where(has_hit, -float(cfg.pointer_aux_weight) / (denom * p_c_true), 0.0).astype(dt)
                dw = (coeff[:, None] * hit_mask).reshape(n_q, n_s, max_l)
            else:
                inv_n_pt = np.where(valid, -w_hard / (denom * p_true), 0.0).astype(dt)
                pv_y = p_vocab[rows, y_safe]
                if not cfg.pointer_only:
                    d_pv_y = inv_n_pt * (one - ptr_gate)
                    d_vlogits = -(d_pv_y * pv_y)[:, None] * p_vocab
                    d_vlogits[rows[valid], y_safe[valid]] += (d_pv_y * pv_y)[valid]
                    if w_soft > 0.0 and t_probs is not None:
                        d_vlogits += (dt(w_soft / denom) * (p_vocab - t_probs.astype(dt, copy=False)))
                    d_vlogits = np.where(valid[:, None], d_vlogits, zero)
                    if active_res is not None:
                        d_vlogits = np.where(active_res[:, None], d_vlogits, zero)
                    grads["W_out"] += s_final.T @ d_vlogits
                    grads["b_out"] += d_vlogits.sum(axis=0)
                    ds += d_vlogits @ p["W_out"].T

                    d_gate = inv_n_pt * (p_copy[rows, y_safe] - pv_y)
                    d_gate_raw = np.where(
                        valid & pc["has_any_leaf"], d_gate * ptr_gate * (one - ptr_gate), zero,
                    )
                    grads["w_ptr_gate"] += s_final.T @ d_gate_raw
                    grads["b_ptr_gate"][0] += dt(d_gate_raw.sum())
                    ds += d_gate_raw[:, None] * p["w_ptr_gate"][None, :]

                dw = ((inv_n_pt * ptr_gate)[:, None] * hit_mask).reshape(n_q, n_s, max_l)

            a_tree = pc["a_tree"]
            a_local = pc["a_local"]
            inv_sqrt_d = dt(1.0 / np.sqrt(float(d)))

            d_a_tree = np.sum(dw * a_local, axis=-1)
            dot_tree = np.sum(d_a_tree * a_tree, axis=-1, keepdims=True)
            d_tree_scores = np.where(pc["tree_mask"], a_tree * (d_a_tree - dot_tree), zero)
            grads["rec_tree"][0] += dt(np.sum(-d_tree_scores * rec_mat))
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
            d_leaf_scores = np.where(pc["leaf_mask"], a_local * (d_a_local - dot_local), zero)
            d_ls_flat = d_leaf_scores.reshape(n_q, n_s * max_l)
            d_q_ptr = (d_ls_flat @ pc["k_leaf"].reshape(n_s * max_l, d)) * inv_sqrt_d
            d_k_leaf = (d_ls_flat.T @ pc["q_ptr"]).reshape(n_s, max_l, d) * inv_sqrt_d
            grads["Wq_ptr"] += s_final.T @ d_q_ptr
            ds += d_q_ptr @ p["Wq_ptr"].T
            grads["Wk_ptr"] += h_all.reshape(n_s * max_l, d).T @ d_k_leaf.reshape(n_s * max_l, d)
            dh_all_ext += (d_k_leaf.reshape(n_s * max_l, d) @ p["Wk_ptr"].T).reshape(n_s, max_l, d)
        else:
            if w_soft > 0.0 and t_probs is not None:
                d_vlogits = p_vocab - dt(w_soft) * t_probs.astype(dt, copy=False)
                d_vlogits[rows[valid], y_safe[valid]] -= dt(w_hard)
            else:
                d_vlogits = p_vocab.copy()
                d_vlogits[rows[valid], y_safe[valid]] -= one
            d_vlogits = np.where(valid[:, None], d_vlogits, zero)
            if denom != 1.0:
                d_vlogits /= dt(denom)
            if active_res is not None:
                d_vlogits = np.where(active_res[:, None], d_vlogits, zero)
            grads["W_out"] += s_final.T @ d_vlogits
            grads["b_out"] += d_vlogits.sum(axis=0)
            ds += d_vlogits @ p["W_out"].T

        ds, dg_out, db_out = _layernorm_bwd(ds, cache["ln_out_cache"], p["ln_out_g"])
        grads["ln_out_g"] += dg_out
        grads["ln_out_b"] += db_out

        # Multi-hop shared-KV + optional Section + optional Local Leaf backward
        sec_mat = cache.get("sec_mat")
        dsec_mat = None if sec_mat is None else np.zeros_like(sec_mat)
        p_to_g = cache.get("p_to_g")
        has_sec_prior = cache.get("has_sec_prior")
        sec_rec = cache.get("sec_rec")

        use_deep_local = bool(cfg.deep_local_layers and cfg.enable_local_attn)
        use_topdown = bool(getattr(cfg, "enable_topdown_plan", False) and cache.get("td_anchor_cache") is not None)
        td_ac = cache.get("td_anchor_cache")
        plan_q = td_ac["plan_q"] if (use_topdown and td_ac is not None) else None
        has_plan_q = td_ac["has_plan_q"] if (use_topdown and td_ac is not None) else None
        dplan_q = np.zeros((n_q, d), dtype=dt) if use_topdown else None
        dh_cur = np.zeros_like(h_all) if use_deep_local else None
        for r in range(cfg.num_hops - 1, -1, -1):
            if use_deep_local and dh_cur is not None and (r + 1 < cfg.num_hops):
                ds += dh_cur[q_seg, doc["q_loc"]]
                dh_cur[q_seg, doc["q_loc"]] = zero
            hc = cache["hop_caches"][r]
            s_norm1 = hc["s_norm1"]
            q_proj = hc["q_proj"]
            q_hnd = hc["q_hnd"]
            k_all = hc["k_all"]
            v_all = hc["v_all"]
            full_attn = hc["full_attn"]
            attn_p = hc["attn_p"]
            attn_loc = hc["attn_loc"]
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

            drop_ff_mask = hc.get("drop_ff_mask")
            ds_ff = ds * drop_ff_mask if drop_ff_mask is not None else ds
            grads[f"W2_{r}"] += ff_h.T @ ds_ff
            grads[f"b2_{r}"] += ds_ff.sum(axis=0)
            dff_h = ds_ff @ p[f"W2_{r}"].T
            if getattr(cfg, "ff_act", "tanh") == "silu":
                ff_pre = hc["ff_pre"]
                sig_ff = _sigmoid(ff_pre).astype(dt, copy=False)
                dff_pre = (dff_h * sig_ff * (one + ff_pre * (one - sig_ff))).astype(dt, copy=False)
            else:
                dff_pre = dff_h * (one - ff_h * ff_h)
            grads[f"W1_{r}"] += s_norm2.T @ dff_pre
            grads[f"b1_{r}"] += dff_pre.sum(axis=0)
            ds_norm2 = dff_pre @ p[f"W1_{r}"].T
            ds_mid_ln, dg2, db2 = _layernorm_bwd(ds_norm2, hc["ln2_cache"], p[f"ln2_g_{r}"])
            grads[f"ln2_g_{r}"] += dg2
            grads[f"ln2_b_{r}"] += db2
            ds_mid = ds + ds_mid_ln

            drop_attn_mask = hc.get("drop_attn_mask")
            ds_u = ds_mid * drop_attn_mask if drop_attn_mask is not None else ds_mid
            grads[f"Wo_{r}"] += m_flat.T @ ds_u
            grads[f"bo_{r}"] += ds_u.sum(axis=0)
            dm_heads = (ds_u @ wo.T).reshape(n_q, h, dk)
            dm_hnd = dm_heads.transpose(1, 0, 2)  # (H, N, dk)

            # Fast batched BLAS backward for prior passages
            d_attn_p = np.matmul(dm_hnd, v_all.swapaxes(-1, -2)).transpose(1, 0, 2)  # (N, H, S)
            dv_all = np.matmul(attn_p.transpose(1, 2, 0), dm_hnd)  # (H, S, dk)

            dot = np.sum(d_attn_p * attn_p, axis=-1, keepdims=True)
            d_attn_loc = None
            d_attn_prev_loc = None
            attn_prev_loc = hc.get("attn_prev_loc")
            if cfg.enable_local_attn and attn_loc is not None and hc["v_loc_all"] is not None:
                v_loc_all_r = hc["v_loc_all"]  # (S, H, L, dk)
                d_al_hnl = np.zeros((h, n_q, max_l), dtype=dt)
                for s_i, (a_i, b_i) in enumerate(seg_slices):
                    if b_i > a_i:
                        d_al_hnl[:, a_i:b_i, :] = np.matmul(
                            dm_hnd[:, a_i:b_i, :], v_loc_all_r[s_i].swapaxes(-1, -2),
                        )
                d_attn_loc = d_al_hnl.transpose(1, 0, 2)
                dot = dot + np.sum(d_attn_loc * attn_loc, axis=-1, keepdims=True)
                if use_prev_leaves and attn_prev_loc is not None and prev_seg is not None:
                    d_ap_hnl = np.zeros((h, n_q, max_l), dtype=dt)
                    for s_i, (a_i, b_i) in enumerate(seg_slices):
                        if s_i > 0 and b_i > a_i:
                            d_ap_hnl[:, a_i:b_i, :] = np.matmul(
                                dm_hnd[:, a_i:b_i, :], v_loc_all_r[s_i - 1].swapaxes(-1, -2),
                            )
                    d_attn_prev_loc = d_ap_hnl.transpose(1, 0, 2)
                    dot = dot + np.sum(d_attn_prev_loc * attn_prev_loc, axis=-1, keepdims=True)

            d_scores = np.where(hc["active_mask"], attn_p * (d_attn_p - dot), zero)
            d_null = full_attn[:, :, -1:] * (zero - dot)

            grads[f"null_{r}"] += d_null.sum(axis=(0, 2))
            grads[f"rec_{r}"] += np.sum(-d_scores * rec_mat[:, None, :], axis=(0, 2))

            ds_hns = d_scores.transpose(1, 0, 2)  # (H, N, S)
            dq_proj = (np.matmul(ds_hns, k_all) * scale).transpose(1, 0, 2)  # (N, H, dk)
            dk_all = np.matmul(ds_hns.swapaxes(-1, -2), q_hnd) * scale  # (H, S, dk)

            # Level-2 Section prior backward (BLAS matmul instead of np.add.at)
            k_sec_r = hc.get("k_sec_r")
            if k_sec_r is not None and sec_mat is not None and dsec_mat is not None and p_to_g is not None and has_sec_prior is not None and sec_rec is not None:
                n_g = sec_mat.shape[0]
                d_sp_masked = np.where(has_sec_prior[:, None, :], dt(cfg.section_prior) * d_scores, zero)
                pg_mat = np.zeros((n_s, n_g), dtype=dt)
                pg_mat[np.arange(n_s), p_to_g] = one
                d_sec_scores = d_sp_masked @ pg_mat  # (N, H, G)
                grads[f"rec_{r}"] += np.sum(-d_sec_scores * sec_rec[:, None, :], axis=(0, 2))
                ds_hng = d_sec_scores.transpose(1, 0, 2)  # (H, N, G)
                dq_proj += (np.matmul(ds_hng, k_sec_r) * scale).transpose(1, 0, 2)
                dk_sec = np.matmul(ds_hng.swapaxes(-1, -2), q_hnd) * scale  # (H, G, dk)
                dk_sec_flat = dk_sec.transpose(1, 0, 2).reshape(n_g, d)
                if cfg.symmetric_qk:
                    grads[f"Wq_{r}"] += sec_mat.T @ dk_sec_flat
                elif cfg.shared_tree_kv:
                    grads["Wk_tree"] += sec_mat.T @ dk_sec_flat
                else:
                    grads[f"Wk_{r}"] += sec_mat.T @ dk_sec_flat
                dsec_mat += dk_sec_flat @ wk.T

            # Within-passage (and optional immediately prior passage) causal leaf backward
            # Zero-copy per-segment BLAS (eliminates 4D outer products + np.add.at: ~50x faster!)
            if cfg.enable_local_attn and attn_loc is not None and d_attn_loc is not None and hc["k_loc_all"] is not None:
                k_loc_all_r = hc["k_loc_all"]  # (S, H, L, dk)
                d_loc_scores = np.where(local_mask[:, None, :], attn_loc * (d_attn_loc - dot), zero)
                grads[f"loc_rec_{r}"] += np.sum(-d_loc_scores * local_rec[:, None, :], axis=(0, 2))
                d_ls_hnl = d_loc_scores.transpose(1, 0, 2)  # (H, N, L)
                al_hnl = attn_loc.transpose(1, 0, 2)  # (H, N, L)
                dq_loc_hnd = np.zeros((h, n_q, dk), dtype=dt)
                dk_loc_shld = np.zeros((n_s, h, max_l, dk), dtype=dt)
                dv_loc_shld = np.zeros((n_s, h, max_l, dk), dtype=dt)
                for s_i, (a_i, b_i) in enumerate(seg_slices):
                    if b_i > a_i:
                        dls_s = d_ls_hnl[:, a_i:b_i, :]  # (H, n_s, L)
                        dq_loc_hnd[:, a_i:b_i, :] = np.matmul(dls_s, k_loc_all_r[s_i])
                        dk_loc_shld[s_i] += np.matmul(dls_s.swapaxes(-1, -2), q_hnd[:, a_i:b_i, :])
                        dv_loc_shld[s_i] += np.matmul(al_hnl[:, a_i:b_i, :].swapaxes(-1, -2), dm_hnd[:, a_i:b_i, :])
                if use_prev_leaves and attn_prev_loc is not None and d_attn_prev_loc is not None and prev_seg is not None and prev_loc_mask is not None and prev_loc_rec is not None:
                    d_prev_scores = np.where(prev_loc_mask[:, None, :], attn_prev_loc * (d_attn_prev_loc - dot), zero)
                    grads[f"loc_rec_{r}"] += np.sum(-d_prev_scores * prev_loc_rec[:, None, :], axis=(0, 2))
                    d_ps_hnl = d_prev_scores.transpose(1, 0, 2)
                    ap_hnl = attn_prev_loc.transpose(1, 0, 2)
                    for s_i, (a_i, b_i) in enumerate(seg_slices):
                        if s_i > 0 and b_i > a_i:
                            dps_s = d_ps_hnl[:, a_i:b_i, :]
                            dq_loc_hnd[:, a_i:b_i, :] += np.matmul(dps_s, k_loc_all_r[s_i - 1])
                            dk_loc_shld[s_i - 1] += np.matmul(dps_s.swapaxes(-1, -2), q_hnd[:, a_i:b_i, :])
                            dv_loc_shld[s_i - 1] += np.matmul(ap_hnl[:, a_i:b_i, :].swapaxes(-1, -2), dm_hnd[:, a_i:b_i, :])
                dq_proj += dq_loc_hnd.transpose(1, 0, 2) * scale
                dk_loc_all = (dk_loc_shld * scale).transpose(0, 2, 1, 3).reshape(n_s, max_l, d)
                dv_loc_all = dv_loc_shld.transpose(0, 2, 1, 3).reshape(n_s, max_l, d)
                h_src = hc["h_loc_in"] if (use_deep_local and hc.get("h_loc_in") is not None) else h_all
                h_flat = h_src.reshape(n_s * max_l, d)
                dkl_flat = dk_loc_all.reshape(n_s * max_l, d)
                dvl_flat = dv_loc_all.reshape(n_s * max_l, d)
                if cfg.symmetric_qk:
                    grads[f"Wq_{r}"] += h_flat.T @ dkl_flat
                elif cfg.shared_tree_kv:
                    grads["Wk_tree"] += h_flat.T @ dkl_flat
                else:
                    grads[f"Wk_{r}"] += h_flat.T @ dkl_flat
                if cfg.shared_tree_kv:
                    grads["Wv_tree"] += h_flat.T @ dvl_flat
                else:
                    grads[f"Wv_{r}"] += h_flat.T @ dvl_flat
                dh_loc_step = (dkl_flat @ wk.T + dvl_flat @ wv.T).reshape(n_s, max_l, d)
                if use_deep_local and dh_cur is not None:
                    dh_cur += dh_loc_step
                else:
                    dh_all_ext += dh_loc_step

            dq_flat = dq_proj.reshape(n_q, d)
            dk_flat = dk_all.transpose(1, 0, 2).reshape(n_s, d)
            dv_flat = dv_all.transpose(1, 0, 2).reshape(n_s, d)

            grads[f"Wq_{r}"] += s_norm1.T @ dq_flat
            if use_topdown and plan_q is not None and has_plan_q is not None and dplan_q is not None:
                dq_plan = np.where(has_plan_q[:, None], dq_flat, zero)
                grads[f"W_td_q_{r}"] += plan_q.T @ dq_plan
                dplan_q += dq_plan @ p[f"W_td_q_{r}"].T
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

        if use_deep_local and dh_cur is not None:
            dh_all_ext += dh_cur

        # Backprop from Level-2 Sections into c_mat
        if dsec_mat is not None and cache.get("sec_cache") is not None:
            if cache.get("sec_spans") is not None:
                dc_mat += self._build_sections_spans_bwd(dsec_mat, cache["sec_cache"], grads)
            else:
                dc_mat += self._build_sections_bwd(dsec_mat[None, :, :], cache["sec_cache"], grads)[0]

        # Backprop through Active Level-2 Macro Planner (top-down anchor + query demand + JEPA macro prediction)
        if use_topdown and td_ac is not None and dplan_q is not None and cache.get("macro_cache") is not None:
            s_init_c = td_ac["s_init"]
            u_td_c = td_ac["u_td"]
            g_td_c = td_ac["g_td"]
            hp_q = td_ac["has_plan_q"]
            ds_act = np.where(hp_q[:, None], ds, zero)
            du_td = ds_act * g_td_c
            dg_td = ds_act * u_td_c
            da_td = du_td * (one - u_td_c * u_td_c)
            dz_td = dg_td * g_td_c * (one - g_td_c)

            grads["W_td_s"] += td_ac["plan_q"].T @ da_td
            grads["b_td_s"] += da_td.sum(axis=0)
            grads["W_td_gs"] += s_init_c.T @ dz_td
            grads["W_td_gp"] += td_ac["plan_q"].T @ dz_td
            grads["b_td_g"] += dz_td.sum(axis=0)

            ds = ds + dz_td @ p["W_td_gs"].T
            dplan_q += da_td @ p["W_td_s"].T + dz_td @ p["W_td_gp"].T

            dplan_vec = np.zeros((n_s, d), dtype=dt)
            np.add.at(dplan_vec, q_seg, dplan_q)
            dplan_vec[0] = zero

            mc = cache["macro_cache"]
            macro_w = float(getattr(cfg, "macro_pred_weight", 0.0))
            if macro_w > 0.0 and n_s > 1:
                a_m = mc["plan_vec"][1:].astype(np.float64)
                b_m = c_mat[1:].astype(np.float64)  # stop-gradient target!
                a_norm = np.maximum(np.linalg.norm(a_m, axis=-1, keepdims=True), 1e-8)
                b_norm = np.maximum(np.linalg.norm(b_m, axis=-1, keepdims=True), 1e-8)
                a_hat = a_m / a_norm
                b_hat = b_m / b_norm
                cos_m = np.sum(a_hat * b_hat, axis=-1, keepdims=True)
                macro_loss = float(np.mean(1.0 - cos_m))
                loss += macro_w * macro_loss
                m_scale = macro_w * (float(n_valid) if sum_loss else 1.0) / float(n_s - 1)
                d_a_m = -m_scale * (b_hat - cos_m * a_hat) / a_norm
                dplan_vec[1:] += d_a_m.astype(dt, copy=False)

            dplan_raw, dg_pl, db_pl = _layernorm_bwd(dplan_vec, mc["ln_plan_cache"], p["ln_plan_g"])
            grads["ln_plan_g"] += dg_pl
            grads["ln_plan_b"] += db_pl
            grads["W_plan"] += mc["p_macro"].T @ dplan_raw
            grads["b_plan"] += dplan_raw.sum(axis=0)
            dp_macro_ext = dplan_raw @ p["W_plan"].T

            if n_s > 1:
                p_macro_c = mc["p_macro"]
                u_mp_c = mc["u_mp"]
                g_mp_c = mc["g_mp"]
                dh_next = np.zeros(d, dtype=dt)
                for p_i in range(n_s - 1, 0, -1):
                    dh_t = dp_macro_ext[p_i] + dh_next
                    h_prev = p_macro_c[p_i - 1]
                    x_prev = c_mat[p_i - 1]
                    u_i = u_mp_c[p_i]
                    g_i = g_mp_c[p_i]
                    du_i = dh_t * g_i
                    dg_i = dh_t * (x_prev + u_i - h_prev)
                    dpre_u = du_i * (one - u_i * u_i)
                    dpre_g = dg_i * g_i * (one - g_i)
                    grads["W_mp_x"] += np.outer(x_prev, dpre_u)
                    grads["W_mp_h"] += np.outer(h_prev, dpre_u)
                    grads["b_mp_u"] += dpre_u
                    grads["W_mg_x"] += np.outer(x_prev, dpre_g)
                    grads["W_mg_h"] += np.outer(h_prev, dpre_g)
                    grads["b_mg"] += dpre_g
                    dc_mat[p_i - 1] += dh_t * g_i + dpre_u @ p["W_mp_x"].T + dpre_g @ p["W_mg_x"].T
                    dh_next = dh_t * (one - g_i) + dpre_u @ p["W_mp_h"].T + dpre_g @ p["W_mg_h"].T

        # Backprop through passage LayerNorm & optional prev_passage link
        dc_linked, dg_c, db_c = _layernorm_bwd(dc_mat, cache["ln_c_cache"], p["ln_c_g"])
        grads["ln_c_g"] += dg_c
        grads["ln_c_b"] += db_c

        if cfg.enable_prev_link and cache["prev_cache"] is not None:
            pvc = cache["prev_cache"]
            dc_act = np.where(pvc["has_prev"][:, None], dc_linked, zero)
            u_prev = pvc["u_prev"]
            g_prev = pvc["g_prev"]
            du_prev = dc_act * g_prev
            dg_prev = dc_act * u_prev
            da_prev = du_prev * (one - u_prev * u_prev)
            dz_prev = dg_prev * g_prev * (one - g_prev)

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
        np.add.at(dh_all_ext, (q_seg, doc["q_loc"]), ds)
        self._encode_segments_bwd(dh_all_ext, dc_raw, None, cache["seg_enc_cache"], grads)
        return loss, grads

    def fit_documents(
        self,
        docs: Sequence[Sequence[int]],
        *,
        base_logits_list: Optional[Sequence[np.ndarray]] = None,
        chunk_ids_list: Optional[Sequence[Sequence[int]]] = None,
        teacher_probs_list: Optional[Sequence[Optional[np.ndarray]]] = None,
        teacher_weights: Optional[Sequence[float]] = None,
        epochs: int = 8,
        docs_per_step: int = 8,
        max_tokens_per_step: int = 0,
        num_workers: int = 1,
        seed: Optional[int] = None,
        cosine_lr: bool = True,
        warmup_steps: int = 0,
        use_gpu: bool = False,
        log_every: int = 0,
    ) -> List[float]:
        """Train directly on full documents via shared-KV encoding + optional GPU / no-GIL threads."""
        if use_gpu:
            if base_logits_list is not None or chunk_ids_list is not None:
                raise NotImplementedError("use_gpu=True does not yet support base_logits_list or chunk_ids_list")
            from .memory_tree_gpu import get_memory_tree_gpu_trainer

            trainer = get_memory_tree_gpu_trainer()
            if trainer is None:
                raise RuntimeError("use_gpu=True requested but no OpenCL GPU accelerator is available")
            return trainer.fit_documents_gpu(
                self,
                docs,
                teacher_probs_list=teacher_probs_list,
                teacher_weights=teacher_weights,
                epochs=epochs,
                docs_per_step=docs_per_step,
                max_tokens_per_step=max_tokens_per_step,
                seed=seed,
                cosine_lr=cosine_lr,
                warmup_steps=warmup_steps,
                log_every=log_every,
            )

        prepared = []
        for i, d_toks in enumerate(docs):
            b_log = None if base_logits_list is None else base_logits_list[i]
            c_ids = None if chunk_ids_list is None else chunk_ids_list[i]
            t_prb = None if teacher_probs_list is None else teacher_probs_list[i]
            t_wt = 1.0 if (t_prb is not None and teacher_weights is None) else (0.0 if teacher_weights is None else float(teacher_weights[i]))
            item = self._prepare_document(
                d_toks, base_logits=b_log, chunk_ids=c_ids,
                teacher_probs=t_prb, teacher_weight=t_wt,
            )
            if item is not None:
                prepared.append(item)
        if not prepared:
            return []
        base_seed = self.config.seed if seed is None else int(seed)
        rng = np.random.default_rng(base_seed)
        history: List[float] = []
        step_size = max(int(docs_per_step), 1)
        workers = max(int(num_workers), 1)
        param_names = list(self.params.keys())
        use_dropout = self.config.dropout > 0.0
        wu_steps = max(int(warmup_steps), 0)
        steps_per_ep = max((len(prepared) + step_size - 1) // step_size, 1)
        total_steps = max(epochs * steps_per_ep, 1)

        # Pre-allocate one reusable gradient dict per worker (eliminates per-doc malloc/free!)
        worker_bufs: List[Dict[str, np.ndarray]] = [
            {name: np.zeros_like(self.params[name]) for name in param_names}
            for _ in range(workers)
        ]

        def _shard_grad(args_w: Tuple[int, List[int], int]) -> Tuple[int, float]:
            w_id, shard_idx, step_seed = args_w
            g_buf = worker_bufs[w_id]
            for name in param_names:
                g_buf[name].fill(0)
            s_toks = 0
            s_loss = 0.0
            for bi in shard_idx:
                doc = prepared[bi]
                drng = np.random.default_rng((step_seed + bi * 131) & 0x7FFFFFFF) if use_dropout else None
                _, cache = self._forward_document(doc, dropout_rng=drng)
                loss_d, _ = self._backward_document(cache, out_grads=g_buf, sum_loss=True)
                n_t = int(doc.get("N_valid", doc["N"]))
                s_toks += n_t
                s_loss += loss_d * float(n_t)
            return s_toks, s_loss

        pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        step_global = 0
        try:
            for ep in range(epochs):
                if cosine_lr and epochs > 1:
                    ep_lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / float(epochs - 1)))
                else:
                    ep_lr_scale = 1.0
                order = rng.permutation(len(prepared))
                ep_losses = []
                for start in range(0, len(order), step_size):
                    if wu_steps > 0:
                        if step_global < wu_steps:
                            lr_scale = float(step_global + 1) / float(wu_steps)
                        elif cosine_lr:
                            rem = max(total_steps - wu_steps - 1, 1)
                            frac = min(float(step_global - wu_steps) / float(rem), 1.0)
                            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac))
                        else:
                            lr_scale = 1.0
                    else:
                        lr_scale = ep_lr_scale
                    step_seed = (base_seed * 1000003 + step_global * 9176) & 0x7FFFFFFF
                    batch_idx = [int(i) for i in order[start : start + step_size]]
                    n_active = min(workers, len(batch_idx))
                    if pool is not None and n_active > 1:
                        shards = [(w, batch_idx[w::n_active], step_seed) for w in range(n_active)]
                        results_w = list(pool.map(_shard_grad, shards))
                    else:
                        n_active = 1
                        results_w = [_shard_grad((0, batch_idx, step_seed))]
                    tot_toks = sum(r[0] for r in results_w)
                    tot_loss = sum(r[1] for r in results_w)
                    if tot_toks > 0:
                        acc_grads = worker_bufs[0]
                        for w in range(1, n_active):
                            wb = worker_bufs[w]
                            for name in param_names:
                                acc_grads[name] += wb[name]
                        inv_t = self._dtype(1.0 / float(tot_toks))
                        for name in param_names:
                            acc_grads[name] *= inv_t
                        self._adam_step(acc_grads, lr_scale=lr_scale)
                        ep_losses.append(tot_loss / float(tot_toks))
                    step_global += 1
                if ep_losses:
                    history.append(float(np.mean(ep_losses)))
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        return history

    def predict_document_probs(
        self,
        doc_tokens: Sequence[int],
        *,
        base_logits: Optional[np.ndarray] = None,
        chunk_ids: Optional[Sequence[int]] = None,
        coarse_k: Optional[int] = None,
        section_k: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(probs[N, V], q_pos[N])`` over all valid causal positions in one document."""
        doc = self._prepare_document(doc_tokens, base_logits=base_logits, chunk_ids=chunk_ids)
        if doc is None:
            return np.zeros((0, self.vocab_size), dtype=self._dtype), np.zeros(0, dtype=np.int64)
        orig_cfg = self.config
        if coarse_k is not None or section_k is not None:
            self.config = replace(
                orig_cfg,
                coarse_k=orig_cfg.coarse_k if coarse_k is None else int(coarse_k),
                section_k=orig_cfg.section_k if section_k is None else int(section_k),
            )
        try:
            probs, _ = self._forward_document(doc)
            valid = doc["q_tgt"] > 0
            return probs[valid], doc["q_pos"][valid]
        finally:
            self.config = orig_cfg

    def extract_perceptual_signals(
        self, doc_tokens: Sequence[int], *, chunk_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, np.ndarray]:
        """Expose the causal encoder features without requiring an output head."""
        return self.extract_document_signals(doc_tokens, chunk_ids=chunk_ids, perceptual_only=True)

    def extract_document_signals(
        self,
        doc_tokens: Sequence[int],
        *,
        base_logits: Optional[np.ndarray] = None,
        chunk_ids: Optional[Sequence[int]] = None,
        perceptual_only: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Extract strictly causal internal neural representations & tree signals for one document.

        All returned arrays are aligned with ``q_pos`` (length ``N <= T - 1``) and depend
        strictly on prefix tokens ``0..pos`` (zero future leakage):
          - ``probs`` (N, V), ``logits`` (N, V) (exact log-probs matching ``probs``)
          - ``s_final`` (N, d): final contextual hidden state before output readout
          - ``prev_passage`` (N, d): most recent completed passage summary ``c_mat[qs - 1]``
          - ``has_prev_passage`` (N,) bool
          - ``retrieved_mem`` (N, d): last-hop retrieved tree memory vector ``m_flat``
          - ``abstain_mass`` (N,): last-hop mean null-slot abstain weight across heads
          - ``base_entropy`` (N,): Shannon entropy of ``probs``
          - ``tree_shift`` (N,): causal cosine jump ``1 - cos(s_final, prev_passage)``

        When perceptual_only is true, skip decoding and omit probs, logits and base_entropy.
        """
        doc = self._prepare_document(doc_tokens, base_logits=base_logits, chunk_ids=chunk_ids)
        d = self.config.dim
        if doc is None:
            signals = {
                "q_pos": np.zeros(0, dtype=np.int64),
                "s_final": np.zeros((0, d), dtype=np.float32),
                "prev_passage": np.zeros((0, d), dtype=np.float32),
                "has_prev_passage": np.zeros(0, dtype=bool),
                "retrieved_mem": np.zeros((0, d), dtype=np.float32),
                "abstain_mass": np.zeros(0, dtype=np.float32),
                "tree_shift": np.zeros(0, dtype=np.float32),
            }
            if not perceptual_only:
                signals.update(
                    probs=np.zeros((0, self.vocab_size), dtype=np.float32),
                    logits=np.zeros((0, self.vocab_size), dtype=np.float32),
                    base_entropy=np.zeros(0, dtype=np.float32),
                )
            return signals
        probs, cache = self._forward_document(doc, perceptual_only=perceptual_only)
        s_final = np.asarray(cache["s_final"], dtype=np.float32)
        c_mat = np.asarray(cache["c_mat"], dtype=np.float32)
        q_seg = doc["q_seg"]
        n_q = len(q_seg)

        has_prev = q_seg > 0
        prev_passage = np.zeros((n_q, d), dtype=np.float32)
        if np.any(has_prev):
            prev_passage[has_prev] = c_mat[q_seg[has_prev] - 1]

        hop_caches = cache.get("hop_caches") or []
        if hop_caches:
            last_hc = hop_caches[-1]
            retrieved_mem = np.asarray(last_hc["m_flat"], dtype=np.float32)
            full_attn = np.asarray(last_hc["full_attn"], dtype=np.float32)
            abstain_mass = full_attn[:, :, -1].mean(axis=1).astype(np.float32)
        else:
            retrieved_mem = np.zeros((n_q, d), dtype=np.float32)
            abstain_mass = np.ones(n_q, dtype=np.float32)

        # Strictly causal topic/stage shift: 1 - cos(s_final, prev_passage) when a prior passage exists
        tree_shift = np.zeros(n_q, dtype=np.float32)
        if np.any(has_prev):
            sf_n = np.linalg.norm(s_final[has_prev], axis=-1)
            pp_n = np.linalg.norm(prev_passage[has_prev], axis=-1)
            denom = np.maximum(sf_n * pp_n, 1e-8)
            cos = np.sum(s_final[has_prev] * prev_passage[has_prev], axis=-1) / denom
            tree_shift[has_prev] = np.clip(1.0 - cos, 0.0, 2.0).astype(np.float32)

        mc = cache.get("macro_cache")
        plan_mat = np.asarray(mc["plan_vec"], dtype=np.float32) if (mc is not None and mc.get("plan_vec") is not None) else np.zeros_like(c_mat)
        signals = {
            "q_pos": doc["q_pos"].copy(),
            "s_final": s_final.copy(),
            "prev_passage": prev_passage,
            "has_prev_passage": has_prev.copy(),
            "retrieved_mem": retrieved_mem.copy(),
            "abstain_mass": abstain_mass,
            "tree_shift": tree_shift,
            "c_mat": c_mat.copy(),
            "plan_mat": plan_mat.copy(),
            "sec_spans": cache.get("sec_spans"),
            "stage_surprise": cache.get("stage_surprise"),
        }
        if not perceptual_only:
            p32 = np.asarray(probs, dtype=np.float32)
            logits = np.log(np.maximum(p32, 1e-12)).astype(np.float32)
            signals.update(probs=p32, logits=logits, base_entropy=-np.sum(p32 * logits, axis=-1))
        return signals

    def predict_next_probs(
        self,
        prefix_tokens: Sequence[int],
        *,
        base_logits: Optional[np.ndarray] = None,
        chunk_ids: Optional[Sequence[int]] = None,
        coarse_k: Optional[int] = None,
        section_k: Optional[int] = None,
        plan_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return next-token probability vector ``(V,)`` at the end of ``prefix_tokens``.

        Strictly causal and O(1) query cost: segments ``prefix_tokens`` once and
        runs multi-hop tree attention + pointer only at the final token position.
        """
        cfg = self.config
        arr = np.asarray(prefix_tokens, dtype=np.int64).reshape(-1)
        t_len = len(arr)
        if t_len == 0:
            if base_logits is not None:
                b = np.asarray(base_logits, dtype=np.float64).reshape(-1)
                return _softmax(b[None, :])[0]
            return np.full(self.vocab_size, 1.0 / float(self.vocab_size), dtype=np.float64)
        c_arr = None if chunk_ids is None else np.asarray(chunk_ids, dtype=np.int64).reshape(-1)
        if c_arr is not None and len(c_arr) != t_len:
            raise ValueError("chunk_ids length must match prefix_tokens length")
        raw_segs = segment_token_stream(
            arr, boundary_ids=cfg.boundary_ids, chunk_size=cfg.chunk_size,
        )
        segs: List[np.ndarray] = []
        for s in raw_segs:
            for st in range(0, len(s), cfg.max_segment_len):
                segs.append(s[st : st + cfg.max_segment_len])
        n_s = len(segs)
        max_l = max(len(s) for s in segs)
        seg_toks = np.zeros((n_s, max_l), dtype=np.int64)
        seg_chunks = np.zeros((n_s, max_l), dtype=np.int64) if c_arr is not None else None
        seg_lens = np.zeros(n_s, dtype=np.int64)
        pos = 0
        for p_idx, s in enumerate(segs):
            slen = len(s)
            seg_toks[p_idx, :slen] = np.clip(s, 0, self.vocab_size - 1)
            if seg_chunks is not None and c_arr is not None:
                seg_chunks[p_idx, :slen] = c_arr[pos : pos + slen]
            seg_lens[p_idx] = slen
            pos += slen

        if cfg.deep_local_layers and cfg.enable_local_attn:
            if cfg.include_prev_leaves and n_s > 1:
                # Recompute deep states over the last (num_hops + 1) passages for exact deep parity
                start_s = max(0, n_s - (cfg.num_hops + 1))
                q_s_list: List[int] = []
                q_l_list: List[int] = []
                q_p_list: List[int] = []
                offset_p = int(seg_lens[:start_s].sum())
                for s_i in range(start_s, n_s):
                    sl = int(seg_lens[s_i])
                    for l_i in range(sl):
                        q_s_list.append(s_i)
                        q_l_list.append(l_i)
                        q_p_list.append(offset_p + l_i)
                    offset_p += sl
                q_seg_arr = np.asarray(q_s_list, dtype=np.int64)
                q_loc_arr = np.asarray(q_l_list, dtype=np.int64)
                q_pos_arr = np.asarray(q_p_list, dtype=np.int64)
                q_tgt_arr = np.ones(len(q_pos_arr), dtype=np.int64)
            else:
                # Upper layers attend to lower-layer states of all tokens in the final passage
                last_len = int(seg_lens[n_s - 1])
                q_seg_arr = np.full(last_len, n_s - 1, dtype=np.int64)
                q_loc_arr = np.arange(last_len, dtype=np.int64)
                q_pos_arr = np.arange(t_len - last_len, t_len, dtype=np.int64)
                q_tgt_arr = np.ones(last_len, dtype=np.int64)
        else:
            q_seg_arr = np.array([n_s - 1], dtype=np.int64)
            q_loc_arr = np.array([seg_lens[n_s - 1] - 1], dtype=np.int64)
            q_pos_arr = np.array([t_len - 1], dtype=np.int64)
            q_tgt_arr = np.array([1], dtype=np.int64)
        diff = q_seg_arr[:, None] - np.arange(n_s, dtype=np.int64)[None, :]
        causal_mask = (diff > 0) & (diff <= cfg.max_prior_passages)
        rec_mat = np.where(causal_mask, np.log(1.0 + np.maximum(diff, 0.0)), 0.0)

        b_slice = None
        if base_logits is not None:
            b_vec = np.asarray(base_logits, dtype=self._dtype).reshape(1, self.vocab_size)
            if len(q_pos_arr) == 1:
                b_slice = b_vec
            else:
                b_slice = np.zeros((len(q_pos_arr), self.vocab_size), dtype=self._dtype)
                b_slice[-1] = b_vec[0]

        loc_idx = np.arange(max_l, dtype=np.int64)[None, :]
        local_mask = loc_idx <= q_loc_arr[:, None]
        local_rec = np.where(
            local_mask, np.log(1.0 + np.maximum(q_loc_arr[:, None] - loc_idx, 0.0)), 0.0,
        )
        prev_seg_arr = np.maximum(q_seg_arr - 1, 0)
        has_prev_seg = q_seg_arr > 0
        prev_lens = seg_lens[prev_seg_arr]
        prev_loc_mask = has_prev_seg[:, None] & (loc_idx < prev_lens[:, None])
        prev_dist = (q_loc_arr[:, None] + prev_lens[:, None] - loc_idx).astype(np.float64)
        prev_loc_rec = np.where(
            prev_loc_mask, np.log(1.0 + np.maximum(prev_dist, 0.0)), 0.0,
        )
        seg_starts = np.searchsorted(q_seg_arr, np.arange(n_s, dtype=np.int64), side="left")
        seg_ends = np.searchsorted(q_seg_arr, np.arange(n_s, dtype=np.int64), side="right")
        seg_slices = [(int(seg_starts[s]), int(seg_ends[s])) for s in range(n_s)]
        doc = {
            "S": n_s,
            "L": max_l,
            "N": len(q_pos_arr),
            "seg_toks": seg_toks,
            "seg_chunks": seg_chunks,
            "seg_lens": seg_lens,
            "seg_slices": seg_slices,
            "q_seg": q_seg_arr,
            "q_loc": q_loc_arr,
            "q_pos": q_pos_arr,
            "q_tgt": q_tgt_arr,
            "causal_mask": causal_mask,
            "rec_mat": rec_mat.astype(self._dtype, copy=False),
            "local_mask": local_mask,
            "local_rec": local_rec.astype(self._dtype, copy=False),
            "prev_seg": prev_seg_arr,
            "prev_loc_mask": prev_loc_mask,
            "prev_loc_rec": prev_loc_rec.astype(self._dtype, copy=False),
            "base_logits": b_slice,
        }
        orig_cfg = self.config
        if coarse_k is not None or section_k is not None:
            self.config = replace(
                orig_cfg,
                coarse_k=orig_cfg.coarse_k if coarse_k is None else int(coarse_k),
                section_k=orig_cfg.section_k if section_k is None else int(section_k),
            )
        try:
            probs, _ = self._forward_document(doc, plan_override=plan_override)
            return probs[-1].astype(np.float64)
        finally:
            self.config = orig_cfg

    @staticmethod
    def sample_next_token(
        probs: np.ndarray,
        *,
        recent_tokens: Sequence[int] = (),
        temperature: float = 0.8,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        bigram_penalty: float = 0.0,
        ban_zero: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """Sample next token cleanly with temperature, top-p nucleus, unigram & bigram repetition guards."""
        p = np.asarray(probs, dtype=np.float64).copy().reshape(-1)
        if ban_zero and len(p) > 1:
            p[0] = 0.0
        if repetition_penalty > 1.0 and len(recent_tokens) > 0:
            for tok in set(int(t) for t in recent_tokens):
                if 0 <= tok < len(p):
                    p[tok] /= float(repetition_penalty)
        if bigram_penalty > 1.0 and len(recent_tokens) >= 2:
            rt = [int(t) for t in recent_tokens]
            last_t = rt[-1]
            bi_followers = {rt[i + 1] for i in range(len(rt) - 1) if rt[i] == last_t}
            for tok in bi_followers:
                if 0 <= tok < len(p):
                    p[tok] /= float(bigram_penalty)
            if len(rt) >= 3:
                prev_t = rt[-2]
                tri_followers = {
                    rt[i + 2] for i in range(len(rt) - 2)
                    if rt[i] == prev_t and rt[i + 1] == last_t
                }
                for tok in tri_followers:
                    if 0 <= tok < len(p):
                        p[tok] /= float(bigram_penalty)
        s = float(p.sum())
        if s <= 1e-12:
            return 1 if len(p) > 1 else 0
        p /= s
        if temperature <= 1e-6:
            return int(np.argmax(p))
        logits = np.log(np.maximum(p, 1e-12)) / float(temperature)
        logits -= logits.max()
        p = np.exp(np.clip(logits, -30.0, 0.0))
        p /= max(float(p.sum()), 1e-12)
        if 0.0 < top_p < 1.0:
            order = np.argsort(-p)
            csum = np.cumsum(p[order])
            cut = int(np.searchsorted(csum, top_p)) + 1
            keep = order[: max(cut, 1)]
            sub = p[keep]
            sub /= max(float(sub.sum()), 1e-12)
            gen = rng or np.random.default_rng()
            return int(keep[int(gen.choice(len(keep), p=sub))])
        gen = rng or np.random.default_rng()
        return int(gen.choice(len(p), p=p))
