"""End-to-End RX 9070 XT GPU-Trained Learnable Gated RC State-Space Policy
(1/2/3-Layer Residual RC + Fast-Weight Delta-Rule Associative State + Dual-Stream Atom/Chunk Input).

Upgrades fixed-decay multi-scale EMA states into a **fully learnable, input- and
state-dependent 1-, 2-, or 3-Layer Residual Gated-RC State-Space Recurrent Network**
with optional:
  1. **Fast-Weight Gated Delta-Rule Associative State** (``fw_dim > 0``, P0-1):
       At each step ``t``, binds the prior Layer-1 context key ``k_t = norm(s1_{t-1} W_k + b_k)``
       to the current value ``v_t = tanh(s1_t W_v + b_v)`` in an in-place associative matrix
       ``M_t in R^{d_m x d_m}`` via a learned decay gate ``lam_t`` and write gate ``eta_t``:
           ``v_old = k_t^T M_{t-1}``
           ``M_t   = lam_t * M_{t-1} + eta_t * (k_t (x) (v_t - lam_t * v_old))``
           ``m_t   = RMSNorm(q_t^T M_t) @ W_fw_out``
       ``fw_dim`` is the total width across ``fw_heads`` independent matrices. Each head
       learns a scalar decay, and the last ``fw_slow_heads`` use ``fw_slow_decay`` bounds.
       OpenCL GPU-BPTT scans one stream and head per workgroup.
  2. **Dual-Stream Multi-Granularity Input** (``chunk_vocab_size > 0``, P0-2 Path A):
       Fuses atomic symbol embeddings ``E[sym]`` with self-discovered ``HierarchicalChunkMemory``
       embeddings ``E_chunk[chunk_idx]`` additively at the input layer (zero external tokenizer).
  3. **1/2/3-Layer Multi-Timescale Residual RC Dynamics** (``num_layers in {1, 2, 3}``, P0-2 Path B):
       Layer-1 fast/mid syntax, Layer-2 slow phrase/discourse, optional Layer-3 ultra-slow
       macro-context, summed into the residual readout ``s1 (+ s2) (+ s3) (+ m_t)``.
       For two layers, ``top_down_rank`` optionally projects the previous upper state
       into the lower input gates and trains both directions through the same BPTT scan.
       ``ffn_dim`` optionally adds a residual SwiGLU transform before the output projection.
  4. **Self-Learned High-tau Slow-Channel Selective Anchor Gating (Task-Agnostic)**:
       Tracks each top-layer channel's learned write gate ``z_ema`` during external observation
       and anchors only high-tau slow channels during ``self_mode``.

Strictly task-agnostic: operates solely on discrete symbol/chunk ID streams with zero
language rules, zero word segmenters, and zero repetition bans.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from opencl_gpu import OpenCLAccelerator

_FW_SLOW_DECAY = (0.90, 0.995)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -16.0, 16.0)))).astype(np.float32, copy=False)


def _sigmoid_scalar(x: float) -> float:
    xc = float(min(max(x, -16.0), 16.0))
    return float(1.0 / (1.0 + math.exp(-xc)))


def _log_softmax_1d(logits: np.ndarray) -> np.ndarray:
    m = float(np.max(logits))
    lse = m + float(np.log(np.sum(np.exp(np.clip(logits - m, -40.0, 0.0))) + 1e-12))
    return (logits - lse).astype(np.float32, copy=False)


def future_origin_interval(available: int, limit: int, index: int) -> tuple[int, int]:
    """Choose a content-independent contiguous sample of forecast origins."""
    count = min(available, limit)
    return index % (available - count + 1), count


def future_observation_targets(table, streams, start, count, spans):
    """Return time-major rows of mean features over inclusive future intervals."""
    pieces = []
    for first, last in spans:
        if first == last:
            features = table[streams[:, start + first:start + first + count].T]
        else:
            width = last - first + 1
            values = table[streams[:, start + first:start + last + count].T]
            sums = np.cumsum(values, axis=0, dtype=np.float32)
            features = sums[width - 1:].copy()
            features[1:] -= sums[:-width]
            features /= width
        pieces.append(features)
    return np.concatenate(pieces, axis=-1).reshape(count * len(streams), -1)


def future_readout_gradient(origin, weights, target, loss_weight, *, update_state):
    """Differentiate half-mean squared error for a fixed-origin linear forecast."""
    residual = (origin @ weights - target) * np.float32(loss_weight / target.size)
    return origin.T @ residual, residual @ weights.T if update_state else None


@dataclass
class LearnableSSMState:
    """Live persistent 1/2/3-layer gated RC + optional fast-weight state modified strictly in-place."""

    s: np.ndarray
    s2: Optional[np.ndarray] = None
    s3: Optional[np.ndarray] = None
    M: Optional[np.ndarray] = None
    M_anchor: Optional[np.ndarray] = None
    r_hat: Optional[np.ndarray] = None
    q_last: Optional[np.ndarray] = None
    steps: int = 0
    s_anchor: Optional[np.ndarray] = None
    slow_anchor_w: Optional[np.ndarray] = None
    z_ema_top: Optional[np.ndarray] = None
    history_tree: Optional[object] = None

    def copy(self) -> "LearnableSSMState":
        return LearnableSSMState(
            s=self.s.copy(),
            s2=self.s2.copy() if self.s2 is not None else None,
            s3=self.s3.copy() if self.s3 is not None else None,
            M=self.M.copy() if self.M is not None else None,
            M_anchor=self.M_anchor.copy() if self.M_anchor is not None else None,
            r_hat=self.r_hat.copy() if self.r_hat is not None else None,
            q_last=self.q_last.copy() if self.q_last is not None else None,
            steps=self.steps,
            s_anchor=self.s_anchor.copy() if self.s_anchor is not None else None,
            slow_anchor_w=self.slow_anchor_w.copy() if self.slow_anchor_w is not None else None,
            z_ema_top=self.z_ema_top.copy() if self.z_ema_top is not None else None,
            history_tree=self.history_tree.copy() if self.history_tree is not None else None,
        )


class LearnableStateSpacePolicy:
    """End-to-end GPU-trained 1/2/3-layer residual gated-RC + fast-weight associative policy."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 512,
        *,
        num_layers: int = 1,
        fw_dim: int = 0,
        fw_heads: int = 1,
        fw_slow_heads: int = 0,
        fw_slow_decay: tuple[float, float] = _FW_SLOW_DECAY,
        top_down_rank: int = 0,
        ffn_dim: int = 0,
        chunk_vocab_size: int = 0,
        bptt_len: int = 48,
        batch_streams: int = 256,
        lr: float = 0.004,
        min_lr_ratio: float = 0.15,
        weight_decay: float = 1e-5,
        grad_clip: float = 1.5,
        slow_anchor_strength: float = 0.42,
        fw_anchor_blend: float = 0.0,
        use_gpu: bool = True,
        seed: int = 42,
    ):
        self.vocab_size = max(int(vocab_size), 2)
        self.embed_dim = max(int(embed_dim), 8)
        self.hidden_dim = max(int(hidden_dim), 32)
        self.num_layers = int(min(max(int(num_layers), 1), 3))
        self.top_down_rank = int(top_down_rank)
        if not 0 <= self.top_down_rank <= self.hidden_dim or (self.top_down_rank and self.num_layers != 2):
            raise ValueError("top_down_rank requires two layers and must fit the hidden width")
        self.W_top_down_in_ = None
        self.W_top_down_out_ = None
        self.ffn_dim = int(ffn_dim)
        if self.ffn_dim < 0:
            raise ValueError("ffn_dim must be nonnegative")
        self.W_ffn_in_ = None
        self.W_ffn_out_ = None
        fw_d = max(int(fw_dim), 0)
        self.fw_heads = int(fw_heads)
        self.fw_slow_heads = int(fw_slow_heads)
        if (self.fw_heads < 1 or fw_d % self.fw_heads or fw_d // self.fw_heads > 64
                or (fw_d == 0 and self.fw_heads != 1)):
            raise ValueError("fw_dim must divide into fw_heads with at most 64 channels per head")
        if not 0 <= self.fw_slow_heads <= (self.fw_heads if fw_d else 0):
            raise ValueError("fw_slow_heads must be within the number of active heads")
        slow_min, slow_max = map(float, fw_slow_decay)
        if not 0.0 <= slow_min < slow_max <= 1.0:
            raise ValueError("fw_slow_decay must satisfy 0 <= min < max <= 1")
        self.fw_slow_decay = (slow_min, slow_max)
        self.fw_dim = fw_d
        self.chunk_vocab_size = max(int(chunk_vocab_size), 0)
        self.bptt_len = max(int(bptt_len), 8)
        self.batch_streams = max(int(batch_streams), 8)
        self.lr = float(lr)
        self.min_lr_ratio = float(np.clip(min_lr_ratio, 0.02, 1.0))
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.slow_anchor_strength = float(np.clip(slow_anchor_strength, 0.0, 0.85))
        self.fw_anchor_blend = float(np.clip(fw_anchor_blend, 0.0, 0.75))
        self.fw_lam_min: float = 0.85
        self.fw_lam_span: float = 0.145
        self.use_gpu = bool(use_gpu)
        self.seed = int(seed)

        # Layer 1 & shared parameters
        self.E_: Optional[np.ndarray] = None       # [V, D]
        self.E_chunk_: Optional[np.ndarray] = None # [C, D] when chunk_vocab_size > 0
        self.W_x_: Optional[np.ndarray] = None     # [D, 3H]
        self.b_x_: Optional[np.ndarray] = None     # [3H]
        self.U_s_: Optional[np.ndarray] = None     # [H, 3H]
        self.b_s_: Optional[np.ndarray] = None     # [3H]
        # Layer 2 parameters (used when num_layers >= 2)
        self.W_x2_: Optional[np.ndarray] = None    # [H, 3H]
        self.b_x2_: Optional[np.ndarray] = None    # [3H]
        self.U_s2_: Optional[np.ndarray] = None    # [H, 3H]
        self.b_s2_: Optional[np.ndarray] = None    # [3H]
        # Layer 3 parameters (used when num_layers >= 3)
        self.W_x3_: Optional[np.ndarray] = None    # [H, 3H]
        self.b_x3_: Optional[np.ndarray] = None    # [3H]
        self.U_s3_: Optional[np.ndarray] = None    # [H, 3H]
        self.b_s3_: Optional[np.ndarray] = None    # [3H]
        # Fast-weight associative memory parameters (used when fw_dim > 0)
        self.W_k_: Optional[np.ndarray] = None     # [H, d_m]
        self.b_k_: Optional[np.ndarray] = None     # [d_m]
        self.W_qvg_: Optional[np.ndarray] = None   # [H, 2*d_m + 2]
        self.b_qvg_: Optional[np.ndarray] = None   # [2*d_m + 2]
        self.W_fw_out_: Optional[np.ndarray] = None  # [d_m, H]
        # Shared residual readout
        self.W_out_: Optional[np.ndarray] = None   # [H, V]
        self.b_out_: Optional[np.ndarray] = None   # [V]
        self.W_future_: Optional[np.ndarray] = None
        self._future_features: Optional[np.ndarray] = None
        self._future_spans: Optional[tuple] = None
        self._future_normalization: Optional[tuple] = None
        self._future_state_scope = "none"

        # Transient runtime & optimizer state (stripped on pickle)
        self._adam_m: Dict[str, np.ndarray] = {}
        self._adam_v: Dict[str, np.ndarray] = {}
        self._adam_t: int = 0
        self.history_forecast = None
        self.W_history_ = None
        self._gpu: Optional[OpenCLAccelerator] = None
        self._gpu_bufs: Dict[str, object] = {}
        self._gpu_bt: Tuple[int, int] = (0, 0)
        self.train_backend: str = "cpu"
        self.vram_allocated_mb: float = 0.0
        self.total_tokens_trained: int = 0
        self.last_loss_: float = 0.0
        self._fitted: bool = False

        # Live persistent node state (modified strictly in-place!)
        self.state: LearnableSSMState = self._make_zero_state()

    @property
    def _param_names(self) -> Tuple[str, ...]:
        names: List[str] = ["E"]
        if self.chunk_vocab_size > 0:
            names.append("E_chunk")
        names.extend(["W_x", "b_x", "U_s", "b_s"])
        if self.num_layers >= 2:
            names.extend(["W_x2", "b_x2", "U_s2", "b_s2"])
        if self.num_layers >= 3:
            names.extend(["W_x3", "b_x3", "U_s3", "b_s3"])
        if self.fw_dim > 0:
            names.extend(["W_k", "b_k", "W_qvg", "b_qvg", "W_fw_out"])
        names.extend(["W_out", "b_out"])
        if self.W_future_ is not None:
            names.append("W_future")
        if self.W_history_ is not None:
            names.append("W_history")
        if self.top_down_rank:
            names.extend(("W_top_down_in", "W_top_down_out"))
        if self.ffn_dim:
            names.extend(("W_ffn_in", "W_ffn_out"))
        return tuple(names)

    def __getstate__(self) -> dict:
        st = self.__dict__.copy()
        st["_adam_m"] = {}
        st["_adam_v"] = {}
        st["_gpu"] = None
        st["_gpu_bufs"] = {}
        st["_gpu_bt"] = (0, 0)
        return st

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "num_layers"):
            self.num_layers = 1
        if not hasattr(self, "fw_dim"):
            self.fw_dim = 0
        self.__dict__.setdefault("fw_heads", 1)
        self.__dict__.setdefault("fw_slow_heads", 0)
        self.__dict__.setdefault("fw_slow_decay", _FW_SLOW_DECAY)
        self.__dict__.setdefault("W_future_", None)
        self.__dict__.setdefault("_future_features", None)
        self.__dict__.setdefault("_future_spans", None)
        self.__dict__.setdefault("_future_normalization", None)
        self.__dict__.setdefault("_future_state_scope", "all" if self.__dict__.get("_future_update_state") else "none")
        self.__dict__.setdefault("history_forecast", None)
        self.__dict__.setdefault("W_history_", None)
        self.__dict__.setdefault("top_down_rank", 0)
        self.__dict__.setdefault("W_top_down_in_", None)
        self.__dict__.setdefault("W_top_down_out_", None)
        self.__dict__.setdefault("ffn_dim", 0)
        self.__dict__.setdefault("W_ffn_in_", None)
        self.__dict__.setdefault("W_ffn_out_", None)
        if not hasattr(self, "chunk_vocab_size"):
            self.chunk_vocab_size = 0
        if not hasattr(self, "min_lr_ratio"):
            self.min_lr_ratio = 0.15
        if not hasattr(self, "slow_anchor_strength"):
            self.slow_anchor_strength = 0.42
        if not hasattr(self, "fw_anchor_blend"):
            self.fw_anchor_blend = 0.0
        if not hasattr(self, "fw_lam_min"):
            self.fw_lam_min = 0.0
            self.fw_lam_span = 1.0
        if not hasattr(self, "vram_allocated_mb"):
            self.vram_allocated_mb = 0.0
        for attr in ("E_chunk_", "W_x3_", "b_x3_", "U_s3_", "b_s3_", "W_k_", "b_k_", "W_qvg_", "b_qvg_", "W_fw_out_"):
            if not hasattr(self, attr):
                setattr(self, attr, None)
        if hasattr(self, "state") and self.state is not None:
            for sattr in ("s3", "M", "M_anchor", "r_hat", "q_last"):
                if not hasattr(self.state, sattr):
                    setattr(self.state, sattr, None)
        self._adam_m = {}
        self._adam_v = {}
        self._gpu = None
        self._gpu_bufs = {}
        self._gpu_bt = (0, 0)

    def close_gpu(self) -> None:
        if self._gpu is not None and self._gpu_bufs:
            for buf in self._gpu_bufs.values():
                self._gpu.release_buffer(buf)
        self._gpu_bufs.clear()
        self._gpu_bt = (0, 0)
        self.vram_allocated_mb = 0.0

    @property
    def fw_head_dim(self) -> int:
        return self.fw_dim // self.fw_heads

    @property
    def _fw_qvg_dim(self) -> int:
        return 2 * self.fw_dim + 3 * self.fw_heads

    @property
    def _fw_matrix_shape(self) -> tuple[int, ...]:
        dims = (self.fw_head_dim, self.fw_head_dim)
        return dims if self.fw_heads == 1 else (self.fw_heads, *dims)

    def _fw_gate_params(self) -> tuple[np.ndarray, np.ndarray]:
        floor = np.zeros(self.fw_heads, dtype=np.float32)
        span = np.ones(self.fw_heads, dtype=np.float32)
        # The last heads retain associations across longer gaps.
        if self.fw_slow_heads:
            slow_min, slow_max = self.fw_slow_decay
            floor[-self.fw_slow_heads:] = slow_min
            span[-self.fw_slow_heads:] = slow_max - slow_min
        return floor, span

    def _step_fast_weight_heads(self, st: LearnableSSMState, kr: np.ndarray, qvg: np.ndarray) -> None:
        heads, d = self.fw_heads, self.fw_head_dim
        matrix = st.M.reshape(heads, d, d)
        k = kr.reshape(heads, d)
        qvg = qvg.reshape(heads, 2 * d + 3)
        q = qvg[:, :d]
        k = k / np.sqrt(np.sum(k * k, axis=1, keepdims=True) + np.float32(1e-5))
        q = q / np.sqrt(np.sum(q * q, axis=1, keepdims=True) + np.float32(1e-5))
        v = np.tanh(qvg[:, d:2 * d])
        decay, write, read = _sigmoid(qvg[:, -3:]).T
        floor, span = self._fw_gate_params()
        lam = (floor + span * decay)[:, None]
        old_value = (k[:, None, :] @ matrix)[:, 0, :]
        matrix *= lam[:, :, None]
        matrix += (write[:, None] * k)[:, :, None] * (v - lam * old_value)[:, None, :]
        r = (q[:, None, :] @ matrix)[:, 0, :]
        st.r_hat[:] = (read[:, None] * r / np.sqrt(np.mean(r * r, axis=1, keepdims=True) + 1.0)).ravel()
        st.q_last[:] = (read[:, None] * q).ravel()

    def _make_zero_state(self) -> LearnableSSMState:
        return LearnableSSMState(
            s=np.zeros(self.hidden_dim, dtype=np.float32),
            s2=(np.zeros(self.hidden_dim, dtype=np.float32) if self.num_layers >= 2 else None),
            s3=(np.zeros(self.hidden_dim, dtype=np.float32) if self.num_layers >= 3 else None),
            M=(np.zeros(self._fw_matrix_shape, dtype=np.float32) if self.fw_dim > 0 else None),
            M_anchor=None,
            r_hat=(np.zeros(self.fw_dim, dtype=np.float32) if self.fw_dim > 0 else None),
            q_last=(np.zeros(self.fw_dim, dtype=np.float32) if self.fw_dim > 0 else None),
            steps=0,
            s_anchor=None,
            slow_anchor_w=None,
            z_ema_top=None,
            history_tree=self.history_forecast.start() if self.history_forecast is not None else None,
        )

    def _local_chunk_index(self, chunk_id: int) -> int:
        """Map a raw HierarchicalChunkMemory unit ID (>= vocab_size) to local E_chunk index."""
        if self.chunk_vocab_size <= 0:
            return 0
        cid = int(chunk_id)
        if cid >= self.vocab_size:
            idx = cid - self.vocab_size + 1
            return idx if idx < self.chunk_vocab_size else 0
        return 0

    def init_params(self, init_embeddings: Optional[np.ndarray] = None) -> None:
        rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        v, d, h = self.vocab_size, self.embed_dim, self.hidden_dim
        if init_embeddings is not None and init_embeddings.shape[0] >= v and init_embeddings.shape[1] == d:
            ae = init_embeddings[:v].astype(np.float32).copy()
            valid = np.linalg.norm(ae[1:], axis=1) > 1e-8
            if np.any(valid):
                ae -= ae[1:][valid].mean(axis=0, keepdims=True)
            ae /= np.maximum(np.linalg.norm(ae, axis=1, keepdims=True), 1e-8)
            ae *= 0.65
            ae[0] = 0.0
            self.E_ = ae
        else:
            self.E_ = (rng.randn(v, d) * np.sqrt(1.0 / max(d, 1))).astype(np.float32)
            self.E_[0] = 0.0

        if self.chunk_vocab_size > 0:
            self.E_chunk_ = (rng.randn(self.chunk_vocab_size, d) * np.sqrt(0.15 / max(d, 1))).astype(np.float32)
            self.E_chunk_[0] = 0.0
        else:
            self.E_chunk_ = None

        # Layer 1: fast/mid multi-timescale write-gate initialization
        self.W_x_ = (rng.randn(d, 3 * h) * np.sqrt(1.0 / max(d, 1))).astype(np.float32)
        self.b_x_ = np.zeros(3 * h, dtype=np.float32)
        self.U_s_ = (rng.randn(h, 3 * h) * np.sqrt(0.5 / max(h, 1))).astype(np.float32)
        self.b_s_ = np.zeros(3 * h, dtype=np.float32)
        if self.num_layers >= 2:
            self.b_s_[:h] = np.linspace(-2.0, 0.8, h, dtype=np.float32)
            # Layer 2: mid/slow capacitor write-gate initialization
            self.W_x2_ = (rng.randn(h, 3 * h) * np.sqrt(0.5 / max(h, 1))).astype(np.float32)
            self.b_x2_ = np.zeros(3 * h, dtype=np.float32)
            self.U_s2_ = (rng.randn(h, 3 * h) * np.sqrt(0.5 / max(h, 1))).astype(np.float32)
            self.b_s2_ = np.zeros(3 * h, dtype=np.float32)
            if self.num_layers == 3:
                self.b_s2_[:h] = np.linspace(-3.2, -0.2, h, dtype=np.float32)
            else:
                self.b_s2_[:h] = np.linspace(-4.0, -0.5, h, dtype=np.float32)
        else:
            self.b_s_[:h] = np.linspace(-2.5, 0.5, h, dtype=np.float32)
            self.W_x2_ = self.b_x2_ = self.U_s2_ = self.b_s2_ = None

        if self.num_layers >= 3:
            # Layer 3: ultra-slow macro-context capacitor write-gate initialization
            self.W_x3_ = (rng.randn(h, 3 * h) * np.sqrt(0.45 / max(h, 1))).astype(np.float32)
            self.b_x3_ = np.zeros(3 * h, dtype=np.float32)
            self.U_s3_ = (rng.randn(h, 3 * h) * np.sqrt(0.45 / max(h, 1))).astype(np.float32)
            self.b_s3_ = np.zeros(3 * h, dtype=np.float32)
            self.b_s3_[:h] = np.linspace(-4.5, -1.0, h, dtype=np.float32)
        else:
            self.W_x3_ = self.b_x3_ = self.U_s3_ = self.b_s3_ = None

        if self.fw_dim > 0:
            dm = self.fw_dim
            self.W_k_ = (rng.randn(h, dm) * np.sqrt(0.5 / max(h, 1))).astype(np.float32)
            self.b_k_ = np.zeros(dm, dtype=np.float32)
            self.W_qvg_ = (rng.randn(h, self._fw_qvg_dim) * np.sqrt(0.5 / max(h, 1))).astype(np.float32)
            self.b_qvg_ = np.zeros(self._fw_qvg_dim, dtype=np.float32)
            self.b_qvg_.reshape(self.fw_heads, -1)[:, -3:] = (3.0, -2.0, -2.2)
            self.W_fw_out_ = (rng.randn(dm, h) * np.sqrt(0.15 / max(dm, 1))).astype(np.float32)
        else:
            self.W_k_ = self.b_k_ = self.W_qvg_ = self.b_qvg_ = self.W_fw_out_ = None

        out_scale = np.sqrt(0.35 / max(h, 1)) if self.num_layers >= 2 else np.sqrt(0.5 / max(h, 1))
        self.W_out_ = (rng.randn(h, v) * out_scale).astype(np.float32)
        self.b_out_ = np.zeros(v, dtype=np.float32)
        if self.top_down_rank:
            # Start as the uncoupled model while allowing the output factor to learn immediately.
            self.W_top_down_in_ = (rng.randn(h, self.top_down_rank) / np.sqrt(h)).astype(np.float32)
            self.W_top_down_out_ = np.zeros((self.top_down_rank, 3 * h), dtype=np.float32)
        if self.ffn_dim:
            self.W_ffn_in_ = (rng.randn(h, 2 * self.ffn_dim) / np.sqrt(h)).astype(np.float32)
            self.W_ffn_out_ = np.zeros((self.ffn_dim, h), dtype=np.float32)
        if self.W_future_ is not None:
            self.W_future_.fill(0.0)
        self._adam_m.clear()
        self._adam_v.clear()
        self._adam_t = 0
        self.close_gpu()

    def param_bytes(self) -> int:
        tot = 0
        for name in self._param_names:
            arr = getattr(self, f"{name}_", None)
            if arr is not None:
                tot += int(arr.nbytes)
        return tot

    def configure_future_observation_loss(
        self,
        features: np.ndarray,
        *,
        horizons: tuple[int, ...] = (2, 4),
        span_starts: Optional[tuple[int, ...]] = None,
        target_normalization: Optional[tuple[np.ndarray, np.ndarray]] = None,
        weight: float = 0.2,
        positions_per_window: int = 8,
        update_state: bool = True,
        state_scope: str = "all",
    ) -> None:
        """Fit an auxiliary linear readout of fixed future observation features.

        Each horizon can predict a point or the mean from its inclusive
        span start through the horizon. The readout input is the state at
        the origin. Target normalization is a fixed (center, scale) pair.
        """
        table = np.asarray(features, dtype=np.float32)
        horizons = tuple(horizons)
        if table.ndim != 2 or table.shape[0] != self.vocab_size or table.shape[1] < 1:
            raise ValueError("features must contain one nonempty row per observation ID")
        if not np.isfinite(table).all() or not np.isfinite(weight) or weight <= 0:
            raise ValueError("features must be finite and weight must be positive")
        if not horizons or len(set(horizons)) != len(horizons) or any(
            not isinstance(h, (int, np.integer)) or h < 2 for h in horizons
        ):
            raise ValueError("horizons must be distinct integers of at least two")
        if not isinstance(positions_per_window, (int, np.integer)) or positions_per_window < 1:
            raise ValueError("positions_per_window must be a positive integer")
        if state_scope not in ("all", "layer2", "none"):
            raise ValueError("state_scope must be all, layer2, or none")
        if state_scope == "layer2" and (self.top_down_rank or self.ffn_dim):
            raise ValueError("Layer-2-only auxiliary gradients require the additive readout without top-down feedback")
        if state_scope == "layer2" and self.num_layers != 2:
            raise ValueError("layer2 future scope requires a two-layer model")
        if not update_state:
            state_scope = "none"
        starts = horizons if span_starts is None else tuple(span_starts)
        if len(starts) != len(horizons) or any(
            not isinstance(left, (int, np.integer)) or not 1 <= left <= right
            for left, right in zip(starts, horizons)
        ):
            raise ValueError("each span must start after the origin and end at its horizon")
        width = table.shape[1] * len(horizons)
        normalization = None
        if target_normalization is not None:
            center, scale = (np.array(item, dtype=np.float32, copy=True) for item in target_normalization)
            if (center.shape != (width,) or scale.shape != (width,)
                    or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
                raise ValueError("target normalization must have one finite center and positive scale per feature")
            normalization = center, scale
        self.close_gpu()
        self._future_features = np.array(table, order="C", copy=True)
        self._future_horizons = horizons
        self._future_spans = tuple(zip(starts, horizons))
        self._future_normalization = normalization
        self._future_weight = float(weight)
        self._future_positions = int(positions_per_window)
        self._future_update_state = state_scope != "none"
        self._future_state_scope = state_scope
        self.W_future_ = np.zeros((self.hidden_dim, width), dtype=np.float32)
        self._adam_m.pop("W_future", None)
        self._adam_v.pop("W_future", None)

    def _future_targets(self, streams: np.ndarray, start: int, steps: int, index: int):
        if self._future_features is None:
            return None
        available = min(steps, streams.shape[1] - start - max(self._future_horizons))
        if available <= 0:
            return None
        first, count = future_origin_interval(available, self._future_positions, index)
        spans = self._future_spans or tuple((h, h) for h in self._future_horizons)
        target = future_observation_targets(self._future_features, streams, start + first, count, spans)
        if self._future_normalization is not None:
            center, scale = self._future_normalization
            target -= center
            target /= scale
        return first * len(streams), target

    def _lr_for_step(self, step_t: int, total_steps: int = 0) -> float:
        if total_steps > 0:
            warm = min(max(total_steps // 50, 20), 80)
            if step_t <= warm:
                return float(self.lr * (float(step_t) / float(max(warm, 1))))
            prog = min(float(step_t - warm) / float(max(total_steps - warm, 1)), 1.0)
            cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
            return float(self.lr * (self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cos_f))
        return float(self.lr / math.sqrt(1.0 + 0.0005 * step_t))

    # ------------------------------------------------------------------
    # Native RX 9070 XT OpenCL 1/2/3-Layer + Fast-Weight BPTT Engine
    # ------------------------------------------------------------------

    def _ensure_gpu_trainer(self, B: int, T: int) -> bool:
        if not self.use_gpu:
            return False
        if self._gpu is None:
            acc = OpenCLAccelerator()
            ok = (
                acc.available
                and acc._k_sgemm is not None
                and acc._k_gru_fwd is not None
                and acc._k_gru_bwd is not None
                and acc._k_emb_gather_1 is not None
                and acc._k_zero_buf is not None
                and acc._k_vec_add is not None
            )
            if ok and self.fw_dim > 0:
                ok = (
                    acc._k_fw_fwd is not None
                    and acc._k_fw_bwd is not None
                    and acc._k_vec_add_offset is not None
                )
            if ok and self.chunk_vocab_size > 0:
                ok = acc._k_embed_add_1 is not None
            if ok and self.ffn_dim:
                ok = acc._k_swiglu_fwd is not None and acc._k_swiglu_bwd is not None
            if ok:
                self._gpu = acc
            else:
                return False
        g = self._gpu
        if self._gpu_bufs and self._gpu_bt == (B, T):
            return True

        self.close_gpu()
        v, d, h = self.vocab_size, self.embed_dim, self.hidden_dim
        bt = B * T
        bufs: Dict[str, object] = {}
        vram_bytes = 0

        def _alloc_arr(key: str, arr: np.ndarray) -> None:
            nonlocal vram_bytes
            bufs[key] = g.create_buffer_from_array(arr)
            vram_bytes += int(arr.nbytes)

        def _alloc_empty(key: str, nbytes: int) -> None:
            nonlocal vram_bytes
            nb = max(int(nbytes), 4)
            bufs[key] = g.create_empty_buffer(nb)
            vram_bytes += nb

        for name in self._param_names:
            arr = getattr(self, f"{name}_")
            assert arr is not None
            _alloc_arr(f"p_{name}", arr)
            _alloc_empty(f"g_{name}", arr.nbytes)
            m0 = self._adam_m.get(name)
            v0 = self._adam_v.get(name)
            _alloc_arr(f"m_{name}", m0 if m0 is not None else np.zeros_like(arr))
            _alloc_arr(f"v_{name}", v0 if v0 is not None else np.zeros_like(arr))

        # Shared token & Layer-1 sequence buffers permanently in dedicated GPU VRAM
        _alloc_empty("tok_in", bt * 4)
        _alloc_empty("tok_tgt", bt * 4)
        if self.chunk_vocab_size > 0:
            _alloc_empty("chk_in", bt * 4)
        _alloc_empty("X_all", bt * d * 4)
        _alloc_empty("dX_all", bt * d * 4)
        if self.W_history_ is not None:
            _alloc_empty("history_direction", bt * self.W_history_.shape[0] * 4)

        _alloc_empty("Xg_all", bt * 3 * h * 4)
        _alloc_empty("dXg_all", bt * 3 * h * 4)
        _alloc_empty("Sg_all", bt * 3 * h * 4)
        _alloc_empty("dSg_all", bt * 3 * h * 4)
        _alloc_empty("S_prev_all", bt * h * 4)
        _alloc_empty("S_all", bt * h * 4)
        _alloc_empty("cache_zrh", bt * 3 * h * 4)
        _alloc_arr("s_cur", np.zeros((B, h), dtype=np.float32))

        if self.num_layers >= 2:
            _alloc_empty("Xg2_all", bt * 3 * h * 4)
            _alloc_empty("dXg2_all", bt * 3 * h * 4)
            _alloc_empty("Sg2_all", bt * 3 * h * 4)
            _alloc_empty("dSg2_all", bt * 3 * h * 4)
            _alloc_empty("S2_prev_all", bt * h * 4)
            _alloc_empty("S2_all", bt * h * 4)
            _alloc_empty("cache2_zrh", bt * 3 * h * 4)
            _alloc_arr("s2_cur", np.zeros((B, h), dtype=np.float32))
            _alloc_empty("dS1_from_l2", bt * h * 4)
        if self.top_down_rank:
            _alloc_empty("top_down_all", bt * self.top_down_rank * 4)
            _alloc_empty("dtop_down_all", bt * self.top_down_rank * 4)
            _alloc_empty("dS2_carry", B * h * 4)

        if self.num_layers >= 3:
            _alloc_empty("Xg3_all", bt * 3 * h * 4)
            _alloc_empty("dXg3_all", bt * 3 * h * 4)
            _alloc_empty("Sg3_all", bt * 3 * h * 4)
            _alloc_empty("dSg3_all", bt * 3 * h * 4)
            _alloc_empty("S3_prev_all", bt * h * 4)
            _alloc_empty("S3_all", bt * h * 4)
            _alloc_empty("cache3_zrh", bt * 3 * h * 4)
            _alloc_arr("s3_cur", np.zeros((B, h), dtype=np.float32))
            _alloc_empty("dS2_from_l3", bt * h * 4)
            _alloc_empty("dS2_total", bt * h * 4)

        if self.fw_dim > 0:
            dm = self.fw_dim
            qvg_d = self._fw_qvg_dim
            cache_d = 5 * dm + 6 * self.fw_heads
            _alloc_empty("K_raw", bt * dm * 4)
            _alloc_empty("dK_raw", bt * dm * 4)
            _alloc_empty("QVG_raw", bt * qvg_d * 4)
            _alloc_empty("dQVG_raw", bt * qvg_d * 4)
            _alloc_arr("M_cur", np.zeros((B, *self._fw_matrix_shape), dtype=np.float32))
            _alloc_empty("M_prev_all", bt * dm * self.fw_head_dim * 4)
            _alloc_empty("R_hat_all", bt * dm * 4)
            _alloc_empty("dR_hat_all", bt * dm * 4)
            _alloc_empty("fw_cache", bt * cache_d * 4)
            _alloc_empty("M_out_all", bt * h * 4)
            _alloc_empty("dS1_from_fw", bt * h * 4)
            _alloc_empty("dS1_prev_from_fw", bt * h * 4)

        if self.num_layers >= 2 or self.fw_dim > 0:
            _alloc_empty("S_out_all", bt * h * 4)
            _alloc_empty("dS1_total", bt * h * 4)
        if getattr(self, "_future_state_scope", "none") == "layer2":
            _alloc_empty("dS_future", bt * h * 4)
            _alloc_empty("g_b_x2_future", 3 * h * 4)
            _alloc_empty("g_b_s2_future", 3 * h * 4)

        _alloc_empty("dS_out_all", bt * h * 4)
        if self.ffn_dim:
            _alloc_empty("ffn_readout", bt * h * 4)
            for name in ("ffn_projected", "dffn_projected"):
                _alloc_empty(name, bt * 2 * self.ffn_dim * 4)
            for name in ("ffn_hidden", "dffn_hidden"):
                _alloc_empty(name, bt * self.ffn_dim * 4)
        _alloc_empty("dS_carry", B * h * 4)
        _alloc_empty("logits", bt * v * 4)
        _alloc_empty("losses", bt * 4)
        if self.W_future_ is not None:
            _alloc_empty("future_residual", min(T, self._future_positions) * B * self.W_future_.shape[1] * 4)

        self._gpu_bufs = bufs
        self._gpu_bt = (B, T)
        self.vram_allocated_mb = round(vram_bytes / (1024.0 * 1024.0), 1)
        self.train_backend = f"opencl:{g.device_name}"
        return True

    def _sync_weights_from_gpu(self) -> None:
        if self._gpu is None or not self._gpu_bufs:
            return
        g = self._gpu
        g.finish()
        for name in self._param_names:
            arr = getattr(self, f"{name}_")
            g.read_buffer(self._gpu_bufs[f"p_{name}"], arr)

    def _gpu_bptt_step(
        self,
        tok_in: Optional[np.ndarray],      # [T, B] int32 OR None if already sliced on GPU
        tok_tgt: Optional[np.ndarray],     # [T, B] int32 OR None if already sliced on GPU
        *,
        chk_in: Optional[np.ndarray] = None,
        B: int = 0,
        T: int = 0,
        reset_hidden: bool = False,
        read_loss: bool = False,
        total_steps: int = 0,
        future=None,
        history=None,
        preview_logits: bool = False,
    ) -> float | np.ndarray:
        """Run a training step, or read final-prefix logits from a disposable zero state."""
        if preview_logits and (not reset_hidden or tok_in is None or tok_in.shape[0] == 0):
            raise ValueError("A logits preview requires an explicit nonempty prefix and zero state")
        g = self._gpu
        assert g is not None
        bufs = self._gpu_bufs
        if future is not None:
            # Upload before enqueuing the recurrent scan to avoid blocking mid-step.
            g.write_buffer(bufs["future_residual"], future[1])
        if self.W_history_ is not None:
            if history is None:
                raise ValueError("Causal history directions are required when feedback is enabled")
            g.write_buffer(bufs["history_direction"], history)
        if tok_in is not None:
            T, B = tok_in.shape
            g.write_buffer(bufs["tok_in"], np.ascontiguousarray(tok_in, dtype=np.int32))
            if not preview_logits:
                g.write_buffer(bufs["tok_tgt"], np.ascontiguousarray(tok_tgt, dtype=np.int32))
            if self.chunk_vocab_size > 0:
                if chk_in is not None:
                    g.write_buffer(bufs["chk_in"], np.ascontiguousarray(chk_in, dtype=np.int32))
                else:
                    g.write_buffer(bufs["chk_in"], np.zeros((T, B), dtype=np.int32))
        bt = B * T
        v, d, h = self.vocab_size, self.embed_dim, self.hidden_dim

        if reset_hidden:
            g.launch_zero_buf(B * h, bufs["s_cur"])
            if self.num_layers >= 2:
                g.launch_zero_buf(B * h, bufs["s2_cur"])
            if self.num_layers >= 3:
                g.launch_zero_buf(B * h, bufs["s3_cur"])
            if self.fw_dim > 0:
                g.launch_zero_buf(B * self.fw_dim * self.fw_head_dim, bufs["M_cur"])

        # 1. Fused embedding gather (+ optional dual-stream chunk embedding) & Layer-1 input projection
        g.launch_embed_gather_1(bt, d, bufs["tok_in"], bufs["p_E"], bufs["X_all"])
        if self.chunk_vocab_size > 0:
            g.launch_embed_add_1(bt, self.chunk_vocab_size, d, bufs["chk_in"], bufs["p_E_chunk"], bufs["X_all"])
        if self.W_history_ is not None:
            g.launch_sgemm(bt, d, self.W_history_.shape[0], bufs["history_direction"],
                           bufs["p_W_history"], bufs["X_all"], beta=1.0)
        g.launch_sgemm(bt, 3 * h, d, bufs["X_all"], bufs["p_W_x"], bufs["Xg_all"], beta=0.0)

        # 2. Layer-1 forward recurrent scan t = 0..T-1
        gate_stride = B * 3 * h
        use_fused_recurrent = T > 1 and getattr(g, "_k_gru_proj_fused", None) is not None

        def forward_step(t, suffix):
            xg, sg = bufs[f"Xg{suffix}_all"], bufs[f"Sg{suffix}_all"]
            ux, bx, bs = (bufs[f"p_{name}{suffix}"] for name in ("U_s", "b_x", "b_s"))
            cur = bufs[f"s{suffix}_cur"]
            prev, states = bufs[f"S{suffix}_prev_all"], bufs[f"S{suffix}_all"]
            cache = bufs[f"cache{suffix}_zrh"]
            if use_fused_recurrent:
                g.launch_gru_projection_fused(
                    B, h, T, t, xg, ux, bx, bs, cur, prev, states, sg, cache,
                )
            else:
                g.launch_sgemm(B, 3 * h, h, cur, ux, sg, c_offset=t * gate_stride)
                g.launch_gru_step_fwd(B, h, t, xg, sg, bx, bs, cur, prev, states, cache)

        rank = self.top_down_rank
        if rank:
            # The lower step reads the previous upper state; the upper step reads the new lower state.
            for t in range(T):
                upper_prev = bufs["S2_all"] if t else bufs["s2_cur"]
                g.launch_sgemm(B, rank, h, upper_prev, bufs["p_W_top_down_in"],
                               bufs["top_down_all"], a_offset=max(t - 1, 0) * B * h, c_offset=t * B * rank)
                g.launch_sgemm(B, 3 * h, rank, bufs["top_down_all"], bufs["p_W_top_down_out"],
                               bufs["Xg_all"], beta=1.0, a_offset=t * B * rank, c_offset=t * gate_stride)
                forward_step(t, "")
                g.launch_sgemm(B, 3 * h, h, bufs["S_all"], bufs["p_W_x2"], bufs["Xg2_all"],
                               a_offset=t * B * h, c_offset=t * gate_stride)
                forward_step(t, "2")
        else:
            for t in range(T):
                forward_step(t, "")
            if self.num_layers >= 2:
                g.launch_sgemm(bt, 3 * h, h, bufs["S_all"], bufs["p_W_x2"], bufs["Xg2_all"])
                for t in range(T):
                    forward_step(t, "2")

        # 2c. Optional Layer-3 forward recurrent scan
        if self.num_layers >= 3:
            g.launch_sgemm(bt, 3 * h, h, bufs["S2_all"], bufs["p_W_x3"], bufs["Xg3_all"], beta=0.0)
            for t in range(T):
                if use_fused_recurrent:
                    g.launch_gru_projection_fused(
                        B, h, T, t, bufs["Xg3_all"], bufs["p_U_s3"], bufs["p_b_x3"], bufs["p_b_s3"],
                        bufs["s3_cur"], bufs["S3_prev_all"], bufs["S3_all"], bufs["Sg3_all"], bufs["cache3_zrh"],
                    )
                else:
                    g.launch_sgemm(
                        B, 3 * h, h, bufs["s3_cur"], bufs["p_U_s3"], bufs["Sg3_all"],
                        c_offset=t * gate_stride,
                    )
                    g.launch_gru_step_fwd(
                        B, h, t,
                        bufs["Xg3_all"], bufs["Sg3_all"], bufs["p_b_x3"], bufs["p_b_s3"],
                        bufs["s3_cur"], bufs["S3_prev_all"], bufs["S3_all"], bufs["cache3_zrh"],
                    )

        # 2d. Optional Fast-Weight Gated Delta-Rule Associative Scan (1 launch for all T steps!)
        if self.fw_dim > 0:
            dm = self.fw_dim
            qvg_d = self._fw_qvg_dim
            g.launch_sgemm(bt, dm, h, bufs["S_prev_all"], bufs["p_W_k"], bufs["K_raw"], beta=0.0)
            g.launch_sgemm(bt, qvg_d, h, bufs["S_all"], bufs["p_W_qvg"], bufs["QVG_raw"], beta=0.0)
            g.launch_fast_weight_scan_fwd(
                B, T, self.fw_head_dim,
                bufs["K_raw"], bufs["QVG_raw"], bufs["p_b_k"], bufs["p_b_qvg"],
                bufs["M_cur"], bufs["M_prev_all"], bufs["R_hat_all"], bufs["fw_cache"],
                heads=self.fw_heads, slow_heads=self.fw_slow_heads,
                slow_min=self.fw_slow_decay[0], slow_max=self.fw_slow_decay[1],
            )
            g.launch_sgemm(bt, h, dm, bufs["R_hat_all"], bufs["p_W_fw_out"], bufs["M_out_all"], beta=0.0)

        # Combine residual readout S_out = S1 (+ S2) (+ S3) (+ M_out)
        if self.num_layers == 1 and self.fw_dim == 0:
            s_out_buf = bufs["S_all"]
        else:
            if self.num_layers >= 2:
                g.launch_vec_add(bt * h, bufs["S_all"], bufs["S2_all"], bufs["S_out_all"])
                if self.num_layers >= 3:
                    g.launch_vec_add(bt * h, bufs["S_out_all"], bufs["S3_all"], bufs["S_out_all"])
                if self.fw_dim > 0:
                    g.launch_vec_add(bt * h, bufs["S_out_all"], bufs["M_out_all"], bufs["S_out_all"])
            else:
                g.launch_vec_add(bt * h, bufs["S_all"], bufs["M_out_all"], bufs["S_out_all"])
            s_out_buf = bufs["S_out_all"]

        ffn_width = self.ffn_dim
        if ffn_width:
            ffn_input = s_out_buf
            g.launch_sgemm(bt, 2 * ffn_width, h, ffn_input, bufs["p_W_ffn_in"], bufs["ffn_projected"])
            g.launch_swiglu(bt, ffn_width, bufs["ffn_projected"], bufs["ffn_hidden"])
            s_out_buf = bufs["ffn_readout"]
            g.launch_sgemm(bt, h, ffn_width, bufs["ffn_hidden"], bufs["p_W_ffn_out"], s_out_buf)
            g.launch_vec_add(bt * h, ffn_input, s_out_buf, s_out_buf)

        if preview_logits:
            g.launch_sgemm(B, v, h, s_out_buf, bufs["p_W_out"], bufs["logits"], a_offset=(T - 1) * B * h)
            logits = g.read_buffer(bufs["logits"], np.empty((B, v), dtype=np.float32))
            bias = g.read_buffer(bufs["p_b_out"], np.empty(v, dtype=np.float32))
            return logits + bias

        # 3. Fused output logits + Softmax/CE/dL + output grad for ALL T*B tokens
        g.launch_sgemm(bt, v, h, s_out_buf, bufs["p_W_out"], bufs["logits"], beta=0.0)
        g.launch_softmax_ce_grad(bt, v, bufs["p_b_out"], bufs["tok_tgt"], bufs["logits"], bufs["losses"])
        g.launch_sgemm(h, v, bt, s_out_buf, bufs["logits"], bufs["g_W_out"], transA=True, beta=0.0)
        g.launch_col_sum(bt, v, bufs["logits"], bufs["g_b_out"])
        g.launch_sgemm(bt, h, v, bufs["logits"], bufs["p_W_out"], bufs["dS_out_all"], transB=True, beta=0.0)
        if self.W_future_ is not None:
            if future is None:
                g.launch_zero_buf(self.W_future_.size, bufs["g_W_future"])
            else:
                first, target = future
                rows, width = target.shape
                residual = bufs["future_residual"]
                params = bufs["p_W_future"]
                scale = self._future_weight / (rows * width)
                # Derivative of half the mean squared forecast error.
                g.launch_sgemm(rows, width, h, s_out_buf, params, residual,
                               alpha=scale, beta=-scale, a_offset=first * h)
                g.launch_sgemm(h, width, rows, s_out_buf, residual, bufs["g_W_future"],
                               transA=True, a_offset=first * h)
                if self._future_state_scope == "all":
                    g.launch_sgemm(rows, h, width, residual, params, bufs["dS_out_all"],
                                   transB=True, beta=1.0, c_offset=first * h)
                elif self._future_state_scope == "layer2":
                    g.launch_zero_buf(bt * h, bufs["dS_future"])
                    g.launch_sgemm(rows, h, width, residual, params, bufs["dS_future"],
                                   transB=True, beta=0.0, c_offset=first * h)

        if ffn_width:
            grad = bufs["dS_out_all"]
            g.launch_sgemm(ffn_width, h, bt, bufs["ffn_hidden"], grad, bufs["g_W_ffn_out"], transA=True)
            g.launch_sgemm(bt, ffn_width, h, grad, bufs["p_W_ffn_out"], bufs["dffn_hidden"], transB=True)
            g.launch_swiglu(bt, ffn_width, bufs["ffn_projected"], bufs["dffn_projected"], gradient=bufs["dffn_hidden"])
            g.launch_sgemm(h, 2 * ffn_width, bt, ffn_input, bufs["dffn_projected"], bufs["g_W_ffn_in"], transA=True)
            g.launch_sgemm(bt, h, 2 * ffn_width, bufs["dffn_projected"], bufs["p_W_ffn_in"], grad, transB=True, beta=1.0)

        # 4a. Optional Layer-3 exact BPTT
        if self.num_layers >= 3:
            g.launch_zero_buf(B * h, bufs["dS_carry"])
            for t in range(T - 1, -1, -1):
                g.launch_gru_step_bwd(
                    B, h, t,
                    bufs["dS_out_all"], bufs["dS_carry"], bufs["cache3_zrh"],
                    bufs["S3_prev_all"], bufs["Sg3_all"], bufs["p_b_s3"],
                    bufs["dXg3_all"], bufs["dSg3_all"], bufs["dS_carry"],
                )
                g.launch_sgemm(
                    B, h, 3 * h, bufs["dSg3_all"], bufs["p_U_s3"], bufs["dS_carry"],
                    transB=True, beta=1.0, a_offset=t * gate_stride,
                )
            g.launch_sgemm(h, 3 * h, bt, bufs["S2_all"], bufs["dXg3_all"], bufs["g_W_x3"], transA=True, beta=0.0)
            g.launch_col_sum(bt, 3 * h, bufs["dXg3_all"], bufs["g_b_x3"])
            g.launch_sgemm(h, 3 * h, bt, bufs["S3_prev_all"], bufs["dSg3_all"], bufs["g_U_s3"], transA=True, beta=0.0)
            g.launch_col_sum(bt, 3 * h, bufs["dSg3_all"], bufs["g_b_s3"])
            g.launch_sgemm(bt, h, 3 * h, bufs["dXg3_all"], bufs["p_W_x3"], bufs["dS2_from_l3"], transB=True, beta=0.0)
            g.launch_vec_add(bt * h, bufs["dS_out_all"], bufs["dS2_from_l3"], bufs["dS2_total"])
            dS2_in_buf = bufs["dS2_total"]
        else:
            dS2_in_buf = bufs["dS_out_all"]

        def backward_step(t, suffix, direct, carry):
            dxg, dsg = bufs[f"dXg{suffix}_all"], bufs[f"dSg{suffix}_all"]
            g.launch_gru_step_bwd(
                B, h, t, direct, carry, bufs[f"cache{suffix}_zrh"],
                bufs[f"S{suffix}_prev_all"], bufs[f"Sg{suffix}_all"],
                bufs[f"p_b_s{suffix}"], dxg, dsg, carry,
            )
            g.launch_sgemm(B, h, 3 * h, dsg, bufs[f"p_U_s{suffix}"], carry,
                           transB=True, beta=1.0, a_offset=t * gate_stride)

        def upper_parameter_grads():
            g.launch_sgemm(h, 3 * h, bt, bufs["S_all"], bufs["dXg2_all"], bufs["g_W_x2"], transA=True)
            g.launch_col_sum(bt, 3 * h, bufs["dXg2_all"], bufs["g_b_x2"])
            g.launch_sgemm(h, 3 * h, bt, bufs["S2_prev_all"], bufs["dSg2_all"], bufs["g_U_s2"], transA=True)
            g.launch_col_sum(bt, 3 * h, bufs["dSg2_all"], bufs["g_b_s2"])

        # A coupled scan computes Layer-2 gradients after fast-weight gradients are available.
        if self.num_layers >= 2 and not rank:
            g.launch_zero_buf(B * h, bufs["dS_carry"])
            for t in range(T - 1, -1, -1):
                backward_step(t, "2", dS2_in_buf, bufs["dS_carry"])
            upper_parameter_grads()
            g.launch_sgemm(bt, h, 3 * h, bufs["dXg2_all"], bufs["p_W_x2"], bufs["dS1_from_l2"], transB=True, beta=0.0)
            if getattr(self, "_future_state_scope", "none") == "layer2" and future is not None:
                g.launch_zero_buf(B * h, bufs["dS_carry"])
                for t in range(T - 1, -1, -1):
                    g.launch_gru_step_bwd(
                        B, h, t,
                        bufs["dS_future"], bufs["dS_carry"], bufs["cache2_zrh"],
                        bufs["S2_prev_all"], bufs["Sg2_all"], bufs["p_b_s2"],
                        bufs["dXg2_all"], bufs["dSg2_all"], bufs["dS_carry"],
                    )
                    g.launch_sgemm(
                        B, h, 3 * h, bufs["dSg2_all"], bufs["p_U_s2"], bufs["dS_carry"],
                        transB=True, beta=1.0, a_offset=t * gate_stride,
                    )
                g.launch_sgemm(h, 3 * h, bt, bufs["S_all"], bufs["dXg2_all"], bufs["g_W_x2"], transA=True, beta=1.0)
                g.launch_col_sum(bt, 3 * h, bufs["dXg2_all"], bufs["g_b_x2_future"])
                g.launch_sgemm(h, 3 * h, bt, bufs["S2_prev_all"], bufs["dSg2_all"], bufs["g_U_s2"], transA=True, beta=1.0)
                g.launch_col_sum(bt, 3 * h, bufs["dSg2_all"], bufs["g_b_s2_future"])
                held_bias = np.empty(3 * h, dtype=np.float32)
                extra_bias = np.empty(3 * h, dtype=np.float32)
                for base, extra in (("g_b_x2", "g_b_x2_future"), ("g_b_s2", "g_b_s2_future")):
                    g.read_buffer(bufs[base], held_bias)
                    g.read_buffer(bufs[extra], extra_bias)
                    g.write_buffer(bufs[base], held_bias + extra_bias)
            g.launch_vec_add(bt * h, bufs["dS_out_all"], bufs["dS1_from_l2"], bufs["dS1_total"])
            dS1_buf = bufs["dS1_total"]
        else:
            dS1_buf = bufs["dS_out_all"]

        # 4c. Optional Fast-Weight exact BPTT (1 launch for all T steps!)
        if self.fw_dim > 0:
            dm = self.fw_dim
            qvg_d = self._fw_qvg_dim
            g.launch_sgemm(dm, h, bt, bufs["R_hat_all"], bufs["dS_out_all"], bufs["g_W_fw_out"], transA=True, beta=0.0)
            g.launch_sgemm(bt, dm, h, bufs["dS_out_all"], bufs["p_W_fw_out"], bufs["dR_hat_all"], transB=True, beta=0.0)
            g.launch_fast_weight_scan_bwd(
                B, T, self.fw_head_dim,
                bufs["dR_hat_all"], bufs["M_prev_all"], bufs["fw_cache"],
                bufs["dK_raw"], bufs["dQVG_raw"],
                heads=self.fw_heads, slow_heads=self.fw_slow_heads,
                slow_min=self.fw_slow_decay[0], slow_max=self.fw_slow_decay[1],
            )
            g.launch_sgemm(h, qvg_d, bt, bufs["S_all"], bufs["dQVG_raw"], bufs["g_W_qvg"], transA=True, beta=0.0)
            g.launch_col_sum(bt, qvg_d, bufs["dQVG_raw"], bufs["g_b_qvg"])
            g.launch_sgemm(h, dm, bt, bufs["S_prev_all"], bufs["dK_raw"], bufs["g_W_k"], transA=True, beta=0.0)
            g.launch_col_sum(bt, dm, bufs["dK_raw"], bufs["g_b_k"])
            g.launch_sgemm(bt, h, qvg_d, bufs["dQVG_raw"], bufs["p_W_qvg"], bufs["dS1_from_fw"], transB=True, beta=0.0)
            g.launch_sgemm(bt, h, dm, bufs["dK_raw"], bufs["p_W_k"], bufs["dS1_prev_from_fw"], transB=True, beta=0.0)
            g.launch_vec_add(bt * h, dS1_buf, bufs["dS1_from_fw"], bufs["dS1_total"])
            if T > 1:
                g.launch_vec_add_offset(
                    (T - 1) * B * h, 0, B * h, 0,
                    bufs["dS1_total"], bufs["dS1_prev_from_fw"], bufs["dS1_total"],
                )
            dS1_buf = bufs["dS1_total"]

        # 4d. Layer-1 exact BPTT t = T-1..0
        g.launch_zero_buf(B * h, bufs["dS_carry"])
        if rank:
            g.launch_zero_buf(B * h, bufs["dS2_carry"])
        for t in range(T - 1, -1, -1):
            if rank:
                backward_step(t, "2", dS2_in_buf, bufs["dS2_carry"])
                g.launch_sgemm(B, h, 3 * h, bufs["dXg2_all"], bufs["p_W_x2"], bufs["dS_carry"],
                               transB=True, beta=1.0, a_offset=t * gate_stride)
            backward_step(t, "", dS1_buf, bufs["dS_carry"])
            if rank:
                g.launch_sgemm(B, rank, 3 * h, bufs["dXg_all"], bufs["p_W_top_down_out"],
                               bufs["dtop_down_all"], transB=True, a_offset=t * gate_stride,
                               c_offset=t * B * rank)
                g.launch_sgemm(B, h, rank, bufs["dtop_down_all"], bufs["p_W_top_down_in"],
                               bufs["dS2_carry"], transB=True, beta=1.0, a_offset=t * B * rank)
        if rank:
            upper_parameter_grads()
            g.launch_sgemm(rank, 3 * h, bt, bufs["top_down_all"], bufs["dXg_all"],
                           bufs["g_W_top_down_out"], transA=True)
            g.launch_sgemm(h, rank, bt, bufs["S2_prev_all"], bufs["dtop_down_all"],
                           bufs["g_W_top_down_in"], transA=True)

        # 5. Layer-1 weight & dual-stream embedding gradients
        g.launch_sgemm(d, 3 * h, bt, bufs["X_all"], bufs["dXg_all"], bufs["g_W_x"], transA=True, beta=0.0)
        g.launch_col_sum(bt, 3 * h, bufs["dXg_all"], bufs["g_b_x"])
        g.launch_sgemm(h, 3 * h, bt, bufs["S_prev_all"], bufs["dSg_all"], bufs["g_U_s"], transA=True, beta=0.0)
        g.launch_col_sum(bt, 3 * h, bufs["dSg_all"], bufs["g_b_s"])
        g.launch_sgemm(bt, d, 3 * h, bufs["dXg_all"], bufs["p_W_x"], bufs["dX_all"], transB=True, beta=0.0)
        if self.W_history_ is not None:
            g.launch_sgemm(self.W_history_.shape[0], d, bt, bufs["history_direction"],
                           bufs["dX_all"], bufs["g_W_history"], transA=True)
        g.launch_embed_grad_reduce_1(bt, v, d, bufs["tok_in"], bufs["dX_all"], bufs["g_E"])
        if self.chunk_vocab_size > 0:
            g.launch_embed_grad_reduce_1(bt, self.chunk_vocab_size, d, bufs["chk_in"], bufs["dX_all"], bufs["g_E_chunk"])

        # 6. Gradient clipping + Fused on-device AdamW
        self._adam_t += 1
        lr_cur = self._lr_for_step(self._adam_t, total_steps=total_steps)
        bc1 = 1.0 - (0.9 ** self._adam_t)
        bc2 = 1.0 - (0.999 ** self._adam_t)
        step_sz = float(lr_cur * np.sqrt(bc2) / max(bc1, 1e-8))
        wd_s = float(1.0 - lr_cur * self.weight_decay)

        for name in self._param_names:
            arr = getattr(self, f"{name}_")
            n_el = int(arr.size)
            use_wd = (arr.ndim == 2)
            g.launch_clip_grad(n_el, self.grad_clip, bufs[f"g_{name}"])
            g.launch_adamw_update(
                n_el, step_sz, (wd_s if use_wd else 1.0),
                bufs[f"p_{name}"], bufs[f"g_{name}"], bufs[f"m_{name}"], bufs[f"v_{name}"],
            )

        self.total_tokens_trained += bt
        if read_loss:
            l_arr = np.empty(bt, dtype=np.float32)
            g.read_buffer(bufs["losses"], l_arr)
            if tok_tgt is not None:
                n_val = int(np.count_nonzero((tok_tgt > 0) & (tok_tgt < v)))
            else:
                n_val = int(np.count_nonzero(l_arr > 0.0))
            return float(np.sum(l_arr) / float(max(n_val, 1)))
        return 0.0

    # ------------------------------------------------------------------
    # Exact CPU Reference BPTT (for unit tests & CPU fallback)
    # ------------------------------------------------------------------

    def _adam_step_cpu(self, name: str, param: np.ndarray, grad: np.ndarray, lr_cur: float) -> None:
        grad = np.clip(grad, -self.grad_clip, self.grad_clip)
        m = self._adam_m.get(name)
        v = self._adam_v.get(name)
        if m is None or m.shape != param.shape:
            m = np.zeros_like(param)
            v = np.zeros_like(param)
            self._adam_m[name] = m
            self._adam_v[name] = v
        b1, b2 = np.float32(0.9), np.float32(0.999)
        m *= b1
        m += (1.0 - b1) * grad
        v *= b2
        v += (1.0 - b2) * (grad * grad)
        bc1 = 1.0 - (0.9 ** self._adam_t)
        bc2 = 1.0 - (0.999 ** self._adam_t)
        step_size = np.float32(lr_cur * np.sqrt(bc2) / max(bc1, 1e-8))
        if self.weight_decay > 0.0 and param.ndim == 2:
            param *= np.float32(1.0 - lr_cur * self.weight_decay)
        param -= step_size * (m / (np.sqrt(v) + np.float32(1e-7)))

    @staticmethod
    def _cpu_gru_step_fwd(xg, state, recurrent, bias):
        sg = state @ recurrent
        xz, xr, xh = np.split(xg, 3, axis=-1)
        sz, sr, sh = np.split(sg + bias, 3, axis=-1)
        z = _sigmoid(xz + sz)
        r = _sigmoid(xr + sr)
        ht = np.tanh(xh + r * sh)
        return (1.0 - z) * state + z * ht, (state, sg, z, r, ht)

    @staticmethod
    def _cpu_gru_step_bwd(ds, recurrent, bias, cache):
        sp, sg, z, r, ht = cache
        h = sp.shape[-1]
        sg_h = sg[:, 2 * h:] + bias[2 * h:]
        dz = ds * (ht - sp) * z * (1.0 - z)
        dh = ds * z * (1.0 - ht * ht)
        dr = dh * sg_h * r * (1.0 - r)
        dxg = np.concatenate((dz, dr, dh), axis=-1)
        dsg = np.concatenate((dz, dr, dh * r), axis=-1)
        return dxg, dsg, ds * (1.0 - z) + dsg @ recurrent.T

    def _cpu_coupled_fwd(self, x, s1, s2):
        T, B, d = x.shape
        h = self.hidden_dim
        xg = (x.reshape(T * B, d) @ self.W_x_ + self.b_x_).reshape(T, B, 3 * h)
        states1, states2 = (np.empty((T, B, h), dtype=np.float32) for _ in range(2))
        caches1, caches2 = [], []
        for t in range(T):
            feedback = (s2 @ self.W_top_down_in_) @ self.W_top_down_out_
            s1, cache1 = self._cpu_gru_step_fwd(xg[t] + feedback, s1, self.U_s_, self.b_s_)
            xg2 = s1 @ self.W_x2_ + self.b_x2_
            s2, cache2 = self._cpu_gru_step_fwd(xg2, s2, self.U_s2_, self.b_s2_)
            states1[t], states2[t] = s1, s2
            caches1.append(cache1)
            caches2.append(cache2)
        return states1, states2, tuple(map(np.stack, zip(*caches1))), tuple(map(np.stack, zip(*caches2)))

    def _cpu_coupled_bwd(self, x, states1, d1, d2, cache1, cache2):
        T, B, h = states1.shape
        bt = T * B
        dx1, ds1, dx2, ds2 = (np.empty((T, B, 3 * h), dtype=np.float32) for _ in range(4))
        carry1, carry2 = (np.zeros((B, h), dtype=np.float32) for _ in range(2))
        for t in range(T - 1, -1, -1):
            dx2[t], ds2[t], carry2 = self._cpu_gru_step_bwd(
                d2[t] + carry2, self.U_s2_, self.b_s2_, tuple(c[t] for c in cache2),
            )
            dx1[t], ds1[t], carry1 = self._cpu_gru_step_bwd(
                d1[t] + carry1 + dx2[t] @ self.W_x2_.T,
                self.U_s_, self.b_s_, tuple(c[t] for c in cache1),
            )
            carry2 += (dx1[t] @ self.W_top_down_out_.T) @ self.W_top_down_in_.T
        dx1, ds1, dx2, ds2 = (g.reshape(bt, 3 * h) for g in (dx1, ds1, dx2, ds2))
        prev1, prev2 = cache1[0].reshape(bt, h), cache2[0].reshape(bt, h)
        low = (
            (dx1 @ self.W_x_.T).reshape(x.shape), x.reshape(bt, -1).T @ dx1,
            dx1.sum(0), prev1.T @ ds1, ds1.sum(0),
        )
        high = (states1.reshape(bt, h).T @ dx2, dx2.sum(0), prev2.T @ ds2, ds2.sum(0))
        feedback = (prev2.T @ (dx1 @ self.W_top_down_out_.T), (prev2 @ self.W_top_down_in_).T @ dx1)
        return low, high, feedback

    @staticmethod
    def _cpu_gru_layer_fwd(
        X_in: np.ndarray,
        W_x: np.ndarray,
        b_x: np.ndarray,
        U_s: np.ndarray,
        b_s: np.ndarray,
        s_init: np.ndarray,
    ):
        T, B, Din = X_in.shape
        h = U_s.shape[0]
        Xg_all = (X_in.reshape(T * B, Din) @ W_x).reshape(T, B, 3 * h)
        S_prev = np.zeros((T, B, h), dtype=np.float32)
        S_all = np.zeros((T, B, h), dtype=np.float32)
        Sg_all = np.zeros((T, B, 3 * h), dtype=np.float32)
        Z_all = np.zeros((T, B, h), dtype=np.float32)
        R_all = np.zeros((T, B, h), dtype=np.float32)
        Ht_all = np.zeros((T, B, h), dtype=np.float32)
        s_cur = s_init.copy()
        for t in range(T):
            S_prev[t] = s_cur
            sg = s_cur @ U_s
            Sg_all[t] = sg
            z = _sigmoid(Xg_all[t, :, :h] + sg[:, :h] + b_x[:h] + b_s[:h])
            r = _sigmoid(Xg_all[t, :, h : 2 * h] + sg[:, h : 2 * h] + b_x[h : 2 * h] + b_s[h : 2 * h])
            sg_h = sg[:, 2 * h :] + b_s[2 * h :]
            ht = np.tanh(Xg_all[t, :, 2 * h :] + b_x[2 * h :] + r * sg_h)
            s_cur = (1.0 - z) * s_cur + z * ht
            S_all[t] = s_cur
            Z_all[t], R_all[t], Ht_all[t] = z, r, ht
        return S_all, s_cur, (S_prev, Sg_all, Z_all, R_all, Ht_all)

    @staticmethod
    def _cpu_gru_layer_bwd(
        X_in: np.ndarray,
        dS_out: np.ndarray,
        W_x: np.ndarray,
        U_s: np.ndarray,
        b_s: np.ndarray,
        cache,
    ):
        S_prev, Sg_all, Z_all, R_all, Ht_all = cache
        T, B, h = dS_out.shape
        bt = T * B
        Din = X_in.shape[2]
        dXg_all = np.zeros((T, B, 3 * h), dtype=np.float32)
        dSg_all = np.zeros((T, B, 3 * h), dtype=np.float32)
        dS_carry = np.zeros((B, h), dtype=np.float32)
        for t in range(T - 1, -1, -1):
            ds = dS_out[t] + dS_carry
            z, r, ht = Z_all[t], R_all[t], Ht_all[t]
            sp = S_prev[t]
            sg_h = Sg_all[t, :, 2 * h :] + b_s[2 * h :]
            dz_pre = ds * (ht - sp) * z * (1.0 - z)
            dh_pre = ds * z * (1.0 - ht * ht)
            dr_pre = dh_pre * sg_h * r * (1.0 - r)
            dsg_h = dh_pre * r
            dXg_all[t, :, :h] = dz_pre
            dXg_all[t, :, h : 2 * h] = dr_pre
            dXg_all[t, :, 2 * h :] = dh_pre
            dSg_all[t, :, :h] = dz_pre
            dSg_all[t, :, h : 2 * h] = dr_pre
            dSg_all[t, :, 2 * h :] = dsg_h
            dS_carry = ds * (1.0 - z) + dSg_all[t] @ U_s.T
        dXg_flat = dXg_all.reshape(bt, 3 * h)
        dSg_flat = dSg_all.reshape(bt, 3 * h)
        dW_x = X_in.reshape(bt, Din).T @ dXg_flat
        db_x = dXg_flat.sum(axis=0)
        dU_s = S_prev.reshape(bt, h).T @ dSg_flat
        db_s = dSg_flat.sum(axis=0)
        dX_in = (dXg_flat @ W_x.T).reshape(T, B, Din)
        return dX_in, dW_x, db_x, dU_s, db_s

    def _cpu_fast_weight_fwd(
        self,
        S1_prev: np.ndarray,    # [T, B, H]
        S1_all: np.ndarray,     # [T, B, H]
        W_k: np.ndarray,
        b_k: np.ndarray,
        W_qvg: np.ndarray,
        b_qvg: np.ndarray,
        W_fw_out: np.ndarray,
        M_init: np.ndarray,
    ):
        T, streams, h = S1_all.shape
        B = streams * self.fw_heads  # Independent head scans within each stream.
        dm = self.fw_head_dim
        bt = T * streams
        floor, span = self._fw_gate_params()
        floor = np.tile(floor, streams)[:, None]
        span = np.tile(span, streams)[:, None]
        K_raw = (S1_prev.reshape(bt, h) @ W_k + b_k).reshape(T, B, dm)
        QVG_raw = (S1_all.reshape(bt, h) @ W_qvg + b_qvg).reshape(T, B, 2 * dm + 3)
        M_prev_all = np.zeros((T, B, dm, dm), dtype=np.float32)
        R_hat_all = np.zeros((T, B, dm), dtype=np.float32)
        R_raw_hat_all = np.zeros((T, B, dm), dtype=np.float32)
        K_all = np.zeros((T, B, dm), dtype=np.float32)
        Q_all = np.zeros((T, B, dm), dtype=np.float32)
        V_all = np.zeros((T, B, dm), dtype=np.float32)
        Vold_all = np.zeros((T, B, dm), dtype=np.float32)
        inv_nk_all = np.zeros((T, B, 1), dtype=np.float32)
        inv_nq_all = np.zeros((T, B, 1), dtype=np.float32)
        lam_all = np.zeros((T, B, 1), dtype=np.float32)
        eta_all = np.zeros((T, B, 1), dtype=np.float32)
        og_all = np.zeros((T, B, 1), dtype=np.float32)
        inv_rms_all = np.zeros((T, B, 1), dtype=np.float32)

        M_cur = M_init.reshape(B, dm, dm).astype(np.float32, copy=True)
        eps = np.float32(1e-5)
        for t in range(T):
            kr = K_raw[t]
            qr = QVG_raw[t, :, :dm]
            vr = QVG_raw[t, :, dm : 2 * dm]
            gl = np.clip(QVG_raw[t, :, 2 * dm : 2 * dm + 1], -16.0, 16.0)
            ge = np.clip(QVG_raw[t, :, 2 * dm + 1 : 2 * dm + 2], -16.0, 16.0)
            go = np.clip(QVG_raw[t, :, 2 * dm + 2 : 2 * dm + 3], -16.0, 16.0)
            inv_nk = 1.0 / np.sqrt(np.sum(kr * kr, axis=1, keepdims=True) + eps)
            inv_nq = 1.0 / np.sqrt(np.sum(qr * qr, axis=1, keepdims=True) + eps)
            k = (kr * inv_nk).astype(np.float32)
            q = (qr * inv_nq).astype(np.float32)
            v = np.tanh(vr).astype(np.float32)
            lam = floor + span * _sigmoid(gl)
            eta = (1.0 / (1.0 + np.exp(-ge))).astype(np.float32)
            og = (1.0 / (1.0 + np.exp(-go))).astype(np.float32)

            M_prev_all[t] = M_cur
            v_old = np.einsum("bi,bij->bj", k, M_cur, optimize=True).astype(np.float32)
            delta = (v - lam * v_old).astype(np.float32)
            M_cur = (lam[:, :, None] * M_cur + eta[:, :, None] * (k[:, :, None] * delta[:, None, :])).astype(np.float32)
            r = np.einsum("bi,bij->bj", q, M_cur, optimize=True).astype(np.float32)
            inv_rms = (1.0 / np.sqrt(np.mean(r * r, axis=1, keepdims=True) + np.float32(1.0))).astype(np.float32)
            r_hat = (r * inv_rms).astype(np.float32)

            R_raw_hat_all[t] = r_hat
            R_hat_all[t] = (og * r_hat).astype(np.float32)
            K_all[t], Q_all[t], V_all[t], Vold_all[t] = k, q, v, v_old
            inv_nk_all[t], inv_nq_all[t] = inv_nk, inv_nq
            lam_all[t], eta_all[t], og_all[t], inv_rms_all[t] = lam, eta, og, inv_rms

        M_out = (R_hat_all.reshape(bt, self.fw_dim) @ W_fw_out).reshape(T, streams, h)
        cache = (M_prev_all, R_hat_all, R_raw_hat_all, K_all, Q_all, V_all, Vold_all, inv_nk_all, inv_nq_all, lam_all, eta_all, og_all, inv_rms_all)
        return M_out, M_cur.reshape(M_init.shape), cache

    def _cpu_fast_weight_bwd(
        self,
        S1_prev: np.ndarray,
        S1_all: np.ndarray,
        dS_out: np.ndarray,
        W_k: np.ndarray,
        W_qvg: np.ndarray,
        W_fw_out: np.ndarray,
        cache,
    ):
        M_prev_all, R_hat_all, R_raw_hat_all, K_all, Q_all, V_all, Vold_all, inv_nk_all, inv_nq_all, lam_all, eta_all, og_all, inv_rms_all = cache
        T, streams, h = dS_out.shape
        B = streams * self.fw_heads
        dm = self.fw_head_dim
        bt = T * streams
        floor, span = self._fw_gate_params()
        floor = np.tile(floor, streams)[:, None]
        span = np.tile(span, streams)[:, None]
        dW_fw_out = R_hat_all.reshape(bt, self.fw_dim).T @ dS_out.reshape(bt, h)
        dR_hat_all = (dS_out.reshape(bt, h) @ W_fw_out.T).reshape(T, B, dm)

        dK_raw = np.zeros((T, B, dm), dtype=np.float32)
        dQVG_raw = np.zeros((T, B, 2 * dm + 3), dtype=np.float32)
        dM = np.zeros((B, dm, dm), dtype=np.float32)

        for t in range(T - 1, -1, -1):
            drh = dR_hat_all[t]
            r_hat = R_raw_hat_all[t]
            k, q, v, v_old = K_all[t], Q_all[t], V_all[t], Vold_all[t]
            inv_nk, inv_nq = inv_nk_all[t], inv_nq_all[t]
            lam, eta, og, inv_rms = lam_all[t], eta_all[t], og_all[t], inv_rms_all[t]
            M_prev = M_prev_all[t]

            do_tot = np.sum(drh * r_hat, axis=1, keepdims=True)
            r_dot = (do_tot * og) / float(dm)
            dr = (og * drh - r_hat * r_dot) * inv_rms
            delta = v - lam * v_old
            M_cur = lam[:, :, None] * M_prev + eta[:, :, None] * (k[:, :, None] * delta[:, None, :])

            dq = np.einsum("bij,bj->bi", M_cur, dr, optimize=True)
            dM = dM + q[:, :, None] * dr[:, None, :]

            u = np.einsum("bi,bij->bj", k, dM, optimize=True)
            d_delta = eta * u
            dv = d_delta
            dv_old = -lam * d_delta
            deta = np.sum(delta * u, axis=1, keepdims=True)
            dlam = np.sum(M_prev * dM, axis=(1, 2))[:, None] - np.sum(v_old * d_delta, axis=1, keepdims=True)

            dk = (
                eta * np.einsum("bij,bj->bi", dM, delta, optimize=True)
                + np.einsum("bij,bj->bi", M_prev, dv_old, optimize=True)
            )
            dM = lam[:, :, None] * dM + k[:, :, None] * dv_old[:, None, :]

            dq_dot = np.sum(dq * q, axis=1, keepdims=True)
            dk_dot = np.sum(dk * k, axis=1, keepdims=True)
            dK_raw[t] = (dk - k * dk_dot) * inv_nk
            dQVG_raw[t, :, :dm] = (dq - q * dq_dot) * inv_nq
            dQVG_raw[t, :, dm : 2 * dm] = dv * (1.0 - v * v)
            dQVG_raw[t, :, 2 * dm : 2 * dm + 1] = dlam * (lam - floor) * (1.0 - (lam - floor) / span)
            dQVG_raw[t, :, 2 * dm + 1 : 2 * dm + 2] = deta * eta * (1.0 - eta)
            dQVG_raw[t, :, 2 * dm + 2 : 2 * dm + 3] = do_tot * og * (1.0 - og)

        dK_flat = dK_raw.reshape(bt, self.fw_dim)
        dQVG_flat = dQVG_raw.reshape(bt, self._fw_qvg_dim)
        dW_qvg = S1_all.reshape(bt, h).T @ dQVG_flat
        db_qvg = dQVG_flat.sum(axis=0)
        dW_k = S1_prev.reshape(bt, h).T @ dK_flat
        db_k = dK_flat.sum(axis=0)
        dS1_from_fw = (dQVG_flat @ W_qvg.T).reshape(T, streams, h)
        dS1_prev_from_fw = (dK_flat @ W_k.T).reshape(T, streams, h)
        return dS1_from_fw, dS1_prev_from_fw, dW_k, db_k, dW_qvg, db_qvg, dW_fw_out

    def _ffn_forward(self, state):
        gate, value = np.split(state @ self.W_ffn_in_, 2, axis=-1)
        sigmoid = _sigmoid(gate)
        hidden = (gate * sigmoid) * value
        return state + hidden @ self.W_ffn_out_, (gate, value, sigmoid, hidden)

    def _ffn_backward(self, state, grad, cache):
        gate, value, sigmoid, hidden = cache
        d_hidden = grad @ self.W_ffn_out_.T
        slope = sigmoid + (np.abs(gate) < 16.0) * gate * sigmoid * (1.0 - sigmoid)
        d_projected = np.concatenate((d_hidden * value * slope, d_hidden * gate * sigmoid), axis=-1)
        return grad + d_projected @ self.W_ffn_in_.T, state.T @ d_projected, hidden.T @ grad

    def _cpu_bptt_step(
        self,
        tok_in: np.ndarray,
        tok_tgt: np.ndarray,
        s_init: Optional[np.ndarray] = None,
        s2_init: Optional[np.ndarray] = None,
        s3_init: Optional[np.ndarray] = None,
        M_init: Optional[np.ndarray] = None,
        chk_in: Optional[np.ndarray] = None,
        total_steps: int = 0,
        future=None,
        history=None,
    ) -> Tuple[float, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        T, B = tok_in.shape
        bt = B * T
        v, d, h = self.vocab_size, self.embed_dim, self.hidden_dim

        X_flat = np.where(tok_in.reshape(bt, 1) > 0, self.E_[tok_in.reshape(bt)], 0.0).astype(np.float32)
        if self.chunk_vocab_size > 0 and chk_in is not None and self.E_chunk_ is not None:
            cf = chk_in.reshape(bt)
            valid_c = (cf > 0) & (cf < self.chunk_vocab_size)
            if np.any(valid_c):
                X_flat[valid_c] += self.E_chunk_[cf[valid_c]]
        if self.W_history_ is not None:
            if history is None:
                raise ValueError("Causal history directions are required when feedback is enabled")
            X_flat += history.reshape(bt, -1) @ self.W_history_
        X_in = X_flat.reshape(T, B, d)

        s1_0 = np.zeros((B, h), dtype=np.float32) if s_init is None else s_init
        if self.top_down_rank:
            s2_0 = np.zeros_like(s1_0) if s2_init is None else s2_init
            S1_all, S2_all, cache1, cache2 = self._cpu_coupled_fwd(X_in, s1_0, s2_0)
            s1_cur, s2_cur = S1_all[-1], S2_all[-1]
            S_out = S1_all + S2_all
        else:
            S1_all, s1_cur, cache1 = self._cpu_gru_layer_fwd(X_in, self.W_x_, self.b_x_, self.U_s_, self.b_s_, s1_0)
            S_out = S1_all
            S2_all, s2_cur, cache2 = None, None, None
        if self.num_layers >= 2 and not self.top_down_rank:
            s2_0 = np.zeros((B, h), dtype=np.float32) if s2_init is None else s2_init
            S2_all, s2_cur, cache2 = self._cpu_gru_layer_fwd(S1_all, self.W_x2_, self.b_x2_, self.U_s2_, self.b_s2_, s2_0)
            S_out = S_out + S2_all

        if self.num_layers >= 3:
            s3_0 = np.zeros((B, h), dtype=np.float32) if s3_init is None else s3_init
            S3_all, s3_cur, cache3 = self._cpu_gru_layer_fwd(S2_all, self.W_x3_, self.b_x3_, self.U_s3_, self.b_s3_, s3_0)
            S_out = S_out + S3_all
        else:
            s3_cur, cache3 = None, None

        if self.fw_dim > 0:
            M_0 = np.zeros((B, *self._fw_matrix_shape), dtype=np.float32) if M_init is None else M_init
            M_out, M_cur, cache_fw = self._cpu_fast_weight_fwd(
                cache1[0], S1_all, self.W_k_, self.b_k_, self.W_qvg_, self.b_qvg_, self.W_fw_out_, M_0,
            )
            S_out = S_out + M_out
        else:
            M_cur, cache_fw = None, None

        S_flat = S_out.reshape(bt, h)
        if self.ffn_dim:
            ffn_input = S_flat
            S_flat, ffn_cache = self._ffn_forward(ffn_input)
        logits = S_flat @ self.W_out_ + self.b_out_[None, :]
        logits[:, 0] = -1e4
        l_max = logits.max(axis=1, keepdims=True)
        ex = np.exp(np.clip(logits - l_max, -30.0, 0.0))
        probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)

        y_flat = tok_tgt.reshape(bt)
        valid_mask = (y_flat > 0) & (y_flat < v)
        rows = np.arange(bt)
        row_losses = np.zeros(bt, dtype=np.float32)
        n_val = int(np.count_nonzero(valid_mask))
        if n_val > 0:
            row_losses[valid_mask] = -np.log(np.clip(probs[rows[valid_mask], y_flat[valid_mask]], 1e-9, 1.0))
        loss_val = float(np.sum(row_losses) / float(max(n_val, 1)))

        dL = probs
        if n_val > 0:
            dL[rows[valid_mask], y_flat[valid_mask]] -= 1.0
        dL[~valid_mask] = 0.0
        dL *= np.float32(1.0 / float(bt))

        dW_out = S_flat.T @ dL
        db_out = dL.sum(axis=0)
        dS_out = (dL @ self.W_out_.T).reshape(T, B, h)
        future_state = None
        if self.W_future_ is not None:
            if future is None:
                dW_future = np.zeros_like(self.W_future_)
            else:
                first, target = future
                origin = S_flat[first:first + len(target)]
                dW_future, d_origin = future_readout_gradient(
                    origin, self.W_future_, target, self._future_weight, update_state=self._future_update_state,
                )
                if d_origin is not None and self._future_state_scope == "all":
                    dS_out.reshape(bt, h)[first:first + len(target)] += d_origin
                elif d_origin is not None and self._future_state_scope == "layer2":
                    future_state = np.zeros_like(dS_out)
                    future_state.reshape(bt, h)[first:first + len(target)] = d_origin
                else:
                    future_state = None

        if self.ffn_dim:
            d_ffn_input, dW_ffn_in, dW_ffn_out = self._ffn_backward(ffn_input, dS_out.reshape(bt, h), ffn_cache)
            dS_out = d_ffn_input.reshape(T, B, h)

        if self.num_layers >= 3:
            dS2_from_l3, dW_x3, db_x3, dU_s3, db_s3 = self._cpu_gru_layer_bwd(
                S2_all, dS_out, self.W_x3_, self.U_s3_, self.b_s3_, cache3,
            )
            dS2_in = dS_out + dS2_from_l3
        else:
            dS2_in = dS_out

        if self.num_layers >= 2 and not self.top_down_rank:
            dS1_from_l2, dW_x2, db_x2, dU_s2, db_s2 = self._cpu_gru_layer_bwd(
                S1_all, dS2_in, self.W_x2_, self.U_s2_, self.b_s2_, cache2,
            )
            if future_state is not None:
                _, extra_w, extra_bx, extra_u, extra_bs = self._cpu_gru_layer_bwd(
                    S1_all, future_state, self.W_x2_, self.U_s2_, self.b_s2_, cache2,
                )
                dW_x2 += extra_w
                db_x2 += extra_bx
                dU_s2 += extra_u
                db_s2 += extra_bs
            dS1_tot = dS_out + dS1_from_l2
        else:
            dS1_tot = dS_out.copy()

        if self.fw_dim > 0:
            dS1_from_fw, dS1_prev_from_fw, dW_k, db_k, dW_qvg, db_qvg, dW_fw_out = self._cpu_fast_weight_bwd(
                cache1[0], S1_all, dS_out, self.W_k_, self.W_qvg_, self.W_fw_out_, cache_fw,
            )
            dS1_tot = dS1_tot + dS1_from_fw
            if T > 1:
                dS1_tot[:-1] = dS1_tot[:-1] + dS1_prev_from_fw[1:]

        if self.top_down_rank:
            low, high, feedback = self._cpu_coupled_bwd(X_in, S1_all, dS1_tot, dS2_in, cache1, cache2)
            dX_in, dW_x, db_x, dU_s, db_s = low
            dW_x2, db_x2, dU_s2, db_s2 = high
        else:
            dX_in, dW_x, db_x, dU_s, db_s = self._cpu_gru_layer_bwd(
                X_in, dS1_tot, self.W_x_, self.U_s_, self.b_s_, cache1,
            )
        dE = np.zeros_like(self.E_)
        np.add.at(dE, tok_in.reshape(bt), dX_in.reshape(bt, d))
        dE[0] = 0.0

        dE_chunk = None
        if self.chunk_vocab_size > 0 and self.E_chunk_ is not None:
            dE_chunk = np.zeros_like(self.E_chunk_)
            if chk_in is not None:
                cf = chk_in.reshape(bt)
                vc = (cf > 0) & (cf < self.chunk_vocab_size)
                if np.any(vc):
                    np.add.at(dE_chunk, cf[vc], dX_in.reshape(bt, d)[vc])
            dE_chunk[0] = 0.0

        self._adam_t += 1
        lr_cur = self._lr_for_step(self._adam_t, total_steps=total_steps)
        if self.top_down_rank:
            for name, grad in zip(("W_top_down_in", "W_top_down_out"), feedback):
                self._adam_step_cpu(name, getattr(self, f"{name}_"), grad, lr_cur)
        if self.W_history_ is not None:
            grad = history.reshape(bt, -1).T @ dX_in.reshape(bt, d)
            self._adam_step_cpu("W_history", self.W_history_, grad, lr_cur)
        self._adam_step_cpu("E", self.E_, dE, lr_cur)
        if dE_chunk is not None:
            self._adam_step_cpu("E_chunk", self.E_chunk_, dE_chunk, lr_cur)
            self.E_chunk_[0] = 0.0
        self._adam_step_cpu("W_x", self.W_x_, dW_x, lr_cur)
        self._adam_step_cpu("b_x", self.b_x_, db_x, lr_cur)
        self._adam_step_cpu("U_s", self.U_s_, dU_s, lr_cur)
        self._adam_step_cpu("b_s", self.b_s_, db_s, lr_cur)
        if self.num_layers >= 2:
            self._adam_step_cpu("W_x2", self.W_x2_, dW_x2, lr_cur)
            self._adam_step_cpu("b_x2", self.b_x2_, db_x2, lr_cur)
            self._adam_step_cpu("U_s2", self.U_s2_, dU_s2, lr_cur)
            self._adam_step_cpu("b_s2", self.b_s2_, db_s2, lr_cur)
        if self.num_layers >= 3:
            self._adam_step_cpu("W_x3", self.W_x3_, dW_x3, lr_cur)
            self._adam_step_cpu("b_x3", self.b_x3_, db_x3, lr_cur)
            self._adam_step_cpu("U_s3", self.U_s3_, dU_s3, lr_cur)
            self._adam_step_cpu("b_s3", self.b_s3_, db_s3, lr_cur)
        if self.fw_dim > 0:
            self._adam_step_cpu("W_k", self.W_k_, dW_k, lr_cur)
            self._adam_step_cpu("b_k", self.b_k_, db_k, lr_cur)
            self._adam_step_cpu("W_qvg", self.W_qvg_, dW_qvg, lr_cur)
            self._adam_step_cpu("b_qvg", self.b_qvg_, db_qvg, lr_cur)
            self._adam_step_cpu("W_fw_out", self.W_fw_out_, dW_fw_out, lr_cur)
        self._adam_step_cpu("W_out", self.W_out_, dW_out, lr_cur)
        self._adam_step_cpu("b_out", self.b_out_, db_out, lr_cur)
        if self.ffn_dim:
            self._adam_step_cpu("W_ffn_in", self.W_ffn_in_, dW_ffn_in, lr_cur)
            self._adam_step_cpu("W_ffn_out", self.W_ffn_out_, dW_ffn_out, lr_cur)
        if self.W_future_ is not None:
            self._adam_step_cpu("W_future", self.W_future_, dW_future, lr_cur)
        self.E_[0] = 0.0
        self.total_tokens_trained += bt
        return loss_val, s1_cur, s2_cur, s3_cur, M_cur

    def _init_stream_params(self, tokens, init_embeddings=None):
        self.init_params(init_embeddings=init_embeddings)
        counts = np.bincount(tokens, minlength=self.vocab_size).astype(np.float64)
        counts[0] = 0.0
        prior = (counts + 0.5) / (max(float(counts.sum()), 1.0) + 0.5 * self.vocab_size)
        self.b_out_ = np.log(np.clip(prior, 1e-7, 1.0)).astype(np.float32)
        self.b_out_[0] = -10.0

    def fit_stream(
        self,
        tokens: Sequence[int],
        *,
        chunk_ids: Optional[Sequence[int]] = None,
        init_embeddings: Optional[np.ndarray] = None,
        epochs: int = 1,
        log_every: int = 0,
        total_steps_hint: int = 0,
    ) -> "LearnableStateSpacePolicy":
        """Train across a raw token stream (and optional aligned chunk stream) via VRAM-resident BPTT."""
        arr = np.clip(np.asarray(tokens, dtype=np.int32).reshape(-1), 0, self.vocab_size - 1)
        if self.E_ is None:
            self._init_stream_params(arr, init_embeddings)
        return self.ingest_chunk(
            arr, chunk_ids=chunk_ids, epochs=epochs, log_every=log_every, total_steps_hint=total_steps_hint,
        )

    def loss_gradient_alignment(
        self,
        tok_in: np.ndarray,
        tok_tgt: np.ndarray,
        chk_in: Optional[np.ndarray],
        future,
    ) -> dict:
        """Compare next-token and interval gradients on one batch without updating."""
        T, B = tok_in.shape
        bt, h, d = B * T, self.hidden_dim, self.embed_dim
        x = np.where(tok_in.reshape(bt, 1) > 0, self.E_[tok_in.reshape(bt)], 0.0).astype(np.float32)
        if chk_in is not None and self.E_chunk_ is not None:
            flat = chk_in.reshape(bt)
            valid = (flat > 0) & (flat < self.chunk_vocab_size)
            x[valid] += self.E_chunk_[flat[valid]]
        x = x.reshape(T, B, d)
        zeros = np.zeros((B, h), dtype=np.float32)
        s1, _, cache1 = self._cpu_gru_layer_fwd(x, self.W_x_, self.b_x_, self.U_s_, self.b_s_, zeros)
        s2, _, cache2 = self._cpu_gru_layer_fwd(s1, self.W_x2_, self.b_x2_, self.U_s2_, self.b_s2_, zeros)
        state = s1 + s2
        cache_fw = None
        if self.fw_dim:
            memory, _, cache_fw = self._cpu_fast_weight_fwd(
                cache1[0], s1, self.W_k_, self.b_k_, self.W_qvg_, self.b_qvg_, self.W_fw_out_,
                np.zeros((B, *self._fw_matrix_shape), dtype=np.float32),
            )
            state = state + memory
        flat_state = state.reshape(bt, h)
        if self.ffn_dim:
            ffn_input = flat_state
            flat_state, ffn_cache = self._ffn_forward(ffn_input)
        logits = flat_state @ self.W_out_ + self.b_out_
        logits[:, 0] = -1e4
        shifted = logits - logits.max(axis=1, keepdims=True)
        probability = np.exp(np.clip(shifted, -30.0, 0.0))
        probability /= np.maximum(probability.sum(axis=1, keepdims=True), 1e-12)
        target = tok_tgt.reshape(bt)
        valid = (target > 0) & (target < self.vocab_size)
        residual = probability.copy()
        residual[np.arange(bt)[valid], target[valid]] -= 1.0
        residual[~valid] = 0.0
        residual *= np.float32(1.0 / bt)
        token_state = (residual @ self.W_out_.T).reshape(T, B, h)
        first, values = future
        origin = flat_state[first:first + len(values)]
        _, interval_origin = future_readout_gradient(
            origin, self.W_future_, values, self._future_weight, update_state=True,
        )
        interval_state = np.zeros_like(token_state)
        interval_state.reshape(bt, h)[first:first + len(values)] = interval_origin

        def backward(signal):
            if self.ffn_dim:
                signal = self._ffn_backward(ffn_input, signal.reshape(bt, h), ffn_cache)[0].reshape(T, B, h)
            layer2 = self._cpu_gru_layer_bwd(s1, signal, self.W_x2_, self.U_s2_, self.b_s2_, cache2)
            carried = signal + layer2[0]
            layer1 = self._cpu_gru_layer_bwd(x, carried, self.W_x_, self.U_s_, self.b_s_, cache1)
            fast = self._cpu_fast_weight_bwd(
                cache1[0], s1, signal, self.W_k_, self.W_qvg_, self.W_fw_out_, cache_fw,
            )
            return layer1, layer2, fast

        token = backward(token_state)
        interval = backward(interval_state)
        width = self.fw_head_dim
        gate = 2 * width + 3
        fast_heads = self.fw_heads - self.fw_slow_heads

        def pieces(grads, kind):
            layer1, layer2, fast = grads
            _, weight2, bias2, recurrent2, recurrent_bias2 = layer2
            _, weight1, bias1, recurrent1, recurrent_bias1 = layer1
            _, _, weight_k, bias_k, weight_q, bias_q, weight_out = fast
            if kind == "layer1":
                return weight1, bias1, recurrent1, recurrent_bias1
            if kind == "layer2":
                return weight2, bias2, recurrent2, recurrent_bias2
            stop = fast_heads * (width if kind != "qvg" else gate)
            if kind == "fast":
                return (weight_k[:, :fast_heads * width], bias_k[:fast_heads * width],
                        weight_q[:, :fast_heads * gate], bias_q[:fast_heads * gate],
                        weight_out[:fast_heads * width])
            return (weight_k[:, fast_heads * width:], bias_k[fast_heads * width:],
                    weight_q[:, fast_heads * gate:], bias_q[fast_heads * gate:],
                    weight_out[fast_heads * width:])

        def summarize(kind):
            left = np.concatenate([np.asarray(part, dtype=np.float64).ravel() for part in pieces(token, kind)])
            right = np.concatenate([np.asarray(part, dtype=np.float64).ravel() for part in pieces(interval, kind)])
            left_norm, right_norm = np.linalg.norm(left), np.linalg.norm(right)
            cosine = None if left_norm == 0 or right_norm == 0 else float(np.dot(left, right) / (left_norm * right_norm))
            return {"next_norm": float(left_norm), "interval_norm": float(right_norm), "cosine": cosine}

        names = ("layer1", "layer2", "fast", "slow") if self.fw_slow_heads else ("layer1", "layer2", "fast")
        return {name: summarize(name) for name in names}

    def ingest_chunk(
        self,
        tokens: Sequence[int],
        *,
        target_tokens: Optional[Sequence[int]] = None,
        chunk_ids: Optional[Sequence[int]] = None,
        epochs: int = 1,
        log_every: int = 0,
        total_steps_hint: int = 0,
    ) -> "LearnableStateSpacePolicy":
        """Stream-train BPTT with optional separate next-token supervision.

        ``target_tokens`` is aligned with ``tokens`` and supplies the label at
        each stream position while recurrent inputs remain the original tokens.
        """
        arr = np.clip(np.asarray(tokens, dtype=np.int32).reshape(-1), 0, self.vocab_size - 1)
        n = len(arr)
        target_arr = arr if target_tokens is None else np.clip(
            np.asarray(target_tokens, dtype=np.int32).reshape(-1), 0, self.vocab_size - 1,
        )
        if len(target_arr) != n:
            raise ValueError("target_tokens must have the same length as tokens")
        T = min(self.bptt_len, max(n // 16, 4))
        B = min(self.batch_streams, max(n // (T * 4), 1))
        if n < B * (T + 1):
            return self
        if self.E_ is None:
            self.init_params()

        stream_len = n // B
        n_steps = (stream_len - 1) // T
        if n_steps <= 0:
            return self
        trimmed = np.ascontiguousarray(arr[: B * stream_len].reshape(B, stream_len), dtype=np.int32)
        trimmed_targets = (
            trimmed if target_tokens is None
            else np.ascontiguousarray(target_arr[: B * stream_len].reshape(B, stream_len), dtype=np.int32)
        )
        trimmed_chk = None
        if self.chunk_vocab_size > 0:
            if chunk_ids is not None:
                c_arr = np.clip(np.asarray(chunk_ids, dtype=np.int32).reshape(-1), 0, self.chunk_vocab_size - 1)
                if len(c_arr) >= B * stream_len:
                    trimmed_chk = np.ascontiguousarray(c_arr[: B * stream_len].reshape(B, stream_len), dtype=np.int32)
            if trimmed_chk is None:
                trimmed_chk = np.zeros((B, stream_len), dtype=np.int32)

        n_ep = max(int(epochs), 1)
        tot_steps = int(total_steps_hint) if total_steps_hint > 0 else (n_ep * n_steps)
        forecast = self.history_forecast
        directions = forecast.block_directions(trimmed) if forecast is not None else None

        on_gpu = (B * T >= 512) and self._ensure_gpu_trainer(B, T)
        if not on_gpu:
            self.train_backend = "cpu"

        b_full_stream = None
        b_full_chunks = None
        extra_vram_bytes = 0
        if (on_gpu and target_tokens is None and self._gpu is not None
                and self._gpu._k_slice_tokens is not None):
            b_full_stream = self._gpu.create_buffer_from_array(trimmed, read_only=True)
            extra_vram_bytes += trimmed.nbytes
            if trimmed_chk is not None and self._gpu._k_slice_stream_1 is not None:
                b_full_chunks = self._gpu.create_buffer_from_array(trimmed_chk, read_only=True)
                extra_vram_bytes += trimmed_chk.nbytes
            self.vram_allocated_mb = round(
                self.vram_allocated_mb + extra_vram_bytes / (1024.0 * 1024.0), 1,
            )

        loss_acc = 0.0
        loss_cnt = 0
        step_i = 0

        try:
            for ep_i in range(n_ep):
                s1_cpu = np.zeros((B, self.hidden_dim), dtype=np.float32)
                s2_cpu = np.zeros((B, self.hidden_dim), dtype=np.float32) if self.num_layers >= 2 else None
                s3_cpu = np.zeros((B, self.hidden_dim), dtype=np.float32) if self.num_layers >= 3 else None
                M_cpu = np.zeros((B, *self._fw_matrix_shape), dtype=np.float32) if self.fw_dim > 0 else None
                for k_step in range(n_steps):
                    s0 = k_step * T
                    step_i += 1
                    future = self._future_targets(trimmed, s0, T, step_i - 1)
                    history = None
                    if directions is not None:
                        indices = np.arange(s0, s0 + T) // forecast.span
                        history = np.ascontiguousarray(directions[:, indices].transpose(1, 0, 2))
                    use_gpu_slice = (
                        on_gpu
                        and target_tokens is None
                        and b_full_stream is not None
                        and (trimmed_chk is None or b_full_chunks is not None)
                    )
                    if use_gpu_slice:
                        read_l = (step_i % 50 == 0) or (k_step == n_steps - 1)
                        self._gpu.launch_slice_tokens(
                            B, T, stream_len, s0, b_full_stream,
                            self._gpu_bufs["tok_in"], self._gpu_bufs["tok_tgt"],
                        )
                        if b_full_chunks is not None:
                            self._gpu.launch_slice_stream_1(
                                B, T, stream_len, s0, b_full_chunks,
                                self._gpu_bufs["chk_in"],
                            )
                        lv = self._gpu_bptt_step(
                            None, None, B=B, T=T,
                            reset_hidden=(k_step == 0), read_loss=read_l, total_steps=tot_steps,
                            future=future, history=history,
                        )
                        if read_l:
                            loss_acc += lv
                            loss_cnt += 1
                            if log_every > 0 and step_i % log_every == 0:
                                lr_now = self._lr_for_step(self._adam_t, total_steps=tot_steps)
                                print(
                                    f"    [BPTT ep={ep_i+1}/{n_ep} step {step_i}/{n_ep*n_steps}] "
                                    f"tokens={self.total_tokens_trained:,} lr={lr_now:.5f} loss={lv:.3f}",
                                    flush=True,
                                )
                    else:
                        t_in = np.ascontiguousarray(trimmed[:, s0 : s0 + T].T, dtype=np.int32)
                        t_tg = np.ascontiguousarray(
                            trimmed_targets[:, s0 + 1 : s0 + T + 1].T, dtype=np.int32,
                        )
                        c_in = (
                            np.ascontiguousarray(trimmed_chk[:, s0 : s0 + T].T, dtype=np.int32)
                            if trimmed_chk is not None
                            else None
                        )
                        if on_gpu:
                            read_l = (step_i % 50 == 0) or (k_step == n_steps - 1)
                            lv = self._gpu_bptt_step(
                                t_in, t_tg, chk_in=c_in,
                                reset_hidden=(k_step == 0), read_loss=read_l, total_steps=tot_steps,
                                future=future, history=history,
                            )
                            if read_l:
                                loss_acc += lv
                                loss_cnt += 1
                        else:
                            lv, s1_cpu, s2_cpu, s3_cpu, M_cpu = self._cpu_bptt_step(
                                t_in, t_tg, s_init=s1_cpu, s2_init=s2_cpu, s3_init=s3_cpu,
                                M_init=M_cpu, chk_in=c_in, total_steps=tot_steps,
                                future=future, history=history,
                            )
                            loss_acc += lv
                            loss_cnt += 1
        finally:
            if self._gpu is not None:
                if b_full_stream is not None:
                    self._gpu.release_buffer(b_full_stream)
                if b_full_chunks is not None:
                    self._gpu.release_buffer(b_full_chunks)
                if extra_vram_bytes > 0:
                    self.vram_allocated_mb = max(
                        round(self.vram_allocated_mb - extra_vram_bytes / (1024.0 * 1024.0), 1), 0.0,
                    )

        if on_gpu:
            self._sync_weights_from_gpu()
        if loss_cnt > 0:
            self.last_loss_ = round(loss_acc / float(loss_cnt), 4)
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Live IN-PLACE State Evolution & Self-Learned Slow-Channel Anchoring
    # ------------------------------------------------------------------

    def reset_state(self) -> None:
        self.state = self._make_zero_state()

    def configure_history_forecast(self, forecast) -> None:
        """Enable a fitted causal forecast as a zero-initialized input to layer 1."""
        if forecast.weights is None or len(forecast.observations) != self.vocab_size:
            raise ValueError("Expected a fitted forecast over the model observations")
        self.close_gpu()
        self._adam_m.pop("W_history", None)
        self._adam_v.pop("W_history", None)
        self.history_forecast = forecast
        self.W_history_ = np.zeros((forecast.width, self.embed_dim), dtype=np.float32)
        self.reset_state()

    def pin_macro_anchor(self) -> None:
        """Freeze the prompt's slow macro-context state, high-tau mask, & fast-weight snapshot."""
        if self.num_layers >= 3 and self.state.s3 is not None:
            top_s = self.state.s3
        elif self.num_layers >= 2 and self.state.s2 is not None:
            top_s = self.state.s2
        else:
            top_s = self.state.s
        self.state.s_anchor = top_s.copy()
        if self.state.M is not None:
            self.state.M_anchor = self.state.M.copy()
        if self.state.z_ema_top is not None:
            slowness = np.clip((0.55 - self.state.z_ema_top) / 0.45, 0.0, 1.0) ** 2
            self.state.slow_anchor_w = (self.slow_anchor_strength * slowness).astype(np.float32)
        else:
            self.state.slow_anchor_w = np.full(self.hidden_dim, 0.08, dtype=np.float32)

    def _step_state_inplace(
        self,
        st: LearnableSSMState,
        symbol: int,
        *,
        chunk_id: int = 0,
        is_self: bool = False,
    ) -> LearnableSSMState:
        """Modify an EXISTING ``LearnableSSMState`` strictly in-place (zero state rebuild!)."""
        if self.E_ is None or self.W_x_ is None or self.U_s_ is None:
            return st
        sym = int(symbol)
        h = self.hidden_dim
        x = self.E_[sym].copy() if (0 < sym < self.vocab_size) else np.zeros(self.embed_dim, dtype=np.float32)
        if self.chunk_vocab_size > 0 and self.E_chunk_ is not None:
            c_idx = self._local_chunk_index(chunk_id)
            if c_idx > 0:
                x = (x + self.E_chunk_[c_idx]).astype(np.float32, copy=False)
        if st.history_tree is not None:
            x += st.history_tree.direction @ self.W_history_
            self.history_forecast.observe(st.history_tree, sym if 0 < sym < self.vocab_size else 0)

        # Save s1_prev before Layer-1 in-place update for fast-weight key binding
        s1_prev = st.s.copy() if self.fw_dim > 0 else None

        # Layer 1 in-place step (always 100% unconstrained for fluent syntax!)
        xg1 = x @ self.W_x_ + self.b_x_
        if self.top_down_rank and st.s2 is not None:
            xg1 += (st.s2 @ self.W_top_down_in_) @ self.W_top_down_out_
        sg1 = st.s @ self.U_s_ + self.b_s_
        z1 = _sigmoid(xg1[:h] + sg1[:h])
        r1 = _sigmoid(xg1[h : 2 * h] + sg1[h : 2 * h])
        ht1 = np.tanh(xg1[2 * h :] + r1 * sg1[2 * h :])
        st.s = ((np.float32(1.0) - z1) * st.s + z1 * ht1).astype(np.float32, copy=False)

        z_top = z1
        if self.num_layers >= 2 and self.W_x2_ is not None and self.U_s2_ is not None:
            if st.s2 is None:
                st.s2 = np.zeros(h, dtype=np.float32)
            xg2 = st.s @ self.W_x2_ + self.b_x2_
            sg2 = st.s2 @ self.U_s2_ + self.b_s2_
            z2 = _sigmoid(xg2[:h] + sg2[:h])
            r2 = _sigmoid(xg2[h : 2 * h] + sg2[h : 2 * h])
            ht2 = np.tanh(xg2[2 * h :] + r2 * sg2[2 * h :])
            st.s2 = ((np.float32(1.0) - z2) * st.s2 + z2 * ht2).astype(np.float32, copy=False)
            z_top = z2
            if self.num_layers == 2 and is_self and st.s_anchor is not None and st.slow_anchor_w is not None:
                tether = np.float32(0.08) * st.slow_anchor_w
                st.s2 = ((np.float32(1.0) - tether) * st.s2 + tether * st.s_anchor).astype(np.float32, copy=False)

        if self.num_layers >= 3 and self.W_x3_ is not None and self.U_s3_ is not None:
            if st.s3 is None:
                st.s3 = np.zeros(h, dtype=np.float32)
            xg3 = st.s2 @ self.W_x3_ + self.b_x3_
            sg3 = st.s3 @ self.U_s3_ + self.b_s3_
            z3 = _sigmoid(xg3[:h] + sg3[:h])
            r3 = _sigmoid(xg3[h : 2 * h] + sg3[h : 2 * h])
            ht3 = np.tanh(xg3[2 * h :] + r3 * sg3[2 * h :])
            st.s3 = ((np.float32(1.0) - z3) * st.s3 + z3 * ht3).astype(np.float32, copy=False)
            z_top = z3
            if is_self and st.s_anchor is not None and st.slow_anchor_w is not None:
                tether = np.float32(0.08) * st.slow_anchor_w
                st.s3 = ((np.float32(1.0) - tether) * st.s3 + tether * st.s_anchor).astype(np.float32, copy=False)

        # Optional Fast-Weight Gated Delta-Rule Associative State in-place update
        if self.fw_dim > 0 and self.W_k_ is not None and self.W_qvg_ is not None and s1_prev is not None:
            if st.M is None:
                st.M = np.zeros(self._fw_matrix_shape, dtype=np.float32)
            if st.r_hat is None or st.q_last is None:
                st.r_hat = np.zeros(self.fw_dim, dtype=np.float32)
                st.q_last = np.zeros(self.fw_dim, dtype=np.float32)
            kr = s1_prev @ self.W_k_ + self.b_k_
            qvg = st.s @ self.W_qvg_ + self.b_qvg_
            if self.fw_heads == 1 and not self.fw_slow_heads:
                self._step_fast_weight_legacy(st, kr, qvg)
            else:
                self._step_fast_weight_heads(st, kr, qvg)

        if not is_self:
            if st.z_ema_top is None:
                st.z_ema_top = z_top.copy()
            else:
                st.z_ema_top = (np.float32(0.92) * st.z_ema_top + np.float32(0.08) * z_top).astype(np.float32, copy=False)

        st.steps += 1
        return st

    def _step_fast_weight_legacy(self, st: LearnableSSMState, kr: np.ndarray, qvg: np.ndarray) -> None:
        dm = self.fw_dim
        qr = qvg[:dm]
        vr = qvg[dm : 2 * dm]
        k_vec = (kr / np.float32(math.sqrt(float(np.dot(kr, kr)) + 1e-5))).astype(np.float32, copy=False)
        q_vec = (qr / np.float32(math.sqrt(float(np.dot(qr, qr)) + 1e-5))).astype(np.float32, copy=False)
        v_vec = np.tanh(vr).astype(np.float32, copy=False)
        if qvg.shape[0] == 3 * dm + 2:
            # Compatibility with earlier per-row decay checkpoints.
            lam_vec = _sigmoid(qvg[2 * dm : 3 * dm])
            eta = np.float32(_sigmoid_scalar(float(qvg[3 * dm])))
            og = np.float32(_sigmoid_scalar(float(qvg[3 * dm + 1])))
            v_old = (lam_vec * k_vec) @ st.M
            delta = v_vec - v_old
            st.M *= lam_vec[:, None]
            st.M += np.outer(eta * k_vec, delta)
        else:
            # Backward compatibility with scalar-lambda checkpoints
            lam = np.float32(_sigmoid_scalar(float(qvg[2 * dm])))
            eta = np.float32(_sigmoid_scalar(float(qvg[2 * dm + 1])))
            og = np.float32(_sigmoid_scalar(float(qvg[2 * dm + 2]))) if qvg.shape[0] >= 2 * dm + 3 else np.float32(1.0)
            v_old = k_vec @ st.M
            delta = v_vec - lam * v_old
            st.M *= lam
            st.M += np.outer(eta * k_vec, delta)
        r_vec = q_vec @ st.M
        inv_rms = np.float32(1.0 / math.sqrt(float(np.mean(r_vec * r_vec)) + 1.0))
        st.r_hat[:] = og * r_vec * inv_rms
        st.q_last[:] = og * q_vec

    def observe(self, symbol: int, *, chunk_id: int = 0, source: str = "external") -> LearnableSSMState:
        """Advance the live state for a committed symbol, regardless of its source."""
        return self._step_state_inplace(self.state, symbol, chunk_id=chunk_id)

    def fork_step(
        self,
        parent_state: LearnableSSMState,
        symbol: int,
        *,
        chunk_id: int = 0,
        is_self: bool = False,
    ) -> LearnableSSMState:
        child = parent_state.copy()
        return self._step_state_inplace(child, symbol, chunk_id=chunk_id, is_self=is_self)

    def _effective_readout_vec(self, st: LearnableSSMState, *, self_mode: bool) -> np.ndarray:
        if self.num_layers >= 3 and st.s2 is not None and st.s3 is not None:
            s3_eff = st.s3
            if self_mode and st.s_anchor is not None:
                w = st.slow_anchor_w if st.slow_anchor_w is not None else np.float32(0.10)
                s3_eff = (np.float32(1.0) - w) * s3_eff + w * st.s_anchor
            out = (st.s + st.s2 + s3_eff).astype(np.float32, copy=False)
        elif self.num_layers >= 2 and st.s2 is not None:
            s2_eff = st.s2
            if self_mode and st.s_anchor is not None:
                w = st.slow_anchor_w if st.slow_anchor_w is not None else np.float32(0.10)
                s2_eff = (np.float32(1.0) - w) * s2_eff + w * st.s_anchor
            out = (st.s + s2_eff).astype(np.float32, copy=False)
        else:
            s_eff = st.s
            if self_mode and st.s_anchor is not None:
                w = st.slow_anchor_w if st.slow_anchor_w is not None else np.float32(0.08)
                s_eff = (np.float32(1.0) - w) * s_eff + w * st.s_anchor
            out = s_eff

        if self.fw_dim > 0 and self.W_fw_out_ is not None and st.r_hat is not None:
            r_use = st.r_hat
            if (
                self_mode
                and self.fw_anchor_blend > 0.0
                and st.M_anchor is not None
                and st.M is not None
                and st.q_last is not None
            ):
                wb = np.float32(self.fw_anchor_blend)
                heads, d = self.fw_heads, self.fw_head_dim
                q = st.q_last.reshape(heads, 1, d)
                r_cur = q @ st.M.reshape(heads, d, d)
                r_anc = q @ st.M_anchor.reshape(heads, d, d)
                r_mix = (np.float32(1.0) - wb) * r_cur + wb * r_anc
                r_use = (r_mix / np.sqrt(np.mean(r_mix * r_mix, axis=-1, keepdims=True) + 1.0)).ravel()
            out = (out + r_use @ self.W_fw_out_).astype(np.float32, copy=False)
        return self._ffn_forward(out)[0] if self.ffn_dim else out

    def predict_symbol_map(
        self,
        *,
        state: Optional[LearnableSSMState] = None,
        k: int = 24,
        self_mode: bool = False,
    ) -> Dict[int, float]:
        maps, _ = self.predict_batch_with_pmi(
            [state if state is not None else self.state], k=k, self_mode=self_mode, need_pmi=False,
        )
        return maps[0]

    def predict_map_and_pmi(
        self,
        *,
        state: Optional[LearnableSSMState] = None,
        k: int = 16,
        self_mode: bool = False,
        need_pmi: bool = False,
    ) -> Tuple[Dict[int, float], Optional[np.ndarray]]:
        st = state if state is not None else self.state
        maps, pmis = self.predict_batch_with_pmi([st], k=k, self_mode=self_mode, need_pmi=need_pmi)
        return maps[0], (pmis[0] if pmis is not None else None)

    def predict_batch_with_pmi(
        self,
        states: Sequence[LearnableSSMState],
        *,
        k: int = 16,
        self_mode: bool = False,
        need_pmi: bool = False,
    ) -> Tuple[List[Dict[int, float]], Optional[np.ndarray]]:
        """Ultra-fast batched readout of ``B`` persistent states (``[B, H] @ [H, V]`` < 0.2 ms!)."""
        n_b = len(states)
        if n_b == 0 or not self._fitted or self.W_out_ is None or self.b_out_ is None:
            return [{} for _ in range(n_b)], None
        s_list, valid_rows = [], []
        for idx_s, st in enumerate(states):
            if st is not None and st.steps > 0:
                s_list.append(self._effective_readout_vec(st, self_mode=self_mode))
                valid_rows.append(idx_s)
        if not valid_rows:
            return [{} for _ in range(n_b)], None

        S_mat = np.stack(s_list, axis=0)
        logits = (S_mat @ self.W_out_) + self.b_out_[None, :]
        logits[:, 0] = -1e4

        v = self.vocab_size
        k_eff = min(max(int(k), 1), v - 1)
        out_maps: List[Dict[int, float]] = [{} for _ in range(n_b)]
        out_pmis = np.zeros((n_b, v), dtype=np.float32) if need_pmi else None
        if need_pmi:
            b_mask = self.b_out_.copy()
            b_mask[0] = -1e4
            lp_base = _log_softmax_1d(b_mask)
        else:
            lp_base = None

        for j, orig_i in enumerate(valid_rows):
            lf = logits[j]
            top_idx = np.argpartition(-lf, k_eff)[:k_eff]
            top_l = lf[top_idx].astype(np.float64)
            top_l -= float(top_l.max())
            probs = np.exp(np.clip(top_l, -30.0, 0.0))
            ps = float(probs.sum())
            if ps > 1e-12:
                probs /= ps
                out_maps[orig_i] = {
                    int(idx): float(pr) for idx, pr in zip(top_idx.tolist(), probs.tolist())
                    if int(idx) > 0 and pr > 1e-9
                }
            if need_pmi and lp_base is not None and out_pmis is not None:
                delta = np.clip(_log_softmax_1d(lf) - lp_base, -2.5, 2.5)
                delta[0] = 0.0
                out_pmis[orig_i] = delta

        return out_maps, out_pmis

    def context_log_bayes_factor(
        self,
        *,
        state: Optional[LearnableSSMState] = None,
        self_mode: bool = False,
    ) -> Optional[np.ndarray]:
        _, pmi = self.predict_map_and_pmi(state=state, k=8, self_mode=self_mode, need_pmi=True)
        return pmi

    def prune_under_pressure(self, pressure: float) -> int:
        if pressure >= 0.40 and self._adam_m:
            n = len(self._adam_m) + len(self._adam_v)
            self._adam_m.clear()
            self._adam_v.clear()
            return n
        return 0
