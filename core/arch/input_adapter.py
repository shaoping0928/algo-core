"""Strict Input Feature Adapter boundary separating neural perception from universal learning.

Architectural Contract:
  - A neural network (if present at all) lives STRICTLY inside an ``InputFeatureAdapter``.
  - Its SOLE responsibility is transforming raw unstructured input (e.g. raw character streams
    or continuous signals) into structured perceptual feature dictionaries ``Dict[str, int]``
    and verbatim episodic context keys.
  - An ``InputFeatureAdapter`` NEVER outputs target logits, NEVER produces action/token
    probability distributions, NEVER stores long-term rules, and NEVER participates in
    decision arbitration.
  - All judgment, rule induction, memory lookup, bidirectional planning, and feedback
    learning belong 100% to the separate universal learning system (``peer_knowledge``,
    ``peer_planner``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from .semantic_feature_bridge import _l2_normalize, _spherical_kmeans
from .types import State, Transition


def _perceptual_signals(encoder: Any, tokens: np.ndarray) -> Dict[str, np.ndarray]:
    """Prefer a headless pass. Older external encoders expose only document signals."""
    extract = getattr(encoder, "extract_perceptual_signals", None)
    if extract is None:
        extract = encoder.extract_document_signals
    return extract(tokens)


class InputFeatureAdapter(Protocol):
    """Strict perception-only interface: raw input -> discrete perceptual features (NO logits!)."""

    def extract(self, raw_obs: Any) -> Dict[str, int]:
        ...


@dataclass(frozen=True)
class TextAdapterConfig:
    """Unsupervised perceptual concept quantization config (zero target supervision!)."""

    k_state: int = 64
    k_mem: int = 32
    k_prev_seg: int = 24
    max_fit_samples: int = 24000
    kmeans_iter: int = 12
    seed: int = 19
    include_surface: bool = True


class NeuralTextFeatureAdapter:
    """Perceptual-only neural feature extractor for raw symbol/text streams.

    Wraps a frozen neural sequence encoder (e.g. ``MemoryTreeQKV``) strictly as an
    external perceptual frontend:
      - Extracts ONLY internal continuous perceptual representations
        (``s_final``, ``retrieved_mem``, ``prev_passage``, ``tree_shift``).
      - Explicitly DISCARDS any neural output logits/probabilities (``W_out`` is NEVER used
        for prediction or arbitration!).
      - Quantizes those perceptual representations via purely unsupervised spherical k-means
        into discrete perceptual concept IDs ``(p_state, p_state_lag1, p_mem, p_prev, p_shift)``
        so the separate universal learning system can induce explicit rules & make 100% of
        decisions on its own.
    """

    def __init__(self, encoder: Any, config: Optional[TextAdapterConfig] = None) -> None:
        self._encoder = encoder
        self.config = config if config is not None else TextAdapterConfig()
        self.c_state: Optional[np.ndarray] = None
        self.c_mem: Optional[np.ndarray] = None
        self.c_prev: Optional[np.ndarray] = None
        self.shift_edges: Tuple[float, ...] = (0.15, 0.40, 0.70)
        self.fitted: bool = False

    def _encode_perceptual_only(self, seq: Sequence[int]) -> Dict[str, np.ndarray]:
        """Extract strictly perceptual hidden vectors; discard any decoder logits/probs."""
        arr = np.asarray(seq, dtype=np.int64).reshape(-1)
        if len(arr) < 2:
            return {"q_pos": np.zeros(0, dtype=np.int64)}
        raw = _perceptual_signals(self._encoder, arr)
        # Deliberately strip out 'probs' and 'logits' so nothing downstream can EVER read them!
        return {
            "q_pos": np.asarray(raw["q_pos"], dtype=np.int64),
            "s_final": np.asarray(raw["s_final"], dtype=np.float32),
            "retrieved_mem": np.asarray(raw["retrieved_mem"], dtype=np.float32),
            "prev_passage": np.asarray(raw["prev_passage"], dtype=np.float32),
            "tree_shift": np.asarray(raw["tree_shift"], dtype=np.float32),
        }

    def fit_unsupervised(self, docs: Sequence[Sequence[int]]) -> Dict[str, int]:
        """Fit unsupervised spherical concept prototypes on unlabeled perceptual vectors only."""
        cfg = self.config
        s_list, m_list, p_list, sh_list = [], [], [], []
        for d in docs:
            sig = self._encode_perceptual_only(d)
            if len(sig["q_pos"]) == 0:
                continue
            s_list.append(sig["s_final"])
            m_list.append(sig["retrieved_mem"])
            p_list.append(sig["prev_passage"])
            sh_list.append(sig["tree_shift"])
        if not s_list:
            raise ValueError("No valid perceptual vectors extracted for adapter fitting")

        S = np.concatenate(s_list, axis=0)
        M = np.concatenate(m_list, axis=0)
        P = np.concatenate(p_list, axis=0)
        SH = np.concatenate(sh_list, axis=0)

        self.c_state = _spherical_kmeans(
            S, cfg.k_state, n_iter=cfg.kmeans_iter, max_samples=cfg.max_fit_samples, seed=cfg.seed,
        )
        self.c_mem = _spherical_kmeans(
            M, cfg.k_mem, n_iter=cfg.kmeans_iter, max_samples=cfg.max_fit_samples, seed=cfg.seed + 1,
        )
        self.c_prev = _spherical_kmeans(
            P, cfg.k_prev_seg, n_iter=cfg.kmeans_iter, max_samples=cfg.max_fit_samples, seed=cfg.seed + 2,
        )
        if len(SH) >= 16:
            qs = np.quantile(SH, [0.25, 0.50, 0.75])
            self.shift_edges = tuple(float(x) for x in qs)
        self.fitted = True
        return {
            "samples": int(len(S)),
            "k_state": int(len(self.c_state)),
            "k_mem": int(len(self.c_mem)),
            "k_prev": int(len(self.c_prev)),
        }

    @staticmethod
    def _quantize(vecs: np.ndarray, centers: Optional[np.ndarray]) -> np.ndarray:
        if centers is None or len(centers) == 0 or len(vecs) == 0:
            return np.zeros(len(vecs), dtype=np.int64)
        norms = np.linalg.norm(vecs, axis=1)
        vn = _l2_normalize(vecs)
        ids = np.argmax(vn @ centers.T, axis=1).astype(np.int64) + 1  # 1..K, 0 = zero/empty
        ids[norms < 1e-6] = 0
        return ids

    def extract_document(
        self,
        seq: Sequence[int],
    ) -> Tuple[List[Dict[str, int]], List[int], List[List[Tuple[Any, ...]]]]:
        """Extract purely perceptual features + verbatim episode keys for each valid position.

        Returns ``(features_list, targets_list, episode_keys_list)`` with ZERO neural logits.
        """
        arr = np.asarray(seq, dtype=np.int64).reshape(-1)
        if len(arr) < 2:
            return [], [], []
        sig = self._encode_perceptual_only(arr)
        q_pos = sig["q_pos"]
        pos_to_idx = {int(p): i for i, p in enumerate(q_pos)}

        st_ids = self._quantize(sig["s_final"], self.c_state) if len(q_pos) else np.zeros(0, dtype=np.int64)
        mem_ids = self._quantize(sig["retrieved_mem"], self.c_mem) if len(q_pos) else np.zeros(0, dtype=np.int64)
        prv_ids = self._quantize(sig["prev_passage"], self.c_prev) if len(q_pos) else np.zeros(0, dtype=np.int64)
        sh_vals = sig["tree_shift"] if len(q_pos) else np.zeros(0, dtype=np.float32)

        feats_out: List[Dict[str, int]] = []
        tgts_out: List[int] = []
        ek_out: List[List[Tuple[Any, ...]]] = []

        prev_st_id = 0
        for pos in range(len(arr) - 1):
            y = int(arr[pos + 1])
            idx = pos_to_idx.get(pos)
            cur_st = int(st_ids[idx]) if idx is not None else 0
            cur_mem = int(mem_ids[idx]) if idx is not None else 0
            cur_prv = int(prv_ids[idx]) if idx is not None else 0
            sh_v = float(sh_vals[idx]) if idx is not None else 0.0
            sh_bin = sum(1 for e in self.shift_edges if sh_v >= e)

            if y > 0:
                t0 = int(arr[pos])
                t1 = int(arr[pos - 1]) if pos >= 1 else 0
                t2 = int(arr[pos - 2]) if pos >= 2 else 0
                f: Dict[str, int] = {
                    "p_state": cur_st,
                    "p_state_lag1": prev_st_id,
                    "p_mem": cur_mem,
                    "p_prev": cur_prv,
                    "p_shift": sh_bin,
                    "p_st_t0": (cur_st << 13) | t0,
                    "p_mem_t0": (cur_mem << 13) | t0,
                    "p_st_bg01": (cur_st << 26) | (t1 << 13) | t0,
                }
                if self.config.include_surface:
                    f["t0"] = t0
                    f["t1"] = t1
                    f["bg01"] = (t1 << 13) | t0
                    f["tg012"] = (t2 << 26) | (t1 << 13) | t0
                feats_out.append(f)
                tgts_out.append(y)

                ek: List[Tuple[Any, ...]] = []
                if pos >= 3:
                    ek.append(("s4", int(arr[pos - 3]), t2, t1, t0))
                if pos >= 2:
                    ek.append(("s3", t2, t1, t0))
                if pos >= 1:
                    ek.append(("s2", t1, t0))
                # Perceptual-context episode key: same perceptual state + surface token
                ek.append(("ps", cur_st, t0))
                ek_out.append(ek)
            prev_st_id = cur_st

        return feats_out, tgts_out, ek_out


class RawSurfaceTextAdapter:
    """Zero-neural baseline input adapter emitting surface character features ONLY."""

    def extract_document(
        self,
        seq: Sequence[int],
    ) -> Tuple[List[Dict[str, int]], List[int], List[List[Tuple[Any, ...]]]]:
        arr = np.asarray(seq, dtype=np.int64).reshape(-1)
        feats_out: List[Dict[str, int]] = []
        tgts_out: List[int] = []
        ek_out: List[List[Tuple[Any, ...]]] = []
        for pos in range(len(arr) - 1):
            y = int(arr[pos + 1])
            if y <= 0:
                continue
            t0 = int(arr[pos])
            t1 = int(arr[pos - 1]) if pos >= 1 else 0
            t2 = int(arr[pos - 2]) if pos >= 2 else 0
            feats_out.append({
                "t0": t0,
                "t1": t1,
                "t2": t2,
                "bg01": (t1 << 13) | t0,
                "tg012": (t2 << 26) | (t1 << 13) | t0,
            })
            tgts_out.append(y)
            ek: List[Tuple[Any, ...]] = []
            if pos >= 3:
                ek.append(("s4", int(arr[pos - 3]), t2, t1, t0))
            if pos >= 2:
                ek.append(("s3", t2, t1, t0))
            if pos >= 1:
                ek.append(("s2", t1, t0))
            ek_out.append(ek)
        return feats_out, tgts_out, ek_out


class SensorDiscretizerAdapter:
    """Pure non-neural sensor input adapter mapping continuous vectors to discrete bin tuples."""

    def __init__(self, dim_edges: Sequence[Tuple[int, Tuple[float, ...]]]) -> None:
        self.dim_edges = [(int(i), tuple(float(e) for e in edges)) for i, edges in dim_edges]

    def state_key(self, obs: Sequence[float]) -> Tuple[int, ...]:
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        bins = []
        for idx, edges in self.dim_edges:
            v = float(arr[idx])
            bins.append(sum(1 for e in edges if v >= e))
        return tuple(bins)

    def extract(self, obs: Sequence[float]) -> Dict[str, int]:
        sk = self.state_key(obs)
        return {f"s{i}": b for i, b in enumerate(sk)}


class NeuralPerceptualEncoder:
    """Pluggable neural Input Adapter implementing ``core.arch.interfaces.Encoder``.

    Plugs directly into the ONE unified ``core.arch.build_search_system(..., encoder=...)``
    base while enforcing strict separation of concerns:
      - Reads raw unstructured token-window observations (e.g. a stream of character IDs)
        and runs a frozen neural encoder STRICTLY to extract perceptual hidden vectors
        (``s_final``, ``retrieved_mem``, ``tree_shift``).
      - Completely strips & ignores any neural prediction/output head (``W_out`` is NEVER
        used to produce logits, probabilities, values, or actions!).
      - Projects perceptual representations via unsupervised SVD/PCA into a compact
        ``proj_dim`` continuous coordinate vector returned as ``State`` so the unified
        non-neural ``System`` (WorldModel, Forest/BoundaryRules, ExperienceTree, Planner)
        performs 100% of learning, memory, planning, and decision-making!
    """

    def __init__(
        self,
        neural_encoder: Any,
        *,
        vocab_size: int,
        ctx_len: int,
        proj_dim: int = 12,
        obs_is_normalized: bool = True,
        append_raw_tail: int = 1,
        max_window: int = 64,
    ) -> None:
        self._encoder = neural_encoder
        self.vocab_size = int(vocab_size)
        self.ctx_len = int(ctx_len)
        self.proj_dim = int(proj_dim)
        self.obs_is_normalized = bool(obs_is_normalized)
        self.append_raw_tail = max(int(append_raw_tail), 0)
        self.max_window = max(int(max_window), self.ctx_len + 2)
        self._mean: Optional[np.ndarray] = None
        self._proj: Optional[np.ndarray] = None  # (d, proj_dim)
        self._scale: Optional[np.ndarray] = None
        self._cache: Dict[Tuple[int, ...], np.ndarray] = {}
        self._history_toks: List[int] = []

    @property
    def dim(self) -> int:
        # proj_dim continuous perceptual coords + tree_shift + optional raw tail coords
        return self.proj_dim + 1 + self.append_raw_tail

    def reset(self) -> None:
        self._history_toks.clear()

    def snapshot_history(self) -> Tuple[int, ...]:
        """Bounded incoming prefix needed when replay starts mid-episode."""
        return tuple(self._history_toks)

    def restore_history(self, tokens: Sequence[int]) -> None:
        self._history_toks = list(tokens[-self.max_window:])

    def _raw_perceptual_last(self, seq_ids: Sequence[int]) -> Tuple[np.ndarray, float]:
        """Run perceptual encoder on prefix ``seq_ids`` and return ONLY (s_final[-1], tree_shift[-1])."""
        arr = np.asarray(seq_ids, dtype=np.int64).reshape(-1)
        if not len(arr):
            d = int(self._encoder.config.dim)
            return np.zeros(d, dtype=np.float64), 0.0
        # Append a dummy target token (never read causally by prefix positions!) so extract_document_signals
        # computes the exact causal perceptual state at the final prefix token arr[-1]!
        ext = np.empty(len(arr) + 1, dtype=np.int64)
        ext[:-1] = arr
        ext[-1] = 1
        raw = _perceptual_signals(self._encoder, ext)
        # Explicitly ignore raw['probs'] and raw['logits']!
        s_vec = np.asarray(raw["s_final"][-1], dtype=np.float64)
        sh_val = float(raw["tree_shift"][-1]) if len(raw["tree_shift"]) > 0 else 0.0
        return s_vec, sh_val

    def fit_unsupervised(self, docs: Sequence[Sequence[int]], *, max_samples: int = 8000, seed: int = 19) -> Dict[str, Any]:
        """Fit unsupervised PCA projection strictly on unlabeled perceptual states (ZERO target labels!)."""
        vecs: List[np.ndarray] = []
        for d in docs:
            arr = np.asarray(d, dtype=np.int64).reshape(-1)
            if len(arr) < 2:
                continue
            raw = _perceptual_signals(self._encoder, arr)
            # Explicitly discard logits/probs; keep ONLY perceptual hidden vector s_final
            vecs.append(np.asarray(raw["s_final"], dtype=np.float64))
        if not vecs:
            raise ValueError("No perceptual states extracted for PCA fitting")
        X = np.concatenate(vecs, axis=0)
        if len(X) > max_samples:
            rng = np.random.default_rng(seed)
            X = X[rng.choice(len(X), size=max_samples, replace=False)]
        self._mean = X.mean(axis=0)
        Xc = X - self._mean
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.proj_dim, Vt.shape[0])
        proj = np.zeros((X.shape[1], self.proj_dim), dtype=np.float64)
        proj[:, :k] = Vt[:k].T
        self._proj = proj
        Z = Xc @ proj
        std = Z.std(axis=0)
        self._scale = np.where(std > 1e-6, 1.0 / std, 1.0)
        self._cache.clear()
        var_exp = float((S[:k] ** 2).sum() / max(float((S ** 2).sum()), 1e-12))
        return {"samples": int(len(X)), "proj_dim": self.proj_dim, "variance_explained": round(var_exp, 4)}

    def encode_sequence(self, seq_ids: Sequence[int], tail_extras: Optional[Sequence[float]] = None) -> np.ndarray:
        """Encode an explicit token sequence into a compact perceptual coordinate vector (ZERO logits!)."""
        key = tuple(int(t) for t in seq_ids[-self.max_window:])
        cached = self._cache.get(key)
        if cached is None:
            s_vec, sh_val = self._raw_perceptual_last(key)
            if self._proj is not None and self._mean is not None and self._scale is not None:
                z = ((s_vec - self._mean) @ self._proj) * self._scale
            else:
                z = s_vec[: self.proj_dim]
                if len(z) < self.proj_dim:
                    z = np.pad(z, (0, self.proj_dim - len(z)))
            cached = np.concatenate([z, [sh_val]]).astype(np.float64)
            if len(self._cache) < 20000:
                self._cache[key] = cached
        if self.append_raw_tail > 0:
            if tail_extras is not None:
                tail = np.asarray(tail_extras, dtype=np.float64).reshape(-1)[: self.append_raw_tail]
                if len(tail) < self.append_raw_tail:
                    tail = np.pad(tail, (0, self.append_raw_tail - len(tail)))
            else:
                tail = np.zeros(self.append_raw_tail, dtype=np.float64)
            return np.concatenate([cached, tail])
        return cached.copy()

    def encode(self, obs: np.ndarray, history: np.ndarray) -> State:
        """Standard ``core.arch.interfaces.Encoder`` entrypoint for ``System``."""
        del history
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        tok_raw = arr[: self.ctx_len]
        if self.obs_is_normalized:
            toks = [int(np.clip(round(float(v) * self.vocab_size), 0, self.vocab_size - 1)) for v in tok_raw]
        else:
            toks = [int(np.clip(round(float(v)), 0, self.vocab_size - 1)) for v in tok_raw]
        # Strip leading 0-padding if fixed-width utterance window is shorter than ctx_len
        nz = 0
        while nz < len(toks) - 2 and toks[nz] == 0:
            nz += 1
        toks = toks[nz:]
        if not self._history_toks:
            self._history_toks = list(toks)
        else:
            # Append latest observed token if stream stepped by 1, else sync window
            if len(toks) == 1 or (
                len(toks) >= 2 and self._history_toks[-(len(toks) - 1):] == toks[:-1]
            ):
                self._history_toks.append(toks[-1])
            elif self._history_toks[-len(toks):] != toks:
                self._history_toks = list(toks)
            if len(self._history_toks) > self.max_window:
                self._history_toks = self._history_toks[-self.max_window:]
        tail = arr[self.ctx_len:] if len(arr) > self.ctx_len else None
        return State(self.encode_sequence(self._history_toks, tail_extras=tail))

    def observe(self, transition: Transition) -> None:
        pass

    def fit(self, transitions: Sequence[Transition]) -> None:
        pass
