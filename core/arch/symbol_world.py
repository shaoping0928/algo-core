"""Discrete-symbol / text learning natively integrated into ``core/arch``.

Every character in the configured charset is represented as a dedicated
``Node`` inside ``NodeBank``:
  - ``SymbolEncoder`` (implements ``Encoder``): maps a symbol/character ID to
    its dedicated node activation vector in ``NodeBank``.
  - ``NodeBank.circuit_field`` (``NodeCircuitField``): provides all in-place
    multi-timescale temporal memory (``v_cap``, ``v_int``, ``v_diff``,
    ``v_out``, per-node ``R``/``C``) with ``EdgeBank`` inter-node conduction.
  - ``EdgeBank``: stores real observed symbol-to-symbol transition edges.
  - ``ExperienceTree`` (optional): records real committed symbol transitions.
  - ``SymbolWorldModel``: reads next-symbol probabilities directly from the
    live ``NodeCircuitField`` potentials via a bottleneck readout head, with
    read-only snapshot forking for evaluation and open-loop continuation.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .edges import EdgeBank
from .experience_tree import ExperienceTree
from .node_circuit import _load_opencl_accelerator
from .nodes import Node, NodeBank
from .types import Signal, State, Transition


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(np.clip(shifted, -30.0, 0.0))
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


class SymbolEncoder:
    """``Encoder`` assigning one dedicated ``Node`` in ``NodeBank`` per character."""

    def __init__(self, charset: Sequence[str]) -> None:
        itos: List[str] = []
        seen: set[str] = set()
        for ch in charset:
            if ch not in seen:
                seen.add(ch)
                itos.append(str(ch))
        if len(itos) < 2:
            raise ValueError("charset must contain at least 2 distinct symbols")
        self.itos: List[str] = itos
        self.vocab: Dict[str, int] = {ch: i for i, ch in enumerate(itos)}
        self._node_ids = np.arange(len(itos), dtype=int)

    @property
    def dim(self) -> int:
        return len(self.itos)

    def reset(self) -> None:
        pass

    def symbol_id(self, symbol: str | int) -> int:
        if isinstance(symbol, (int, np.integer)):
            idx = int(symbol)
            return idx if 0 <= idx < self.dim else 0
        return int(self.vocab.get(str(symbol), 0))

    def encode_text(self, text: str) -> np.ndarray:
        vget = self.vocab.get
        return np.fromiter((vget(ch, 0) for ch in text), dtype=np.int32, count=len(text))

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        n = len(self.itos)
        return "".join(self.itos[int(t)] if 0 <= int(t) < n else "?" for t in tokens)

    def one_hot(self, symbol: str | int) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=float)
        vec[self.symbol_id(symbol)] = 1.0
        return vec

    def encode(self, obs: np.ndarray, history: np.ndarray | None = None) -> State:
        del history
        arr = np.asarray(obs, dtype=float).reshape(-1)
        if arr.size == 1:
            vec = self.one_hot(int(round(float(arr[0]))))
        elif arr.size == self.dim:
            vec = arr.copy()
        else:
            vec = self.one_hot(int(round(float(arr[-1]))))
        return State(
            vec,
            node_ids=self._node_ids.copy(),
            observed_mask=np.ones(self.dim, dtype=bool),
        )

    def observe(self, transition: Transition) -> None:
        del transition

    def fit(self, transitions: Sequence[Transition]) -> None:
        del transitions

    def build_node_bank(self, *, circuit_gpu: bool = False) -> NodeBank:
        """Create a ``NodeBank`` with one dedicated observed ``Node`` per character."""
        nodes = [
            Node(
                id=i,
                name=f"sym_{i}",
                kind="observed",
                start=i,
                stop=i + 1,
                observed=True,
            )
            for i in range(self.dim)
        ]
        bank = NodeBank(nodes, circuit_field=True, circuit_gpu=bool(circuit_gpu))
        # Discrete symbol streams advance 1 full step per token.
        bank.circuit_field.dt = 1.0
        bank.circuit_field.r_min = 1.1
        bank.circuit_field.r_max = 6.0
        bank.circuit_field.c_min = 1.1
        bank.circuit_field.c_max = 4.0
        return bank


class SymbolWorldModel:
    """Discrete-symbol world model running directly on ``NodeBank`` + ``NodeCircuitField`` + ``EdgeBank``.

    All temporal memory is held inside ``node_bank.circuit_field`` (one RC +
    integrator + differentiator circuit per character node, coupled through
    ``edge_bank``). A compact bottleneck readout maps the ``4 * V`` circuit
    potentials to next-symbol logits ``P(next | circuit_snapshot)``.
    """

    def __init__(
        self,
        encoder: SymbolEncoder,
        node_bank: NodeBank,
        edge_bank: EdgeBank,
        *,
        hidden_dim: int = 128,
        batch_size: int = 64,
        lr: float = 0.008,
        min_lr_ratio: float = 0.15,
        weight_decay: float = 1e-5,
        grad_clip: float = 2.0,
        max_edges_per_node: int = 12,
        experience_tree: Optional[ExperienceTree] = None,
        use_gpu: bool = False,
        seed: int = 0,
    ) -> None:
        if node_bank.circuit_field is None:
            raise ValueError("SymbolWorldModel requires node_bank with circuit_field enabled")
        if int(node_bank.dim) != int(encoder.dim):
            raise ValueError("node_bank.dim must match encoder.dim (one Node per character)")
        self.encoder = encoder
        self.node_bank = node_bank
        self.edge_bank = edge_bank
        self.experience_tree = experience_tree
        self.vocab_size = int(encoder.dim)
        self.hidden_dim = max(int(hidden_dim), 16)
        self.batch_size = max(int(batch_size), 1)
        self.lr = float(lr)
        self.min_lr_ratio = float(min_lr_ratio)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.max_edges_per_node = max(int(max_edges_per_node), 1)
        self.use_gpu = bool(use_gpu)
        self.seed = int(seed)

        self.gpu = _load_opencl_accelerator() if self.use_gpu else None
        self.backend = (
            f"opencl:{self.gpu.device_name}" if self.gpu is not None else "cpu"
        )

        self.total_tokens_trained: int = 0
        self.last_loss: float = float("nan")
        self._opt_step: int = 0
        self._adam_m: Dict[str, np.ndarray] = {}
        self._adam_v: Dict[str, np.ndarray] = {}
        self._last_sym: Optional[int] = None
        self._coupling_cache: Optional[np.ndarray] = None
        self._coupling_csr_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        self._init_readout()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["gpu"] = None
        state["backend"] = "cpu"
        state["_coupling_cache"] = None
        state["_coupling_csr_cache"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.gpu = _load_opencl_accelerator() if getattr(self, "use_gpu", False) else None
        self.backend = (
            f"opencl:{self.gpu.device_name}" if self.gpu is not None else "cpu"
        )
        self._coupling_cache = None
        self._coupling_csr_cache = None

    def _init_readout(self) -> None:
        rng = np.random.default_rng(self.seed)
        V = self.vocab_size
        # [current_node_value] + [v_cap, v_int, v_diff, v_out] per character node
        F = 5 * V
        H = self.hidden_dim
        self.W1 = rng.normal(0.0, float(1.0 / np.sqrt(F)), (F, H)).astype(np.float32)
        self.b1 = np.zeros(H, dtype=np.float32)
        self.W2 = rng.normal(0.0, float(1.0 / np.sqrt(H)), (H, V)).astype(np.float32)
        self.b2 = np.zeros(V, dtype=np.float32)

    @property
    def circuit(self):
        return self.node_bank.circuit_field

    def reset_state(self) -> np.ndarray:
        """Reset live ``NodeCircuitField`` potentials and return initial snapshot."""
        self.circuit.reset()
        self._last_sym = None
        return self.circuit.snapshot()

    def _get_coupling(self) -> Optional[np.ndarray]:
        if self._coupling_cache is None:
            self._coupling_cache = self.circuit.coupling_matrix(
                self.node_bank.nodes, self.edge_bank,
            )
        return self._coupling_cache

    def _get_coupling_csr(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sparse CSR of ``coupling.T`` (indexed by destination node) from ``EdgeBank``.

        Mathematically identical to ``NodeCircuitField.coupling_matrix``:
        ``drive_spread[b, dst] = sum_{src -> dst} (coupling_gain * w) * v_cap[b, src]``.
        """
        if self._coupling_csr_cache is not None:
            return self._coupling_csr_cache
        V = self.vocab_size
        gain = float(self.circuit.coupling_gain)
        row_ptr = np.zeros(V + 1, dtype=np.int32)
        cols: List[int] = []
        dsts: List[int] = []
        vals: List[float] = []
        if gain != 0.0:
            for dst in range(V):
                row_ptr[dst] = len(cols)
                edges = self.edge_bank.edges_of(target=dst)
                if edges:
                    acc: Dict[int, float] = {}
                    for edge in edges:
                        src = int(edge.source)
                        if 0 <= src < V and src != dst:
                            acc[src] = acc.get(src, 0.0) + gain * float(edge.weight)
                    for src, w in acc.items():
                        cols.append(src)
                        dsts.append(dst)
                        vals.append(w)
            row_ptr[V] = len(cols)
        col_idx = np.asarray(cols, dtype=np.int32)
        dst_idx = np.asarray(dsts, dtype=np.int32)
        val_arr = np.asarray(vals, dtype=np.float32)
        self._coupling_csr_cache = (row_ptr, col_idx, val_arr, dst_idx)
        return self._coupling_csr_cache

    def _refresh_edges_from_stream(self, arr: np.ndarray) -> None:
        """Populate ``EdgeBank`` with directed symbol transition edges from real stream."""
        counts: Dict[int, Counter] = {}
        for i in range(len(arr) - 1):
            s = int(arr[i])
            d = int(arr[i + 1])
            if s > 0 and d > 0 and s != d:
                c = counts.get(s)
                if c is None:
                    c = Counter()
                    counts[s] = c
                c[d] += 1
        for src, cmap in counts.items():
            tot = float(sum(cmap.values()))
            if tot <= 0.0:
                continue
            for dst, cnt in cmap.most_common(self.max_edges_per_node):
                self.edge_bank.observe(
                    source=src, target=dst, kind="transition", amount=int(cnt),
                )
        # Invalidate cached coupling matrices so NodeCircuitField picks up new edges
        self._coupling_cache = None
        self._coupling_csr_cache = None

    def _adapt_node_time_constants(self, arr: np.ndarray) -> None:
        """Set per-character-node R/C in ``NodeCircuitField`` from empirical symbol rarity.

        Frequent function characters get lower capacitance (faster RC decay),
        while rarer content characters get higher capacitance (slower decay so
        their topic activation persists across longer contexts).
        """
        counts = np.bincount(arr, minlength=self.vocab_size).astype(float)
        total = max(float(counts.sum()), 1.0)
        cf = self.circuit
        for i in range(self.vocab_size):
            if counts[i] <= 0.0:
                continue
            # Rarity score in [0, 1]
            idf = float(np.log(total / counts[i]))
            rarity = float(np.clip(idf / max(np.log(total), 1.0), 0.0, 1.0))
            cf.C[i] = float(cf.c_min + (cf.c_max - cf.c_min) * rarity)
            cf.R[i] = float(cf.r_min + (cf.r_max - cf.r_min) * rarity)

    def _rollout_circuit_window_cpu(
        self,
        sym_window: np.ndarray,
        state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Run ``NodeCircuitField`` across a ``(B, W)`` symbol window on CPU, carrying ``(vc, vi)``."""
        B, W = sym_window.shape
        V = self.vocab_size
        cf = self.circuit
        row_ptr, col_idx, val_arr, dst_idx = self._get_coupling_csr()
        del row_ptr
        has_edges = len(val_arr) > 0
        dense_coupling = self._get_coupling().astype(np.float32) if (has_edges and V <= 512) else None

        c = np.maximum(cf.C.astype(np.float32), np.float32(1e-4))
        r = np.maximum(cf.R.astype(np.float32), np.float32(1e-4))
        dt = np.float32(cf.dt)
        decay = np.maximum(np.float32(1.0) - dt / (r * c), np.float32(0.0))[None, :]
        inv_c = (dt / c)[None, :]
        a_int = np.float32(cf.alpha_int)
        one_m_a = np.float32(1.0 - cf.alpha_int)
        wc = np.float32(cf.w_cap)
        wi = np.float32(cf.w_int)
        wd = np.float32(cf.w_diff)

        out = np.empty((B, W, 5 * V), dtype=np.float32)
        rows = np.arange(B)
        vc: Optional[np.ndarray] = None if state is None else state[0]
        vi: Optional[np.ndarray] = None if state is None else state[1]

        for t in range(W):
            syms = sym_window[:, t]
            one_hot = np.zeros((B, V), dtype=np.float32)
            one_hot[rows, syms] = np.float32(1.0)
            if vc is None or vi is None:
                vc = one_hot.copy()
                vi = one_hot.copy()
            else:
                drive = one_hot.copy()
                if has_edges:
                    if dense_coupling is not None:
                        drive += vc @ dense_coupling
                    else:
                        for b in range(B):
                            drive[b] += np.bincount(
                                dst_idx, weights=vc[b, col_idx] * val_arr, minlength=V,
                            ).astype(np.float32)
                vc = decay * vc + inv_c * drive
                vi = one_m_a * vi + a_int * vc
            vd = vc - vi
            vo = np.tanh(wc * vc + wi * vi + wd * vd)
            out[:, t, :V] = one_hot
            out[:, t, V + 0 :: 4] = vc
            out[:, t, V + 1 :: 4] = vi
            out[:, t, V + 2 :: 4] = vd
            out[:, t, V + 3 :: 4] = vo
        assert vc is not None and vi is not None
        return out, (vc, vi)

    def _rollout_circuit_batch(self, sym_streams: np.ndarray) -> np.ndarray:
        """Run ``NodeCircuitField`` across ``(B, L)`` symbol streams."""
        out, _ = self._rollout_circuit_window_cpu(sym_streams, state=None)
        return out

    def _step_snapshot(self, symbol: int, prev_snapshot: Optional[np.ndarray]) -> np.ndarray:
        """Advance a detached ``[node_value, circuit]`` snapshot by one symbol (read-only)."""
        sym = self.encoder.symbol_id(symbol)
        V = self.vocab_size
        if prev_snapshot is None:
            state = None
        else:
            circ_prev = prev_snapshot[V:]
            vc_prev = np.ascontiguousarray(circ_prev[0::4], dtype=np.float32)[None, :]
            vi_prev = np.ascontiguousarray(circ_prev[1::4], dtype=np.float32)[None, :]
            state = (vc_prev, vi_prev)
        out, _ = self._rollout_circuit_window_cpu(np.array([[sym]], dtype=np.int32), state=state)
        return out[0, 0]

    def _live_feature(self) -> np.ndarray:
        one_hot = (
            self.encoder.one_hot(self._last_sym)
            if self._last_sym is not None
            else np.zeros(self.vocab_size, dtype=float)
        )
        return np.concatenate([one_hot, self.circuit.snapshot()]).astype(np.float32)

    def observe(self, symbol: str | int, *, record_experience: bool = False) -> np.ndarray:
        """Advance live ``NodeBank.circuit_field`` in-place on one real symbol."""
        sym = self.encoder.symbol_id(symbol)
        prev_sym = self._last_sym
        one_hot = self.encoder.one_hot(sym)
        self.circuit.step(one_hot, self.node_bank.nodes, self.edge_bank)
        if record_experience and prev_sym is not None and self.experience_tree is not None:
            tr = Transition(
                obs=np.array([float(prev_sym)], dtype=float),
                action=sym,
                next_obs=np.array([float(sym)], dtype=float),
                signal=Signal(dopamine=0.0, pain=0.0),
                episode=0,
                step=len(self.experience_tree.frames),
            )
            self.experience_tree.append(tr)
        self._last_sym = sym
        return self.circuit.snapshot()

    def predict_logits(self, snapshot: Optional[np.ndarray] = None) -> np.ndarray:
        """Read next-symbol logits directly from ``NodeBank`` + ``NodeCircuitField``."""
        snap = self._live_feature() if snapshot is None else np.asarray(snapshot, dtype=np.float32)
        x = snap.astype(np.float32, copy=False)
        h = np.tanh(x @ self.W1 + self.b1)
        return (h @ self.W2 + self.b2).astype(np.float32)

    def predict_probs(self, snapshot: Optional[np.ndarray] = None) -> np.ndarray:
        return _softmax(self.predict_logits(snapshot))

    def propose_top_k(
        self,
        *,
        k: int = 8,
        snapshot: Optional[np.ndarray] = None,
        exclude_unk: bool = False,
    ) -> List[Tuple[int, float]]:
        probs = self.predict_probs(snapshot)
        if exclude_unk and len(probs) > 1:
            probs = probs.copy()
            probs[0] = 0.0
            s = float(probs.sum())
            if s > 0.0:
                probs /= s
        kk = min(max(int(k), 1), len(probs))
        top_idx = np.argpartition(-probs, kk - 1)[:kk]
        top_idx = top_idx[np.argsort(-probs[top_idx])]
        return [(int(i), float(probs[i])) for i in top_idx]

    def _adam_update(self, grads: Dict[str, np.ndarray], lr_cur: float) -> None:
        self._opt_step += 1
        t = self._opt_step
        b1, b2, eps = 0.9, 0.999, 1e-8
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        scale = min(1.0, self.grad_clip / max(float(np.sqrt(total_sq)), 1e-8))
        bc1 = 1.0 - b1 ** t
        bc2 = 1.0 - b2 ** t
        for name, g in grads.items():
            param = getattr(self, name)
            gg = g * scale
            if self.weight_decay > 0.0 and param.ndim >= 2:
                gg = gg + self.weight_decay * param
            m = self._adam_m.get(name)
            v = self._adam_v.get(name)
            if m is None:
                m = np.zeros_like(param)
                v = np.zeros_like(param)
                self._adam_m[name] = m
                self._adam_v[name] = v
            m *= b1
            m += (1.0 - b1) * gg
            v *= b2
            v += (1.0 - b2) * (gg * gg)
            param -= np.float32(lr_cur) * ((m / bc1) / (np.sqrt(v / bc2) + eps)).astype(np.float32)

    def _fit_stream_gpu(
        self,
        inp_streams: np.ndarray,
        tgt_streams: np.ndarray,
        *,
        epochs: int,
        window_steps: int,
        log_every: int,
    ) -> None:
        """Streaming OpenCL GPU training of ``NodeCircuitField`` rollout + bottleneck readout."""
        gpu = self.gpu
        assert gpu is not None
        B, L = inp_streams.shape
        V = self.vocab_size
        F = 5 * V
        H = self.hidden_dim
        bs = self.batch_size
        cf = self.circuit

        row_ptr, col_idx, val_arr, _ = self._get_coupling_csr()
        has_edges = len(val_arr) > 0
        if not has_edges:
            col_idx = np.zeros(1, dtype=np.int32)
            val_arr = np.zeros(1, dtype=np.float32)

        def _get_mv(name: str, shape: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
            m = self._adam_m.get(name)
            v = self._adam_v.get(name)
            if m is None or m.shape != shape:
                m = np.zeros(shape, dtype=np.float32)
                v = np.zeros(shape, dtype=np.float32)
                self._adam_m[name] = m
                self._adam_v[name] = v
            return (
                np.ascontiguousarray(m, dtype=np.float32),
                np.ascontiguousarray(v, dtype=np.float32),
            )

        mW1, vW1 = _get_mv("W1", self.W1.shape)
        mb1, vb1 = _get_mv("b1", self.b1.shape)
        mW2, vW2 = _get_mv("W2", self.W2.shape)
        mb2, vb2 = _get_mv("b2", self.b2.shape)

        bufs: List[object] = []

        def _buf_from(arr: np.ndarray, read_only: bool = False):
            b = gpu.create_buffer_from_array(np.ascontiguousarray(arr), read_only=read_only)
            bufs.append(b)
            return b

        def _buf_empty(nbytes: int):
            b = gpu.create_empty_buffer(nbytes)
            bufs.append(b)
            return b

        try:
            # Parameters & Adam states resident on GPU
            b_W1 = _buf_from(self.W1.astype(np.float32))
            b_b1 = _buf_from(self.b1.astype(np.float32))
            b_W2 = _buf_from(self.W2.astype(np.float32))
            b_b2 = _buf_from(self.b2.astype(np.float32))
            b_mW1, b_vW1 = _buf_from(mW1), _buf_from(vW1)
            b_mb1, b_vb1 = _buf_from(mb1), _buf_from(vb1)
            b_mW2, b_vW2 = _buf_from(mW2), _buf_from(vW2)
            b_mb2, b_vb2 = _buf_from(mb2), _buf_from(vb2)

            # Training scratch buffers
            b_xb = _buf_empty(bs * F * 4)
            b_yb = _buf_empty(bs * 4)
            b_hpre = _buf_empty(bs * H * 4)
            b_h = _buf_empty(bs * H * 4)
            b_logits = _buf_empty(bs * V * 4)
            b_losses = _buf_empty(bs * 4)
            b_dh = _buf_empty(bs * H * 4)
            b_gW1 = _buf_empty(F * H * 4)
            b_gb1 = _buf_empty(H * 4)
            b_gW2 = _buf_empty(H * V * 4)
            b_gb2 = _buf_empty(V * 4)

            # Circuit rollout GPU buffers
            b_row_ptr = _buf_from(row_ptr, read_only=True)
            b_col_idx = _buf_from(col_idx, read_only=True)
            b_vals = _buf_from(val_arr, read_only=True)
            b_r = _buf_from(cf.R.astype(np.float32), read_only=True)
            b_c = _buf_from(cf.C.astype(np.float32), read_only=True)
            b_iin = _buf_empty(B * V * 4)
            b_vcap = _buf_empty(B * V * 4)
            b_vint = _buf_empty(B * V * 4)
            b_vdiff = _buf_empty(B * V * 4)
            b_vout = _buf_empty(B * V * 4)

            # Reusable host staging buffers
            h_pre = np.empty((bs, H), dtype=np.float32)
            dh_raw = np.empty((bs, H), dtype=np.float32)
            row_losses = np.empty(bs, dtype=np.float32)
            b1_host = self.b1.astype(np.float32).copy()

            iin_host = np.empty((B, V), dtype=np.float32)
            vc_host = np.empty((B, V), dtype=np.float32)
            vi_host = np.empty((B, V), dtype=np.float32)
            vd_host = np.empty((B, V), dtype=np.float32)
            vo_host = np.empty((B, V), dtype=np.float32)
            rows_b = np.arange(B)

            # Estimate total mini-batches across all epochs for cosine LR schedule
            n_valid_total = int(np.sum(tgt_streams > 0))
            steps_per_ep = max(n_valid_total // bs, 1)
            total_steps = max(int(epochs) * steps_per_ep, 1)
            step_idx = 0
            rng = np.random.default_rng(self.seed)

            for ep in range(int(epochs)):
                ep_losses: List[float] = []
                initialized = False
                for w0 in range(0, L, window_steps):
                    w1 = min(w0 + window_steps, L)
                    W = w1 - w0
                    sym_win = inp_streams[:, w0:w1]
                    tgt_win = tgt_streams[:, w0:w1]

                    # 1. Roll out NodeCircuitField across (B, W) on GPU (continuous across windows!)
                    X_win = np.empty((B, W, F), dtype=np.float32)
                    for t in range(W):
                        syms = sym_win[:, t]
                        one_hot = np.zeros((B, V), dtype=np.float32)
                        one_hot[rows_b, syms] = np.float32(1.0)
                        if not initialized:
                            vc_host[:] = one_hot
                            vi_host[:] = one_hot
                            vd_host.fill(0.0)
                            np.tanh(
                                np.float32(cf.w_cap + cf.w_int) * one_hot,
                                out=vo_host,
                            )
                            gpu.write_buffer(b_vcap, vc_host)
                            gpu.write_buffer(b_vint, vi_host)
                            initialized = True
                        else:
                            if has_edges:
                                gpu.launch_spmv_batch(
                                    B, V, b_row_ptr, b_col_idx, b_vals, b_vcap, b_iin,
                                )
                                gpu.read_buffer(b_iin, iin_host)
                                iin_host[rows_b, syms] += np.float32(1.0)
                            else:
                                iin_host[:] = one_hot
                            gpu.write_buffer(b_iin, iin_host)
                            gpu.launch_circuit_step(
                                B * V, V,
                                cf.dt, cf.alpha_int, cf.w_cap, cf.w_int, cf.w_diff,
                                b_iin, b_r, b_c, b_vcap, b_vint, b_vdiff, b_vout,
                            )
                            gpu.read_buffer(b_vcap, vc_host)
                            gpu.read_buffer(b_vint, vi_host)
                            gpu.read_buffer(b_vdiff, vd_host)
                            gpu.read_buffer(b_vout, vo_host)
                        X_win[:, t, :V] = one_hot
                        X_win[:, t, V + 0 :: 4] = vc_host
                        X_win[:, t, V + 1 :: 4] = vi_host
                        X_win[:, t, V + 2 :: 4] = vd_host
                        X_win[:, t, V + 3 :: 4] = vo_host

                    # 2. Shuffle valid samples inside this window and train mini-batches on GPU
                    X_flat = X_win.reshape(B * W, F)
                    y_flat = tgt_win.reshape(B * W)
                    valid = np.flatnonzero(y_flat > 0)
                    if len(valid) < bs:
                        continue
                    perm = rng.permutation(valid)
                    for s in range(0, len(perm) - bs + 1, bs):
                        idx = perm[s : s + bs]
                        xb = np.ascontiguousarray(X_flat[idx], dtype=np.float32)
                        yb = np.ascontiguousarray(y_flat[idx], dtype=np.int32)
                        gpu.write_buffer(b_xb, xb)
                        gpu.write_buffer(b_yb, yb)

                        # Forward: h = tanh(xb @ W1 + b1); logits = h @ W2 + b2
                        gpu.launch_sgemm(bs, H, F, b_xb, b_W1, b_hpre)
                        gpu.read_buffer(b_hpre, h_pre)
                        h = np.tanh(h_pre + b1_host).astype(np.float32, copy=False)
                        gpu.write_buffer(b_h, h)

                        gpu.launch_sgemm(bs, V, H, b_h, b_W2, b_logits)
                        gpu.launch_softmax_ce_grad(bs, V, b_b2, b_yb, b_logits, b_losses)

                        # Backward on GPU
                        gpu.launch_sgemm(H, V, bs, b_h, b_logits, b_gW2, transA=True)
                        gpu.launch_col_sum(bs, V, b_logits, b_gb2)
                        gpu.launch_sgemm(bs, H, V, b_logits, b_W2, b_dh, transB=True)
                        gpu.read_buffer(b_dh, dh_raw)
                        dh = (dh_raw * (np.float32(1.0) - h * h)).astype(np.float32, copy=False)
                        gpu.write_buffer(b_dh, dh)
                        gpu.launch_sgemm(F, H, bs, b_xb, b_dh, b_gW1, transA=True)
                        gpu.launch_col_sum(bs, H, b_dh, b_gb1)

                        # Clip gradients & AdamW update on GPU
                        gpu.launch_clip_grad(F * H, self.grad_clip, b_gW1)
                        gpu.launch_clip_grad(H, self.grad_clip, b_gb1)
                        gpu.launch_clip_grad(H * V, self.grad_clip, b_gW2)
                        gpu.launch_clip_grad(V, self.grad_clip, b_gb2)

                        self._opt_step += 1
                        frac = min(float(step_idx) / float(total_steps), 1.0)
                        lr_cur = self.lr * (
                            self.min_lr_ratio
                            + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + np.cos(np.pi * frac))
                        )
                        bc1 = 1.0 - 0.9 ** self._opt_step
                        bc2 = 1.0 - 0.999 ** self._opt_step
                        lr_step = float(lr_cur * np.sqrt(bc2) / bc1)
                        wd_scale = float(max(0.0, 1.0 - lr_cur * self.weight_decay))

                        gpu.launch_adamw_update(F * H, lr_step, wd_scale, b_W1, b_gW1, b_mW1, b_vW1)
                        gpu.launch_adamw_update(H, lr_step, 1.0, b_b1, b_gb1, b_mb1, b_vb1)
                        gpu.launch_adamw_update(H * V, lr_step, wd_scale, b_W2, b_gW2, b_mW2, b_vW2)
                        gpu.launch_adamw_update(V, lr_step, 1.0, b_b2, b_gb2, b_mb2, b_vb2)

                        gpu.read_buffer(b_losses, row_losses)
                        gpu.read_buffer(b_b1, b1_host)
                        loss = float(np.mean(row_losses))
                        ep_losses.append(loss)
                        self.total_tokens_trained += bs
                        self.last_loss = loss
                        step_idx += 1
                        if log_every > 0 and step_idx % log_every == 0:
                            print(
                                f"  [SymbolWorldModel/GPU] ep={ep+1}/{epochs} "
                                f"step={step_idx}/{total_steps} loss={float(np.mean(ep_losses[-log_every:])):.4f}",
                                flush=True,
                            )

            # Sync trained weights & Adam states back to host
            gpu.finish()
            gpu.read_buffer(b_W1, self.W1)
            gpu.read_buffer(b_b1, self.b1)
            gpu.read_buffer(b_W2, self.W2)
            gpu.read_buffer(b_b2, self.b2)
            gpu.read_buffer(b_mW1, mW1)
            gpu.read_buffer(b_vW1, vW1)
            gpu.read_buffer(b_mb1, mb1)
            gpu.read_buffer(b_vb1, vb1)
            gpu.read_buffer(b_mW2, mW2)
            gpu.read_buffer(b_vW2, vW2)
            gpu.read_buffer(b_mb2, mb2)
            gpu.read_buffer(b_vb2, vb2)
            self._adam_m["W1"], self._adam_v["W1"] = mW1, vW1
            self._adam_m["b1"], self._adam_v["b1"] = mb1, vb1
            self._adam_m["W2"], self._adam_v["W2"] = mW2, vW2
            self._adam_m["b2"], self._adam_v["b2"] = mb2, vb2
        finally:
            for b in bufs:
                try:
                    gpu.release_buffer(b)
                except Exception:
                    pass

    def fit_stream(
        self,
        tokens: Sequence[int],
        *,
        epochs: int = 3,
        stream_chunks: int = 32,
        window_steps: int = 0,
        log_every: int = 0,
    ) -> "SymbolWorldModel":
        """Fit ``EdgeBank``, ``NodeCircuitField`` R/C, and circuit readout on a real stream."""
        arr = np.clip(np.asarray(tokens, dtype=np.int32).reshape(-1), 0, self.vocab_size - 1)
        n = len(arr)
        if n < 4:
            return self

        # 1. Populate EdgeBank transitions & per-character-node R/C time constants
        self._refresh_edges_from_stream(arr)
        self._adapt_node_time_constants(arr)

        # 2. Partition stream into B parallel continuous segments
        B = min(max(int(stream_chunks), 1), max((n - 1) // 8, 1))
        L = (n - 1) // B
        if L < 2:
            return self
        inp_streams = arr[: B * L].reshape(B, L)
        tgt_streams = arr[1 : B * L + 1].reshape(B, L)

        F = 5 * self.vocab_size
        # Bound per-window feature buffer to ~192 MB so V=4096 never OOMs
        max_rows = max(self.batch_size * 4, int((192 * 1024 * 1024) // max(F * 4, 1)))
        auto_w = max(1, min(L, max_rows // B))
        W = min(L, int(window_steps)) if int(window_steps) > 0 else auto_w

        if self.gpu is not None and int(np.sum(tgt_streams > 0)) >= self.batch_size:
            self._fit_stream_gpu(
                inp_streams, tgt_streams,
                epochs=int(epochs), window_steps=W, log_every=int(log_every),
            )
            return self

        # CPU streaming (fits in one window automatically for small V)
        n_valid_total = int(np.sum(tgt_streams > 0))
        if n_valid_total == 0:
            return self
        rng = np.random.default_rng(self.seed)
        bs = min(self.batch_size, n_valid_total)
        steps_per_ep = max(n_valid_total // bs, 1)
        total_steps = max(int(epochs) * steps_per_ep, 1)
        step_idx = 0

        # If entire rollout fits comfortably in memory (<= 64 MB), compute once across epochs
        cache_all = (B * L * F * 4) <= (64 * 1024 * 1024)
        X_cached: Optional[np.ndarray] = None
        if cache_all:
            X_cached = self._rollout_circuit_batch(inp_streams).reshape(B * L, F)

        for ep in range(int(epochs)):
            ep_losses = []
            if X_cached is not None:
                y_all = tgt_streams.reshape(B * L)
                valid_idx = np.flatnonzero(y_all > 0)
                perm = rng.permutation(valid_idx)
                for s in range(0, len(perm) - bs + 1, bs):
                    idx = perm[s : s + bs]
                    xb = X_cached[idx]
                    yb = y_all[idx]
                    loss = self._cpu_train_step(xb, yb, step_idx, total_steps)
                    ep_losses.append(loss)
                    step_idx += 1
                    if log_every > 0 and step_idx % log_every == 0:
                        print(
                            f"  [SymbolWorldModel/NodeCircuit] ep={ep+1}/{epochs} "
                            f"step={step_idx}/{total_steps} loss={float(np.mean(ep_losses[-log_every:])):.4f}",
                            flush=True,
                        )
            else:
                state = None
                for w0 in range(0, L, W):
                    w1 = min(w0 + W, L)
                    X_win, state = self._rollout_circuit_window_cpu(inp_streams[:, w0:w1], state)
                    X_flat = X_win.reshape(B * (w1 - w0), F)
                    y_flat = tgt_streams[:, w0:w1].reshape(B * (w1 - w0))
                    valid_idx = np.flatnonzero(y_flat > 0)
                    if len(valid_idx) < bs:
                        continue
                    perm = rng.permutation(valid_idx)
                    for s in range(0, len(perm) - bs + 1, bs):
                        idx = perm[s : s + bs]
                        loss = self._cpu_train_step(X_flat[idx], y_flat[idx], step_idx, total_steps)
                        ep_losses.append(loss)
                        step_idx += 1
                        if log_every > 0 and step_idx % log_every == 0:
                            print(
                                f"  [SymbolWorldModel/NodeCircuit] ep={ep+1}/{epochs} "
                                f"step={step_idx}/{total_steps} loss={float(np.mean(ep_losses[-log_every:])):.4f}",
                                flush=True,
                            )
        return self

    def _cpu_train_step(
        self, xb: np.ndarray, yb: np.ndarray, step_idx: int, total_steps: int,
    ) -> float:
        bs = len(yb)
        h = np.tanh(xb @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        probs = _softmax(logits)
        p_true = np.maximum(probs[np.arange(bs), yb], 1e-12)
        loss = float(-np.mean(np.log(p_true)))

        dlogits = probs
        dlogits[np.arange(bs), yb] -= 1.0
        dlogits *= np.float32(1.0 / float(bs))
        gW2 = h.T @ dlogits
        gb2 = dlogits.sum(axis=0)
        dh = (dlogits @ self.W2.T) * (1.0 - h * h)
        gW1 = xb.T @ dh
        gb1 = dh.sum(axis=0)

        frac = min(float(step_idx) / float(total_steps), 1.0)
        lr_cur = self.lr * (
            self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + np.cos(np.pi * frac))
        )
        self._adam_update({"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}, float(lr_cur))
        self.total_tokens_trained += bs
        self.last_loss = loss
        return loss

    def _batch_logits(self, X: np.ndarray) -> np.ndarray:
        """Compute next-symbol logits for a batch ``(N, 5*V)`` using GPU when available."""
        N = len(X)
        if self.gpu is None or N < 32:
            return (np.tanh(X @ self.W1 + self.b1) @ self.W2 + self.b2).astype(np.float32)
        gpu = self.gpu
        F = 5 * self.vocab_size
        H = self.hidden_dim
        V = self.vocab_size
        chunk = min(N, 512)
        out = np.empty((N, V), dtype=np.float32)
        bufs: List[object] = []
        try:
            b_W1 = gpu.create_buffer_from_array(np.ascontiguousarray(self.W1, dtype=np.float32), read_only=True)
            b_W2 = gpu.create_buffer_from_array(np.ascontiguousarray(self.W2, dtype=np.float32), read_only=True)
            b_X = gpu.create_empty_buffer(chunk * F * 4)
            b_h = gpu.create_empty_buffer(chunk * H * 4)
            b_L = gpu.create_empty_buffer(chunk * V * 4)
            bufs.extend([b_W1, b_W2, b_X, b_h, b_L])
            for s in range(0, N, chunk):
                e = min(s + chunk, N)
                m = e - s
                xb = np.ascontiguousarray(X[s:e], dtype=np.float32)
                gpu.write_buffer(b_X, xb)
                gpu.launch_sgemm(m, H, F, b_X, b_W1, b_h)
                h_buf = np.empty((m, H), dtype=np.float32)
                gpu.read_buffer(b_h, h_buf)
                h = np.tanh(h_buf + self.b1).astype(np.float32, copy=False)
                gpu.write_buffer(b_h, h)
                gpu.launch_sgemm(m, V, H, b_h, b_W2, b_L)
                l_buf = np.empty((m, V), dtype=np.float32)
                gpu.read_buffer(b_L, l_buf)
                out[s:e] = l_buf + self.b2
            return out
        finally:
            for b in bufs:
                try:
                    gpu.release_buffer(b)
                except Exception:
                    pass

    def evaluate_stream(
        self,
        tokens: Sequence[int],
        *,
        warmup: int = 16,
    ) -> Dict[str, float]:
        """Teacher-forced read-only evaluation using chunked detached ``NodeCircuitField`` rollouts."""
        arr = np.clip(np.asarray(tokens, dtype=np.int32).reshape(-1), 0, self.vocab_size - 1)
        if len(arr) <= warmup + 1:
            return {"tokens": 0.0, "nll": float("nan"), "ppl": float("nan"), "top1": 0.0, "top5": 0.0}
        inp = arr[:-1]
        tgts = arr[1:]
        N = len(inp)
        F = 5 * self.vocab_size
        chunk_len = max(64, int((128 * 1024 * 1024) // max(F * 4, 1)))

        nll_sum = 0.0
        total_tok = 0
        top1 = 0
        top5 = 0
        k5 = min(5, self.vocab_size)
        state = None
        for s in range(0, N, chunk_len):
            e = min(s + chunk_len, N)
            X_win, state = self._rollout_circuit_window_cpu(inp[s:e].reshape(1, -1), state)
            X_chunk = X_win[0]
            Y_chunk = tgts[s:e]
            # Drop warmup prefix in the chunk(s) covering [0, warmup)
            if e <= warmup:
                continue
            if s < warmup:
                drop = warmup - s
                X_chunk = X_chunk[drop:]
                Y_chunk = Y_chunk[drop:]
            mask = Y_chunk > 0
            if not np.any(mask):
                continue
            X_val = X_chunk[mask]
            Y_val = Y_chunk[mask]
            logits = self._batch_logits(X_val)
            probs = _softmax(logits)
            p_true = np.maximum(probs[np.arange(len(Y_val)), Y_val], 1e-12)
            nll_sum += float(np.sum(-np.log(p_true)))
            top5_idx = np.argpartition(-probs, k5 - 1, axis=1)[:, :k5]
            top1_idx = np.argmax(probs, axis=1)
            top1 += int(np.sum(top1_idx == Y_val))
            top5 += int(np.sum(np.any(top5_idx == Y_val[:, None], axis=1)))
            total_tok += len(Y_val)

        if total_tok == 0:
            return {"tokens": 0.0, "nll": float("nan"), "ppl": float("nan"), "top1": 0.0, "top5": 0.0}
        mean_nll = nll_sum / float(total_tok)
        return {
            "tokens": float(total_tok),
            "nll": mean_nll,
            "ppl": float(np.exp(mean_nll)),
            "top1": float(top1) / float(total_tok),
            "top5": float(top5) / float(total_tok),
        }

    def generate(
        self,
        prompt_tokens: Sequence[int],
        *,
        length: int = 80,
        temperature: float = 0.7,
        top_k: int = 16,
        rep_penalty: float = 1.25,
        seed: int = 0,
    ) -> List[int]:
        """Open-loop continuation using detached ``NodeCircuitField`` snapshots."""
        rng = np.random.default_rng(seed)
        seq = [self.encoder.symbol_id(t) for t in prompt_tokens]
        snap = None
        for tok in seq:
            snap = self._step_snapshot(tok, snap)
        out: List[int] = []
        for _ in range(int(length)):
            cands = self.propose_top_k(k=top_k, snapshot=snap, exclude_unk=True)
            if not cands:
                break
            recent12 = set(seq[-12:])
            recent_bg = {(seq[i], seq[i + 1]) for i in range(max(0, len(seq) - 36), len(seq) - 1)}
            last = seq[-1] if seq else 0
            toks, probs = [], []
            for t, p in cands:
                adj = float(p)
                if (last, t) in recent_bg:
                    adj /= (rep_penalty ** 2)
                elif t in recent12:
                    adj /= rep_penalty
                toks.append(t)
                probs.append(adj)
            vp = np.power(np.clip(probs, 1e-12, 1.0), 1.0 / max(float(temperature), 1e-3))
            vp /= max(float(vp.sum()), 1e-12)
            nxt = int(rng.choice(toks, p=vp))
            out.append(nxt)
            seq.append(nxt)
            snap = self._step_snapshot(nxt, snap)
        return out


def build_symbol_world(
    charset: Sequence[str],
    *,
    hidden_dim: int = 128,
    batch_size: int = 64,
    lr: float = 0.008,
    weight_decay: float = 1e-5,
    grad_clip: float = 2.0,
    max_edges_per_node: int = 12,
    use_gpu: bool = False,
    circuit_gpu: bool = False,
    experience_tree: bool = False,
    seed: int = 0,
) -> SymbolWorldModel:
    """Build a ``SymbolWorldModel`` wired onto ``SymbolEncoder``, ``NodeBank``, ``NodeCircuitField``, and ``EdgeBank``."""
    encoder = SymbolEncoder(charset)
    node_bank = encoder.build_node_bank(circuit_gpu=circuit_gpu)
    edge_bank = EdgeBank()
    tree = ExperienceTree() if experience_tree else None
    return SymbolWorldModel(
        encoder,
        node_bank,
        edge_bank,
        hidden_dim=hidden_dim,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        max_edges_per_node=max_edges_per_node,
        experience_tree=tree,
        use_gpu=use_gpu,
        seed=seed,
    )
