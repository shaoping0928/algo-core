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
from .edge_readout import EdgeReadout
from .experience_tree import ExperienceTree
from .node_circuit import ParallelRC, _load_opencl_accelerator
from .nodes import Node, NodeBank
from .transition_memory import RecallConfig, TransitionMemory
from .types import Signal, State, Transition


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(np.clip(shifted, -30.0, 0.0))
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


class _WindowBatches:
    """Shuffle inside each window and carry at most one partial batch per epoch."""

    def __init__(self, size, width, rng, *, pool_size: int = 0):
        self.size = size
        self.pool_size = max(int(pool_size), int(size))
        self.rng = rng
        self.x = np.empty((self.pool_size, width), dtype=np.float32)
        self.y = np.empty(self.pool_size, dtype=np.int32)
        self.used = 0

    def _flush_pool(self, *, final: bool):
        if self.used == 0:
            return
        if self.pool_size > self.size:
            perm = self.rng.permutation(self.used)
            n_full = (self.used // self.size) * self.size
            for start in range(0, n_full, self.size):
                idx = perm[start : start + self.size]
                yield self.x[idx], self.y[idx]
            rem = self.used - n_full
            if rem > 0:
                if final:
                    idx = perm[n_full:]
                    self.used = 0
                    yield self.x[idx], self.y[idx]
                else:
                    idx = perm[n_full:]
                    self.x[:rem] = self.x[idx]
                    self.y[:rem] = self.y[idx]
                    self.used = rem
            else:
                self.used = 0
        elif final:
            n = self.used
            self.used = 0
            yield self.x[:n], self.y[:n]

    def add(self, features, targets, *, final):
        x = features.reshape(-1, features.shape[-1])
        y = targets.reshape(-1)
        order = self.rng.permutation(np.flatnonzero(y > 0))
        pos = 0
        while pos < len(order):
            cap = self.pool_size if self.pool_size > self.size else self.size
            count = min(cap - self.used, len(order) - pos)
            idx = order[pos:pos + count]
            pos += count
            if self.pool_size <= self.size and count == self.size and self.used == 0:
                yield x[idx], y[idx]
                continue
            end = self.used + count
            self.x[self.used:end] = x[idx]
            self.y[self.used:end] = y[idx]
            self.used = end
            if self.used == cap:
                if self.pool_size <= self.size:
                    self.used = 0
                    yield self.x, self.y
                else:
                    yield from self._flush_pool(final=False)
        if final and self.used:
            yield from self._flush_pool(final=True)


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

    def normalize_ids(self, tokens, *, out=None):
        """Map out-of-vocabulary IDs to unknown, just as symbol_id does."""
        raw = np.asarray(tokens).reshape(-1)
        if out is None:
            out = np.empty(len(raw), dtype=np.int32)
        np.clip(raw, 0, self.dim, out=out, casting="unsafe")
        out[out == self.dim] = 0
        return out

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

    Snapshots contain V node activations and the 4V interleaved potentials
    of the primary circuit. An optional parallel RC adds V potentials at the
    end. Its readout is gated by the primary preactivation at the current step.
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
        propagation: str = "circuit",
        edge_lr: float = 0.5,
        rc_mode: str = "legacy",
        trace_scale: Optional[float] = None,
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
        if propagation not in ("circuit", "off", "edge", "conditional"):
            raise ValueError("unknown propagation mode")
        if not np.isfinite(edge_lr) or edge_lr < 0:
            raise ValueError("edge_lr must be finite and nonnegative")
        self.propagation = propagation
        if rc_mode not in ("legacy", "relative", "uniform", "entropy"):
            raise ValueError("rc_mode must be 'legacy', 'relative', 'uniform' or 'entropy'")
        self.rc_mode = rc_mode
        self.trace = None if trace_scale is None else ParallelRC(self.vocab_size, trace_scale)
        self._rc_counts = np.zeros(self.vocab_size, dtype=np.int64) if rc_mode != "legacy" else None
        self.edge_readout = None
        if propagation in ("edge", "conditional"):
            self.edge_readout = EdgeReadout(self.vocab_size, self.max_edges_per_node,
                                            self.hidden_dim if propagation == "conditional" else 0,
                                            float(edge_lr))
            self.edge_readout.bind(edge_bank)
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
        self.propagation = "circuit"
        self.rc_mode = "legacy"
        self.trace = None
        self._rc_counts = None
        self.edge_readout = None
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
        if self.trace is not None:
            # Zero residual preserves the initial prediction and RNG sequence.
            self.W_trace = np.zeros((V, H), dtype=np.float32)
            self.W_gate = np.zeros((H, H), dtype=np.float32)
            self.b_gate = np.zeros(H, dtype=np.float32)

    @property
    def snapshot_dim(self):
        return (5 if self.trace is None else 6) * self.vocab_size

    def _hidden(self, x, fast=None):
        """Use the same gated residual in training, live and detached reads."""
        if fast is None:
            fast = x[:, :len(self.W1)] @ self.W1 + self.b1
        if self.trace is None:
            return np.tanh(fast), None
        trace = x[:, len(self.W1):]
        projected = trace @ self.W_trace
        gate = .5 + .5 * np.tanh(.5 * (fast @ self.W_gate + self.b_gate))
        return np.tanh(fast + gate * projected), (fast, trace, projected, gate)

    def _hidden_backward(self, tape, h, dh):
        d = dh * (1. - h * h)
        if tape is None:
            return d, {}
        fast, trace, projected, gate = tape
        dg = d * projected * gate * (1. - gate)
        grads = dict(W_trace=trace.T @ (d * gate), W_gate=fast.T @ dg, b_gate=dg.sum(axis=0))
        return d + dg @ self.W_gate.T, grads

    @property
    def circuit(self):
        return self.node_bank.circuit_field

    def reset_state(self) -> np.ndarray:
        """Reset live ``NodeCircuitField`` potentials and return initial snapshot."""
        if self.experience_tree is not None and self._last_sym is not None:
            self.experience_tree.truncate()
        self.circuit.reset()
        if self.trace is not None:
            self.trace.value.fill(0.)
        self._last_sym = None
        return self._live_feature()

    def _get_coupling(self) -> Optional[np.ndarray]:
        if self.propagation != "circuit":
            return None
        if self._coupling_cache is None:
            self._coupling_cache = self.circuit.coupling_matrix(
                self.node_bank.nodes, self.edge_bank,
            )
        return self._coupling_cache

    def _get_coupling_csr(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sparse CSR of the same conductances as coupling_matrix, by destination."""
        if self._coupling_csr_cache is not None:
            return self._coupling_csr_cache
        V = self.vocab_size
        gain = float(self.circuit.coupling_gain) if self.propagation == "circuit" else 0.
        row_ptr = np.zeros(V + 1, dtype=np.int32)
        cols: List[int] = []
        dsts: List[int] = []
        vals: List[float] = []
        if gain != 0.0:
            rows = self.circuit.coupling_rows(self.node_bank.nodes, self.edge_bank)
            for dst, row in enumerate(rows):
                row_ptr[dst] = len(cols)
                for src, w in row.items():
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
        if self.edge_readout is not None:
            self.edge_readout.bind(self.edge_bank)

    def _adapt_node_time_constants(self, arr: np.ndarray) -> None:
        """Set node R/C from observed input frequencies, once per fit call.

        Non-legacy modes accumulate inputs across calls, independent of
        optimizer epochs. Relative mode maps probability 1/V to the midpoint,
        entropy mode maps the mean self-information to the midpoint. Uniform
        uses the input-weighted mean of the relative mode for every node.
        """
        counts = np.bincount(arr, minlength=self.vocab_size)
        if self._rc_counts is not None:
            self._rc_counts += counts
            counts = self._rc_counts
        seen = counts > 0
        total = max(float(counts.sum()), 1.)
        info = np.log(total / counts[seen])
        if self.rc_mode == "entropy" and info.size:
            entropy = np.average(info, weights=counts[seen])
            rarity = np.minimum(info / (2. * entropy), 1.) if entropy > 0 else np.zeros_like(info)
        elif self.rc_mode != "legacy":
            rarity = info / (info + np.log(self.vocab_size))
            if self.rc_mode == "uniform" and info.size:
                # Control with the same input-weighted mean R and C.
                rarity = np.average(rarity, weights=counts[seen])
                seen = slice(None)
        else:
            rarity = np.clip(info / max(np.log(total), 1.), 0., 1.)
        cf = self.circuit
        cf.C[seen] = cf.c_min + (cf.c_max - cf.c_min) * rarity
        cf.R[seen] = cf.r_min + (cf.r_max - cf.r_min) * rarity
        self._coupling_cache = self._coupling_csr_cache = None

    def _rollout_circuit_window_cpu(
        self,
        sym_window: np.ndarray,
        state: Optional[Tuple[np.ndarray, ...]] = None,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """Carry capacitor, integrator and optional parallel trace across windows."""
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

        out = np.empty((B, W, self.snapshot_dim), dtype=np.float32)
        if self.trace is not None:
            coeff = self.trace.coefficients(cf)
            extra = None if state is None else state[2]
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
            out[:, t, V : 5*V : 4] = vc
            out[:, t, V + 1 : 5*V : 4] = vi
            out[:, t, V + 2 : 5*V : 4] = vd
            out[:, t, V + 3 : 5*V : 4] = vo
            if self.trace is not None:
                extra = self.trace.advance(one_hot, extra, coeff)
                out[:, t, 5*V:] = extra
        assert vc is not None and vi is not None
        if self.trace is not None:
            return out, (vc, vi, extra)
        return out, (vc, vi)

    def _rollout_circuit_batch(self, sym_streams: np.ndarray) -> np.ndarray:
        """Run ``NodeCircuitField`` across ``(B, L)`` symbol streams."""
        out, _ = self._rollout_circuit_window_cpu(sym_streams, state=None)
        return out

    def _model_snapshot(self, snapshot: np.ndarray) -> np.ndarray:
        x = np.asarray(snapshot, dtype=np.float32)
        if x.shape != (self.snapshot_dim,):
            raise ValueError("expected a model snapshot from observe() or reset_state() "
                             f"with {self.snapshot_dim} values")
        return x

    def _step_snapshot(self, symbol: int, prev_snapshot: Optional[np.ndarray]) -> np.ndarray:
        """Advance a detached ``[node_value, circuit]`` snapshot by one symbol (read-only)."""
        sym = self.encoder.symbol_id(symbol)
        V = self.vocab_size
        prev = None if prev_snapshot is None else self._model_snapshot(prev_snapshot)
        # Only a reset snapshot has no active node. Even UNK activates node 0.
        if prev is None or not np.any(prev[:V]):
            state = None
        else:
            circ_prev = prev[V:5*V]
            vc_prev = np.ascontiguousarray(circ_prev[0::4], dtype=np.float32)[None, :]
            vi_prev = np.ascontiguousarray(circ_prev[1::4], dtype=np.float32)[None, :]
            state = (vc_prev, vi_prev)
            if self.trace is not None:
                state += (prev[None, 5*V:],)
        out, _ = self._rollout_circuit_window_cpu(np.array([[sym]], dtype=np.int32), state=state)
        return out[0, 0]

    def _live_feature(self) -> np.ndarray:
        one_hot = (
            self.encoder.one_hot(self._last_sym)
            if self._last_sym is not None
            else np.zeros(self.vocab_size, dtype=float)
        )
        parts = [one_hot, self.circuit.snapshot()]
        if self.trace is not None:
            parts.append(self.trace.value)
        return np.concatenate(parts).astype(np.float32)

    def observe(self, symbol: str | int, *, record_experience: bool = False) -> np.ndarray:
        """Commit a real symbol and return its detached model snapshot."""
        sym = self.encoder.symbol_id(symbol)
        prev_sym = self._last_sym
        tree = self.experience_tree
        recording = record_experience and prev_sym is not None and tree is not None
        if tree is not None and not record_experience and tree.episodes:
            # A gap must not appear as a contiguous recorded trajectory.
            tree.truncate()
        if recording:
            # Persist the pre-transition state, not a scalar categorical id.
            # Retain the old layout when appending to a legacy checkpoint.
            legacy = bool(tree.frames and len(tree.frames[0].before) == 1)
            before = (np.array([float(prev_sym)]) if legacy else
                      self._hidden(self._live_feature()[None])[0][0])
        one_hot = self.encoder.one_hot(sym)
        self.circuit.step(one_hot, self.node_bank.nodes,
                          self.edge_bank if self.propagation == "circuit" else None)
        if self.trace is not None:
            previous = None if prev_sym is None else self.trace.value
            self.trace.value[:] = self.trace.advance(
                one_hot.astype(np.float32), previous, self.trace.coefficients(self.circuit))
        self._last_sym = sym
        snapshot = self._live_feature()
        if recording:
            last = tree.episodes[-1] if tree.episodes else None
            continuing = last is not None and last.end is None
            tr = Transition(
                obs=before,
                action=sym,
                next_obs=(np.array([float(sym)]) if legacy else
                          self._hidden(snapshot[None])[0][0]),
                signal=Signal(dopamine=0.0, pain=0.0),
                episode=last.episode if continuing else tree.next_episode,
                step=last.count if continuing else 0,
            )
            tree.append(tr)
        return snapshot

    def context_stream(self, config: RecallConfig = RecallConfig(), *, register_observer=None):
        """Start a fresh online context without mutating the trained model."""
        return SymbolContext(self, config, register_observer=register_observer)

    def predict_logits(self, snapshot: Optional[np.ndarray] = None) -> np.ndarray:
        """Read next-symbol logits directly from ``NodeBank`` + ``NodeCircuitField``."""
        x = self._live_feature() if snapshot is None else self._model_snapshot(snapshot)
        return self._batch_logits(x[None])[0]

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
        return self._top_k(probs, k, exclude_unk)

    @staticmethod
    def _top_k(probs, k, exclude_unk):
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
        n_valid_total: int,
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
        bs = min(self.batch_size, n_valid_total)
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
            edge_buffer = np.empty((bs, V), dtype=np.float32) if self.edge_readout is not None else None
            b1_host = self.b1.astype(np.float32).copy()

            iin_host = np.empty((B, V), dtype=np.float32)
            vc_host = np.empty((B, V), dtype=np.float32)
            vi_host = np.empty((B, V), dtype=np.float32)
            vd_host = np.empty((B, V), dtype=np.float32)
            vo_host = np.empty((B, V), dtype=np.float32)
            rows_b = np.arange(B)

            # The final partial batch also performs one optimizer update.
            steps_per_ep = (n_valid_total + bs - 1) // bs
            total_steps = max(int(epochs) * steps_per_ep, 1)
            step_idx = 0
            rng = np.random.default_rng(self.seed)

            for ep in range(int(epochs)):
                ep_losses: List[float] = []
                batches = _WindowBatches(bs, self.snapshot_dim, rng)
                initialized = False
                extra = None
                if self.trace is not None:
                    coeff = self.trace.coefficients(cf)
                for w0 in range(0, L, window_steps):
                    w1 = min(w0 + window_steps, L)
                    W = w1 - w0
                    sym_win = inp_streams[:, w0:w1]
                    tgt_win = tgt_streams[:, w0:w1]

                    # 1. Roll out NodeCircuitField across (B, W) on GPU (continuous across windows!)
                    X_win = np.empty((B, W, self.snapshot_dim), dtype=np.float32)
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
                        X_win[:, t, V : F : 4] = vc_host
                        X_win[:, t, V + 1 : F : 4] = vi_host
                        X_win[:, t, V + 2 : F : 4] = vd_host
                        X_win[:, t, V + 3 : F : 4] = vo_host
                        if self.trace is not None:
                            extra = self.trace.advance(one_hot, extra, coeff)
                            X_win[:, t, F:] = extra

                    # 2. Shuffle valid samples inside this window and train mini-batches on GPU
                    for xb, yb in batches.add(X_win, tgt_win, final=w1 == L):
                        m = len(yb)
                        gpu.write_buffer(b_xb, np.ascontiguousarray(xb[:, :F]))
                        gpu.write_buffer(b_yb, yb)

                        # The optional trace and gate share the CPU host path.
                        gpu.launch_sgemm(m, H, F, b_xb, b_W1, b_hpre)
                        gpu.read_buffer(b_hpre, h_pre[:m])
                        h, hidden_tape = self._hidden(xb, h_pre[:m] + b1_host)
                        gpu.write_buffer(b_h, h)

                        gpu.launch_sgemm(m, V, H, b_h, b_W2, b_logits)
                        if self.edge_readout is not None:
                            gpu.read_buffer(b_logits, edge_buffer[:m])
                            tape = self.edge_readout.forward(xb, h, edge_buffer[:m])
                            gpu.write_buffer(b_logits, edge_buffer[:m])
                        # Match CPU and evaluation: skip unknown targets but
                        # retain the unknown class in the softmax denominator.
                        gpu.launch_softmax_ce_grad(m, V, b_b2, b_yb, b_logits, b_losses,
                                                   mask_zero=False)

                        # Backward on GPU
                        gpu.launch_sgemm(H, V, m, b_h, b_logits, b_gW2, transA=True)
                        gpu.launch_col_sum(m, V, b_logits, b_gb2)
                        gpu.launch_sgemm(m, H, V, b_logits, b_W2, b_dh, transB=True)
                        gpu.read_buffer(b_dh, dh_raw[:m])
                        if self.edge_readout is not None:
                            gpu.read_buffer(b_logits, edge_buffer[:m])
                            self.edge_readout.update(tape, h, edge_buffer[:m], dh_raw[:m])
                        dh, trace_grads = self._hidden_backward(hidden_tape, h, dh_raw[:m])
                        gpu.write_buffer(b_dh, dh)
                        gpu.launch_sgemm(F, H, m, b_xb, b_dh, b_gW1, transA=True)
                        gpu.launch_col_sum(m, H, b_dh, b_gb1)

                        # Clip gradients & AdamW update on GPU
                        gpu.launch_clip_grad(F * H, self.grad_clip, b_gW1)
                        gpu.launch_clip_grad(H, self.grad_clip, b_gb1)
                        gpu.launch_clip_grad(H * V, self.grad_clip, b_gW2)
                        gpu.launch_clip_grad(V, self.grad_clip, b_gb2)

                        frac = min(float(step_idx) / float(total_steps), 1.0)
                        lr_cur = self.lr * (
                            self.min_lr_ratio
                            + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + np.cos(np.pi * frac))
                        )
                        # Advance the shared optimizer clock exactly once per batch.
                        if trace_grads:
                            self._adam_update(trace_grads, float(lr_cur))
                        else:
                            self._opt_step += 1
                        bc1 = 1.0 - 0.9 ** self._opt_step
                        bc2 = 1.0 - 0.999 ** self._opt_step
                        lr_step = float(lr_cur * np.sqrt(bc2) / bc1)
                        wd_scale = float(max(0.0, 1.0 - lr_cur * self.weight_decay))

                        gpu.launch_adamw_update(F * H, lr_step, wd_scale, b_W1, b_gW1, b_mW1, b_vW1)
                        gpu.launch_adamw_update(H, lr_step, 1.0, b_b1, b_gb1, b_mb1, b_vb1)
                        gpu.launch_adamw_update(H * V, lr_step, wd_scale, b_W2, b_gW2, b_mW2, b_vW2)
                        gpu.launch_adamw_update(V, lr_step, 1.0, b_b2, b_gb2, b_mb2, b_vb2)

                        gpu.read_buffer(b_losses, row_losses[:m])
                        gpu.read_buffer(b_b1, b1_host)
                        loss = float(np.mean(row_losses[:m]))
                        ep_losses.append(loss)
                        self.total_tokens_trained += m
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
        raw = np.asarray(tokens).reshape(-1)
        n = len(raw)
        if n < 2:
            return self

        # Pad only the final tail with masked targets. Neither the edge counts
        # nor the time constants may see padding as a real observation.
        B = min(max(int(stream_chunks), 1), max((n - 1) // 8, 1))
        L = (n - 1 + B - 1) // B
        arr = np.empty(B * L + 1, dtype=np.int32)
        self.encoder.normalize_ids(raw, out=arr[:n])
        del raw
        arr[n:] = 0
        self._refresh_edges_from_stream(arr[:n])
        self._adapt_node_time_constants(arr[:n])
        inp_streams = arr[:-1].reshape(B, L)
        tgt_streams = arr[1:].reshape(B, L)
        n_valid_total = int(np.count_nonzero(tgt_streams))
        if n_valid_total == 0:
            return self

        F = self.snapshot_dim
        # Bound per-window feature buffer to ~192 MB so V=4096 never OOMs
        max_rows = max(self.batch_size * 4, int((192 * 1024 * 1024) // max(F * 4, 1)))
        auto_w = max(1, min(L, max_rows // B))
        W = min(L, int(window_steps)) if int(window_steps) > 0 else auto_w

        if self.gpu is not None:
            self._fit_stream_gpu(
                inp_streams, tgt_streams, n_valid_total=n_valid_total,
                epochs=int(epochs), window_steps=W, log_every=int(log_every),
            )
            return self

        # CPU streaming (fits in one window automatically for small V)
        rng = np.random.default_rng(self.seed)
        bs = min(self.batch_size, n_valid_total)
        steps_per_ep = (n_valid_total + bs - 1) // bs
        total_steps = max(int(epochs) * steps_per_ep, 1)
        step_idx = 0

        # If entire rollout fits comfortably in memory (<= 64 MB), compute once across epochs
        cache_all = W == L and (B * L * F * 4) <= (64 * 1024 * 1024)
        X_cached: Optional[np.ndarray] = None
        if cache_all:
            X_cached = self._rollout_circuit_batch(inp_streams)

        for ep in range(int(epochs)):
            ep_losses = []
            batches = _WindowBatches(bs, F, rng)
            state = None
            for w0 in range(0, L, W):
                w1 = min(w0 + W, L)
                if X_cached is None:
                    X_win, state = self._rollout_circuit_window_cpu(inp_streams[:, w0:w1], state)
                else:
                    X_win = X_cached
                for xb, yb in batches.add(X_win, tgt_streams[:, w0:w1], final=w1 == L):
                    loss = self._cpu_train_step(xb, yb, step_idx, total_steps)
                    ep_losses.append(loss)
                    step_idx += 1
                    if log_every > 0 and step_idx % log_every == 0:
                        print(
                            f"  [SymbolWorldModel/NodeCircuit] ep={ep+1}/{epochs} "
                            f"step={step_idx}/{total_steps} loss={float(np.mean(ep_losses[-log_every:])):.4f}",
                            flush=True,
                        )
        return self

    def fit_documents(
        self,
        documents: Sequence[Sequence[int]],
        *,
        epochs: int = 3,
        group_size: int = 48,
        window_steps: int = 64,
        shuffle_pool: int = 0,
        interleave_groups: int = 8,
        log_every: int = 0,
    ) -> "SymbolWorldModel":
        """Fit ``EdgeBank``, ``NodeCircuitField`` R/C, and readout with exact per-document zero reset.

        Unlike ``fit_stream`` (which concatenates streams continuously), each
        document starts from a fresh zero circuit state (matching ``train_docs``
        and single-document evaluation). When ``shuffle_pool > batch_size``,
        multiple randomly ordered length groups are rolled out round-robin into
        a reservoir buffer so every mini-batch mixes short and long documents
        (eliminating length/topic-homogeneous gradient oscillation). When
        OpenCL GPU is enabled, circuit rollout runs vectorized on CPU while all
        heavy SGEMM / Softmax / AdamW steps execute resident on GPU.
        """
        norm_docs: List[np.ndarray] = []
        for doc in documents:
            arr = self.encoder.normalize_ids(doc)
            if len(arr) >= 2:
                norm_docs.append(arr)
        if not norm_docs:
            return self

        n_valid_total = int(sum(int(np.count_nonzero(a[1:])) for a in norm_docs))
        if n_valid_total == 0:
            return self

        # 0-separated stream so EdgeBank never creates artificial cross-doc edges
        raw_concat = np.concatenate(norm_docs)
        sep_stream = np.zeros(len(raw_concat) + len(norm_docs), dtype=np.int32)
        off = 0
        for a in norm_docs:
            sep_stream[off : off + len(a)] = a
            off += len(a) + 1
        self._refresh_edges_from_stream(sep_stream)
        self._adapt_node_time_constants(raw_concat)
        del raw_concat, sep_stream

        bs = min(self.batch_size, n_valid_total)
        steps_per_ep = (n_valid_total + bs - 1) // bs
        total_steps = max(int(epochs) * steps_per_ep, 1)
        rng = np.random.default_rng(self.seed)

        order = np.argsort([len(a) for a in norm_docs], kind="stable")
        gsize = max(int(group_size), 1)
        groups = [order[i : i + gsize] for i in range(0, len(norm_docs), gsize)]
        wstep = max(int(window_steps), 1)
        pool_sz = int(shuffle_pool)
        interleave_k = max(int(interleave_groups), 1) if pool_sz > bs else 1
        step_idx = 0

        def _iter_epoch_windows():
            rng.shuffle(groups)
            if interleave_k <= 1:
                for j, g in enumerate(groups):
                    width = max(len(norm_docs[i]) for i in g)
                    matrix = np.zeros((len(g), width), dtype=np.int32)
                    for r, i in enumerate(g):
                        matrix[r, : len(norm_docs[i])] = norm_docs[i]
                    state = None
                    for start in range(0, width - 1, wstep):
                        end = min(width - 1, start + wstep)
                        x_win, state = self._rollout_circuit_window_cpu(
                            matrix[:, start:end], state,
                        )
                        is_final = (j == len(groups) - 1) and (end == width - 1)
                        yield x_win, matrix[:, start + 1 : end + 1], is_final
                return

            # Round-robin across K active shuffled length-groups so short and long
            # documents interleave into the reservoir pool on every single step.
            next_g = 0
            active: List[Dict[str, object]] = []

            def _refill() -> None:
                nonlocal next_g
                while len(active) < interleave_k and next_g < len(groups):
                    g = groups[next_g]
                    next_g += 1
                    width = max(len(norm_docs[i]) for i in g)
                    matrix = np.zeros((len(g), width), dtype=np.int32)
                    for r, i in enumerate(g):
                        matrix[r, : len(norm_docs[i])] = norm_docs[i]
                    active.append({
                        "matrix": matrix,
                        "width": width,
                        "start": 0,
                        "state": None,
                    })

            _refill()
            while active:
                still_active: List[Dict[str, object]] = []
                for idx_a, slot in enumerate(active):
                    mat = slot["matrix"]
                    width = int(slot["width"])
                    start = int(slot["start"])
                    end = min(width - 1, start + wstep)
                    x_win, new_state = self._rollout_circuit_window_cpu(
                        mat[:, start:end], slot["state"],
                    )
                    slot["state"] = new_state
                    slot["start"] = end
                    done_slot = end >= width - 1
                    if not done_slot:
                        still_active.append(slot)
                    is_last = (
                        done_slot
                        and next_g >= len(groups)
                        and len(still_active) == 0
                        and idx_a == len(active) - 1
                    )
                    yield x_win, mat[:, start + 1 : end + 1], is_last
                active = still_active
                _refill()

        if self.gpu is None:
            for ep in range(int(epochs)):
                ep_losses: List[float] = []
                batches = _WindowBatches(bs, self.snapshot_dim, rng, pool_size=pool_sz)
                for x_win, tgt_win, is_final in _iter_epoch_windows():
                    for xb, yb in batches.add(x_win, tgt_win, final=is_final):
                        loss = self._cpu_train_step(xb, yb, step_idx, total_steps)
                        ep_losses.append(loss)
                        step_idx += 1
                        if log_every > 0 and step_idx % log_every == 0:
                            print(
                                f"  [SymbolWorldModel/Docs-CPU] ep={ep+1}/{epochs} "
                                f"step={step_idx}/{total_steps} loss={float(np.mean(ep_losses[-log_every:])):.4f}",
                                flush=True,
                            )
            return self

        # GPU-resident readout training with exact per-document zero-reset CPU circuit rollout
        gpu = self.gpu
        V = self.vocab_size
        F = 5 * V
        H = self.hidden_dim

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
            b_W1 = _buf_from(self.W1.astype(np.float32))
            b_b1 = _buf_from(self.b1.astype(np.float32))
            b_W2 = _buf_from(self.W2.astype(np.float32))
            b_b2 = _buf_from(self.b2.astype(np.float32))
            b_mW1, b_vW1 = _buf_from(mW1), _buf_from(vW1)
            b_mb1, b_vb1 = _buf_from(mb1), _buf_from(vb1)
            b_mW2, b_vW2 = _buf_from(mW2), _buf_from(vW2)
            b_mb2, b_vb2 = _buf_from(mb2), _buf_from(vb2)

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

            h_pre = np.empty((bs, H), dtype=np.float32)
            dh_raw = np.empty((bs, H), dtype=np.float32)
            row_losses = np.empty(bs, dtype=np.float32)
            edge_buffer = np.empty((bs, V), dtype=np.float32) if self.edge_readout is not None else None
            b1_host = self.b1.astype(np.float32).copy()

            for ep in range(int(epochs)):
                ep_losses = []
                batches = _WindowBatches(bs, self.snapshot_dim, rng, pool_size=pool_sz)
                for x_win, tgt_win, is_final in _iter_epoch_windows():
                    for xb, yb in batches.add(x_win, tgt_win, final=is_final):
                        m = len(yb)
                        gpu.write_buffer(b_xb, np.ascontiguousarray(xb[:, :F]))
                        gpu.write_buffer(b_yb, yb)

                        gpu.launch_sgemm(m, H, F, b_xb, b_W1, b_hpre)
                        gpu.read_buffer(b_hpre, h_pre[:m])
                        h, hidden_tape = self._hidden(xb, h_pre[:m] + b1_host)
                        gpu.write_buffer(b_h, h)

                        gpu.launch_sgemm(m, V, H, b_h, b_W2, b_logits)
                        if self.edge_readout is not None:
                            gpu.read_buffer(b_logits, edge_buffer[:m])
                            tape = self.edge_readout.forward(xb, h, edge_buffer[:m])
                            gpu.write_buffer(b_logits, edge_buffer[:m])
                        gpu.launch_softmax_ce_grad(
                            m, V, b_b2, b_yb, b_logits, b_losses, mask_zero=False,
                        )

                        gpu.launch_sgemm(H, V, m, b_h, b_logits, b_gW2, transA=True)
                        gpu.launch_col_sum(m, V, b_logits, b_gb2)
                        gpu.launch_sgemm(m, H, V, b_logits, b_W2, b_dh, transB=True)
                        gpu.read_buffer(b_dh, dh_raw[:m])
                        if self.edge_readout is not None:
                            gpu.read_buffer(b_logits, edge_buffer[:m])
                            self.edge_readout.update(tape, h, edge_buffer[:m], dh_raw[:m])
                        dh, trace_grads = self._hidden_backward(hidden_tape, h, dh_raw[:m])
                        gpu.write_buffer(b_dh, dh)
                        gpu.launch_sgemm(F, H, m, b_xb, b_dh, b_gW1, transA=True)
                        gpu.launch_col_sum(m, H, b_dh, b_gb1)

                        gpu.launch_clip_grad(F * H, self.grad_clip, b_gW1)
                        gpu.launch_clip_grad(H, self.grad_clip, b_gb1)
                        gpu.launch_clip_grad(H * V, self.grad_clip, b_gW2)
                        gpu.launch_clip_grad(V, self.grad_clip, b_gb2)

                        frac = min(float(step_idx) / float(total_steps), 1.0)
                        lr_cur = self.lr * (
                            self.min_lr_ratio
                            + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + np.cos(np.pi * frac))
                        )
                        if trace_grads:
                            self._adam_update(trace_grads, float(lr_cur))
                        else:
                            self._opt_step += 1
                        bc1 = 1.0 - 0.9 ** self._opt_step
                        bc2 = 1.0 - 0.999 ** self._opt_step
                        lr_step = float(lr_cur * np.sqrt(bc2) / bc1)
                        wd_scale = float(max(0.0, 1.0 - lr_cur * self.weight_decay))

                        gpu.launch_adamw_update(F * H, lr_step, wd_scale, b_W1, b_gW1, b_mW1, b_vW1)
                        gpu.launch_adamw_update(H, lr_step, 1.0, b_b1, b_gb1, b_mb1, b_vb1)
                        gpu.launch_adamw_update(H * V, lr_step, wd_scale, b_W2, b_gW2, b_mW2, b_vW2)
                        gpu.launch_adamw_update(V, lr_step, 1.0, b_b2, b_gb2, b_mb2, b_vb2)

                        gpu.read_buffer(b_losses, row_losses[:m])
                        gpu.read_buffer(b_b1, b1_host)
                        loss = float(np.mean(row_losses[:m]))
                        ep_losses.append(loss)
                        self.total_tokens_trained += m
                        self.last_loss = loss
                        step_idx += 1
                        if log_every > 0 and step_idx % log_every == 0:
                            print(
                                f"  [SymbolWorldModel/Docs-GPU] ep={ep+1}/{epochs} "
                                f"step={step_idx}/{total_steps} loss={float(np.mean(ep_losses[-log_every:])):.4f}",
                                flush=True,
                            )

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
        return self

    def _cpu_train_step(
        self, xb: np.ndarray, yb: np.ndarray, step_idx: int, total_steps: int,
    ) -> float:
        bs = len(yb)
        h, hidden_tape = self._hidden(xb)
        logits = h @ self.W2 + self.b2
        if self.edge_readout is not None:
            tape = self.edge_readout.forward(xb, h, logits)
        probs = _softmax(logits)
        p_true = np.maximum(probs[np.arange(bs), yb], 1e-12)
        loss = float(-np.mean(np.log(p_true)))

        dlogits = probs
        dlogits[np.arange(bs), yb] -= 1.0
        dlogits *= np.float32(1.0 / float(bs))
        gW2 = h.T @ dlogits
        gb2 = dlogits.sum(axis=0)
        dh = dlogits @ self.W2.T
        if self.edge_readout is not None:
            self.edge_readout.update(tape, h, dlogits, dh)
        dh, grads = self._hidden_backward(hidden_tape, h, dh)
        gW1 = xb[:, :len(self.W1)].T @ dh
        gb1 = dh.sum(axis=0)

        frac = min(float(step_idx) / float(total_steps), 1.0)
        lr_cur = self.lr * (
            self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + np.cos(np.pi * frac))
        )
        grads.update(W1=gW1, b1=gb1, W2=gW2, b2=gb2)
        self._adam_update(grads, float(lr_cur))
        self.total_tokens_trained += bs
        self.last_loss = loss
        return loss

    def _batch_logits(self, X: np.ndarray, *, return_hidden=False):
        """Optionally reuse the exact state that generated each row of logits."""
        if X.ndim != 2 or X.shape[1] != self.snapshot_dim:
            raise ValueError(f"expected a batch of snapshots with width {self.snapshot_dim}")
        N = len(X)
        if self.gpu is None or N < 32:
            h, _ = self._hidden(X)
            logits = (h @ self.W2 + self.b2).astype(np.float32)
            if self.edge_readout is not None:
                self.edge_readout.forward(X, h, logits)
            return (logits, h) if return_hidden else logits
        gpu = self.gpu
        F = 5 * self.vocab_size
        H = self.hidden_dim
        V = self.vocab_size
        chunk = min(N, 512)
        out = np.empty((N, V), dtype=np.float32)
        states = np.empty((N, H), dtype=np.float32) if return_hidden else None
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
                gpu.write_buffer(b_X, np.ascontiguousarray(xb[:, :F]))
                gpu.launch_sgemm(m, H, F, b_X, b_W1, b_h)
                h_buf = np.empty((m, H), dtype=np.float32)
                gpu.read_buffer(b_h, h_buf)
                h, _ = self._hidden(xb, h_buf + self.b1)
                if return_hidden:
                    states[s:e] = h
                gpu.write_buffer(b_h, h)
                gpu.launch_sgemm(m, V, H, b_h, b_W2, b_L)
                l_buf = np.empty((m, V), dtype=np.float32)
                gpu.read_buffer(b_L, l_buf)
                out[s:e] = l_buf + self.b2
                if self.edge_readout is not None:
                    self.edge_readout.forward(xb, h, out[s:e])
            return (out, states) if return_hidden else out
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
        recall: Optional[RecallConfig] = None,
        register_observer=None,
    ) -> Dict[str, float]:
        """Teacher-forced read-only evaluation using chunked detached ``NodeCircuitField`` rollouts."""
        if register_observer is not None and recall is None:
            raise ValueError("register observation requires recall")
        arr = self.encoder.normalize_ids(tokens)
        if len(arr) <= warmup + 1:
            return {"tokens": 0.0, "nll": float("nan"), "ppl": float("nan"), "top1": 0.0, "top5": 0.0}
        inp = arr[:-1]
        tgts = arr[1:]
        N = len(inp)
        F = self.snapshot_dim
        chunk_len = max(64, int((128 * 1024 * 1024) // max(F * 4, 1)))

        nll_sum = 0.0
        total_tok = 0
        top1 = 0
        top5 = 0
        k5 = min(5, self.vocab_size)
        state = None
        memory = (TransitionMemory(recall, self.hidden_dim, register_observer=register_observer)
                  if recall is not None else None)
        if memory is not None:
            chunk_len = min(chunk_len, 1024)
        for s in range(0, N, chunk_len):
            e = min(s + chunk_len, N)
            X_win, state = self._rollout_circuit_window_cpu(inp[s:e].reshape(1, -1), state)
            X_chunk = X_win[0]
            Y_chunk = tgts[s:e]
            if memory is not None:
                # Include the warmup and unknown inputs in the prefix. At
                # position i only the previous prediction can be settled.
                logits, hidden = self._batch_logits(X_chunk, return_hidden=True)
                raw = _softmax(logits)
                recalled = np.empty(raw.shape, dtype=float)
                for i, token in enumerate(inp[s:e]):
                    recalled[i] = memory.advance(int(token), hidden[i], raw[i],
                                                 valid_target=token > 0)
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
            Y_val = Y_chunk[mask]
            if memory is None:
                probs = _softmax(self._batch_logits(X_chunk[mask]))
            else:
                probs = recalled[max(0, warmup - s):][mask]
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
        recall: Optional[RecallConfig] = None,
    ) -> List[int]:
        """Open-loop continuation using detached ``NodeCircuitField`` snapshots."""
        rng = np.random.default_rng(seed)
        seq = [self.encoder.symbol_id(t) for t in prompt_tokens]
        session = self.context_stream(recall) if recall is not None else None
        snap = None
        for tok in seq:
            if session is None:
                snap = self._step_snapshot(tok, snap)
            else:
                session.observe(tok)
        out: List[int] = []
        for _ in range(int(length)):
            if session is None:
                cands = self.propose_top_k(k=top_k, snapshot=snap, exclude_unk=True)
            else:
                cands = self._top_k(session.predict_probs(), top_k, True)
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
            if session is None:
                snap = self._step_snapshot(nxt, snap)
            else:
                session.observe(nxt, observed=False)
        return out


class SymbolContext:
    """Detached circuit state and causal recall for one continuous stream."""

    def __init__(self, model: SymbolWorldModel, config: RecallConfig, *, register_observer=None):
        self.model = model
        self.memory = TransitionMemory(config, model.hidden_dim, register_observer=register_observer)
        self.snapshot = None

    def observe(self, symbol, *, observed=True):
        token = self.model.encoder.symbol_id(symbol)
        self.snapshot = self.model._step_snapshot(token, self.snapshot)
        logits, hidden = self.model._batch_logits(self.snapshot[None], return_hidden=True)
        return self.memory.advance(
            token, hidden[0], _softmax(logits[0]),
            observed=observed, valid_target=token > 0,
        )

    def predict_probs(self):
        if self.snapshot is None:
            return self.model.predict_probs(np.zeros(self.model.snapshot_dim, dtype=np.float32))
        return self.memory.prediction.copy()


def build_symbol_world(
    charset: Sequence[str],
    *,
    hidden_dim: int = 128,
    batch_size: int = 64,
    lr: float = 0.008,
    weight_decay: float = 1e-5,
    grad_clip: float = 2.0,
    max_edges_per_node: int = 12,
    propagation: str = "circuit",
    edge_lr: float = 0.5,
    rc_mode: str = "legacy",
    trace_scale: Optional[float] = None,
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
        propagation=propagation,
        edge_lr=edge_lr,
        rc_mode=rc_mode,
        trace_scale=trace_scale,
        experience_tree=tree,
        use_gpu=use_gpu,
        seed=seed,
    )
