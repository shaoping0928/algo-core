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
        self.seed = int(seed)

        self.total_tokens_trained: int = 0
        self.last_loss: float = float("nan")
        self._opt_step: int = 0
        self._adam_m: Dict[str, np.ndarray] = {}
        self._adam_v: Dict[str, np.ndarray] = {}
        self._last_sym: Optional[int] = None
        self._coupling_cache: Optional[np.ndarray] = None
        self._init_readout()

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
        # Invalidate cached coupling matrix so NodeCircuitField picks up new edges
        self._coupling_cache = None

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

    def _rollout_circuit_batch(self, sym_streams: np.ndarray) -> np.ndarray:
        """Run ``NodeCircuitField.advance_batch`` across ``(B, L)`` symbol streams.

        Returns ``[current_node_value, circuit_potentials]`` of shape ``(B, L, 5 * V)``
        matching ``NodeFeatureMap`` (raw node value + ``NodeCircuitField`` potentials).
        """
        B, L = sym_streams.shape
        V = self.vocab_size
        cf = self.circuit
        coupling = self._get_coupling()
        nodes = self.node_bank.nodes
        out = np.empty((B, L, 5 * V), dtype=np.float32)
        prev = None
        for t in range(L):
            one_hot = np.zeros((B, V), dtype=float)
            one_hot[np.arange(B), sym_streams[:, t]] = 1.0
            snap = cf.advance_batch(one_hot, nodes, prev, coupling=coupling)
            out[:, t, :V] = one_hot.astype(np.float32)
            out[:, t, V:] = snap.astype(np.float32)
            prev = snap
        return out

    def _step_snapshot(self, symbol: int, prev_snapshot: Optional[np.ndarray]) -> np.ndarray:
        """Advance a detached ``[node_value, circuit]`` snapshot by one symbol (read-only)."""
        sym = self.encoder.symbol_id(symbol)
        one_hot = self.encoder.one_hot(sym)[None, :]
        prev_circ = None if prev_snapshot is None else prev_snapshot[self.vocab_size :][None, :]
        circ = self.circuit.advance_batch(
            one_hot, self.node_bank.nodes, prev_circ, coupling=self._get_coupling(),
        )[0]
        return np.concatenate([one_hot[0], circ]).astype(np.float32)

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

    def fit_stream(
        self,
        tokens: Sequence[int],
        *,
        epochs: int = 3,
        stream_chunks: int = 32,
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

        # 2. Roll out NodeCircuitField across parallel chunks of the stream
        B = min(max(int(stream_chunks), 1), max((n - 1) // 8, 1))
        L = (n - 1) // B
        if L < 2:
            return self
        inp_streams = arr[: B * L].reshape(B, L)
        tgt_streams = arr[1 : B * L + 1].reshape(B, L)

        # Compute exact [node_value, NodeCircuitField potentials] once (B, L, 5*V)
        X_all = self._rollout_circuit_batch(inp_streams).reshape(B * L, 5 * self.vocab_size)
        y_all = tgt_streams.reshape(B * L)
        valid_idx = np.flatnonzero(y_all > 0)
        if len(valid_idx) == 0:
            return self

        rng = np.random.default_rng(self.seed)
        bs = min(self.batch_size, len(valid_idx))
        steps_per_ep = max(len(valid_idx) // bs, 1)
        total_steps = max(int(epochs) * steps_per_ep, 1)
        step_idx = 0

        for ep in range(int(epochs)):
            perm = rng.permutation(valid_idx)
            ep_losses = []
            for s in range(0, len(perm) - bs + 1, bs):
                idx = perm[s : s + bs]
                xb = X_all[idx]
                yb = y_all[idx]
                h = np.tanh(xb @ self.W1 + self.b1)
                logits = h @ self.W2 + self.b2
                probs = _softmax(logits)
                p_true = np.maximum(probs[np.arange(bs), yb], 1e-12)
                loss = float(-np.mean(np.log(p_true)))
                ep_losses.append(loss)

                dlogits = probs
                dlogits[np.arange(bs), yb] -= 1.0
                dlogits *= np.float32(1.0 / float(bs))
                gW2 = h.T @ dlogits
                gb2 = dlogits.sum(axis=0)
                dh = (dlogits @ self.W2.T) * (1.0 - h * h)
                gW1 = xb.T @ dh
                gb1 = dh.sum(axis=0)

                frac = float(step_idx) / float(total_steps)
                lr_cur = self.lr * (
                    self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + np.cos(np.pi * frac))
                )
                self._adam_update({"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}, float(lr_cur))
                self.total_tokens_trained += bs
                self.last_loss = loss
                step_idx += 1
                if log_every > 0 and step_idx % log_every == 0:
                    print(
                        f"  [SymbolWorldModel/NodeCircuit] ep={ep+1}/{epochs} "
                        f"step={step_idx}/{total_steps} loss={float(np.mean(ep_losses[-log_every:])):.4f}",
                        flush=True,
                    )
        return self

    def evaluate_stream(
        self,
        tokens: Sequence[int],
        *,
        warmup: int = 16,
    ) -> Dict[str, float]:
        """Teacher-forced read-only evaluation using detached ``NodeCircuitField`` rollouts."""
        arr = np.clip(np.asarray(tokens, dtype=np.int32).reshape(-1), 0, self.vocab_size - 1)
        if len(arr) <= warmup + 1:
            return {"tokens": 0.0, "nll": float("nan"), "ppl": float("nan"), "top1": 0.0, "top5": 0.0}
        snaps = self._rollout_circuit_batch(arr[:-1].reshape(1, -1))[0]  # (N-1, 4*V)
        tgts = arr[1:]
        nlls = []
        top1 = 0
        top5 = 0
        # Batch logits for speed
        X = snaps[warmup:]
        Y = tgts[warmup:]
        mask = Y > 0
        if not np.any(mask):
            return {"tokens": 0.0, "nll": float("nan"), "ppl": float("nan"), "top1": 0.0, "top5": 0.0}
        X = X[mask]
        Y = Y[mask]
        logits = np.tanh(X @ self.W1 + self.b1) @ self.W2 + self.b2
        probs = _softmax(logits)
        p_true = np.maximum(probs[np.arange(len(Y)), Y], 1e-12)
        nlls = -np.log(p_true)
        k5 = min(5, self.vocab_size)
        top5_idx = np.argpartition(-probs, k5 - 1, axis=1)[:, :k5]
        top1_idx = np.argmax(probs, axis=1)
        top1 = int(np.sum(top1_idx == Y))
        top5 = int(np.sum(np.any(top5_idx == Y[:, None], axis=1)))
        mean_nll = float(np.mean(nlls))
        return {
            "tokens": float(len(Y)),
            "nll": mean_nll,
            "ppl": float(np.exp(mean_nll)),
            "top1": float(top1) / float(len(Y)),
            "top5": float(top5) / float(len(Y)),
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
        experience_tree=tree,
        seed=seed,
    )
