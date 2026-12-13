"""Native discrete-symbol world model for ``core/arch`` text and sequence learning.

Solves the three architectural mismatches between continuous-control search and
discrete symbolic/text streams while preserving ``core/arch`` principles:
  1. **Discrete symbol embeddings** (no scalar ``id / V`` normalization).
  2. **Multi-timescale in-place state evolution**: coupled fast/slow RC-gated
     hidden states (``h_fast`` for local syntax, ``h_slow`` for macro topic)
     plus an optional in-context fast-weight associative matrix ``M``.
  3. **Direct world-model next-symbol distribution readout** ``P(next | state)``
     trained by truncated BPTT on real observed streams, with read-only state
     forking for lookahead/evaluation and zero pollution of live state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -16.0, 16.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(np.clip(shifted, -30.0, 0.0))
    return exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)


@dataclass
class SymbolCircuitState:
    """In-place multi-timescale state for a single discrete stream."""

    h_fast: np.ndarray
    h_slow: np.ndarray
    fw_mem: Optional[np.ndarray] = None
    step: int = 0

    def copy(self) -> "SymbolCircuitState":
        return SymbolCircuitState(
            h_fast=self.h_fast.copy(),
            h_slow=self.h_slow.copy(),
            fw_mem=None if self.fw_mem is None else self.fw_mem.copy(),
            step=int(self.step),
        )


class SymbolWorldModel:
    """Two-timescale gated RC/SSM world model over discrete symbol streams.

    - ``h_fast`` (fast RC time constant) tracks immediate local syntax/transitions.
    - ``h_slow`` (slow RC time constant) integrates macro topic & clause structure.
    - Optional ``fw_dim > 0`` maintains a gated Hebbian fast-weight matrix for
      in-context entity/phrase recall across long windows.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        embed_dim: int = 48,
        hidden_dim: int = 128,
        fw_dim: int = 24,
        bptt_len: int = 32,
        batch_streams: int = 32,
        lr: float = 0.004,
        min_lr_ratio: float = 0.15,
        weight_decay: float = 1e-5,
        grad_clip: float = 2.0,
        seed: int = 0,
    ) -> None:
        self.vocab_size = max(int(vocab_size), 2)
        self.embed_dim = max(int(embed_dim), 8)
        self.hidden_dim = max(int(hidden_dim), 16)
        self.fw_dim = max(int(fw_dim), 0)
        self.bptt_len = max(int(bptt_len), 4)
        self.batch_streams = max(int(batch_streams), 1)
        self.lr = float(lr)
        self.min_lr_ratio = float(min_lr_ratio)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.seed = int(seed)

        self.total_tokens_trained: int = 0
        self.last_loss: float = float("nan")
        self._opt_step: int = 0
        self._adam_m: Dict[str, np.ndarray] = {}
        self._adam_v: Dict[str, np.ndarray] = {}
        self._init_params()
        self.state = self.zero_state()

    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        V, D, H = self.vocab_size, self.embed_dim, self.hidden_dim
        s_e = 0.15
        s_x = float(1.0 / np.sqrt(D))
        s_h = float(1.0 / np.sqrt(H))

        # Embeddings
        self.E = (rng.normal(0.0, s_e, (V, D))).astype(np.float32)
        self.E[0] = 0.0

        # Layer 1 (Fast RC/GRU-style state: gate z1, reset r1, candidate c1)
        self.W_x1 = rng.normal(0.0, s_x, (D, 3 * H)).astype(np.float32)
        self.U_h1 = rng.normal(0.0, s_h, (H, 3 * H)).astype(np.float32)
        self.b_1 = np.zeros(3 * H, dtype=np.float32)
        # Fast-ish update gate bias (~0.45 initial update rate)
        self.b_1[:H] = -0.2

        # Layer 2 (Slow RC/GRU-style macro state: initialized with longer tau)
        self.W_x2 = rng.normal(0.0, s_h, (H, 3 * H)).astype(np.float32)
        self.U_h2 = rng.normal(0.0, s_h, (H, 3 * H)).astype(np.float32)
        self.b_2 = np.zeros(3 * H, dtype=np.float32)
        # Slow update gate bias (sigmoid(-2.2) ~= 0.10 -> tau ~= 10..40 steps)
        self.b_2[:H] = np.linspace(-1.2, -3.2, H, dtype=np.float32)

        # Readout head: combines h_fast + h_slow (+ optional fast-weight recall) -> logits
        readout_in = 2 * H + self.fw_dim
        self.W_out = rng.normal(0.0, float(1.0 / np.sqrt(readout_in)), (readout_in, V)).astype(np.float32)
        self.b_out = np.zeros(V, dtype=np.float32)

        # Optional in-context fast-weight projections (key/value/query from h_fast)
        if self.fw_dim > 0:
            F = self.fw_dim
            self.W_fw = rng.normal(0.0, s_h, (H, 3 * F)).astype(np.float32)
            self.b_fw = np.zeros(3 * F, dtype=np.float32)
            self.fw_decay = 0.96
            self.fw_eta = 0.15

    def _param_names(self) -> Tuple[str, ...]:
        names = ["E", "W_x1", "U_h1", "b_1", "W_x2", "U_h2", "b_2", "W_out", "b_out"]
        if self.fw_dim > 0:
            names.extend(["W_fw", "b_fw"])
        return tuple(names)

    def zero_state(self) -> SymbolCircuitState:
        fw = np.zeros((self.fw_dim, self.fw_dim), dtype=np.float32) if self.fw_dim > 0 else None
        return SymbolCircuitState(
            h_fast=np.zeros(self.hidden_dim, dtype=np.float32),
            h_slow=np.zeros(self.hidden_dim, dtype=np.float32),
            fw_mem=fw,
            step=0,
        )

    def reset_state(self) -> SymbolCircuitState:
        self.state = self.zero_state()
        return self.state

    def _step_batch(
        self,
        syms: np.ndarray,
        h1: np.ndarray,
        h2: np.ndarray,
        fw_mem: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, dict]:
        """Vectorized forward step for a batch of B streams."""
        H = self.hidden_dim
        x = self.E[syms]  # (B, D)

        # Fast layer (GRU-style RC cell)
        gx1 = x @ self.W_x1 + self.b_1
        gh1 = h1 @ self.U_h1
        z1 = _sigmoid(gx1[:, :H] + gh1[:, :H])
        r1 = _sigmoid(gx1[:, H : 2 * H] + gh1[:, H : 2 * H])
        c1 = np.tanh(gx1[:, 2 * H :] + r1 * gh1[:, 2 * H :])
        h1_next = (1.0 - z1) * h1 + z1 * c1

        # Slow layer (macro RC cell driven by h1_next)
        gx2 = h1_next @ self.W_x2 + self.b_2
        gh2 = h2 @ self.U_h2
        z2 = _sigmoid(gx2[:, :H] + gh2[:, :H])
        r2 = _sigmoid(gx2[:, H : 2 * H] + gh2[:, H : 2 * H])
        c2 = np.tanh(gx2[:, 2 * H :] + r2 * gh2[:, 2 * H :])
        h2_next = (1.0 - z2) * h2 + z2 * c2

        fw_next = fw_mem
        fw_read = None
        fw_cache = None
        if self.fw_dim > 0 and fw_mem is not None:
            F = self.fw_dim
            kvq = np.tanh(h1_next @ self.W_fw + self.b_fw)  # (B, 3F)
            k = kvq[:, :F]
            v = kvq[:, F : 2 * F]
            q = kvq[:, 2 * F :]
            # Normalize key for stable associative recall
            k_norm = k / np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1.0)
            # Read before write
            fw_read = np.einsum("bij,bj->bi", fw_mem, q)  # (B, F)
            # Gated Hebbian update
            fw_next = self.fw_decay * fw_mem + self.fw_eta * np.einsum("bi,bj->bij", v, k_norm)
            fw_cache = (kvq, q, fw_mem)
            readout = np.concatenate([h1_next, h2_next, fw_read], axis=1)
        else:
            readout = np.concatenate([h1_next, h2_next], axis=1)

        logits = readout @ self.W_out + self.b_out
        cache = {
            "syms": syms,
            "x": x,
            "h1": h1,
            "h2": h2,
            "gh1": gh1,
            "gh2": gh2,
            "z1": z1,
            "r1": r1,
            "c1": c1,
            "h1_next": h1_next,
            "z2": z2,
            "r2": r2,
            "c2": c2,
            "h2_next": h2_next,
            "readout": readout,
            "fw_cache": fw_cache,
        }
        return h1_next, h2_next, fw_next, logits, cache

    def observe(
        self,
        symbol: int,
        *,
        state: Optional[SymbolCircuitState] = None,
    ) -> SymbolCircuitState:
        """Advance state in-place on one observed symbol."""
        st = self.state if state is None else state
        sym = min(max(int(symbol), 0), self.vocab_size - 1)
        h1 = st.h_fast[None, :]
        h2 = st.h_slow[None, :]
        fw = None if st.fw_mem is None else st.fw_mem[None, :, :]
        h1_n, h2_n, fw_n, _logits, _cache = self._step_batch(
            np.array([sym], dtype=np.int32), h1, h2, fw,
        )
        st.h_fast[:] = h1_n[0]
        st.h_slow[:] = h2_n[0]
        if fw_n is not None and st.fw_mem is not None:
            st.fw_mem[:] = fw_n[0]
        st.step += 1
        return st

    def predict_logits(self, *, state: Optional[SymbolCircuitState] = None) -> np.ndarray:
        """Read next-symbol logits directly from current state (read-only)."""
        st = self.state if state is None else state
        if self.fw_dim > 0 and st.fw_mem is not None:
            F = self.fw_dim
            kvq = np.tanh(st.h_fast @ self.W_fw + self.b_fw)
            q = kvq[2 * F :]
            fw_read = st.fw_mem @ q
            readout = np.concatenate([st.h_fast, st.h_slow, fw_read])
        else:
            readout = np.concatenate([st.h_fast, st.h_slow])
        return (readout @ self.W_out + self.b_out).astype(np.float32)

    def predict_probs(self, *, state: Optional[SymbolCircuitState] = None) -> np.ndarray:
        return _softmax(self.predict_logits(state=state))

    def propose_top_k(
        self,
        *,
        k: int = 8,
        state: Optional[SymbolCircuitState] = None,
        exclude_unk: bool = False,
    ) -> List[Tuple[int, float]]:
        probs = self.predict_probs(state=state)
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
        # Global gradient norm clip
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = float(np.sqrt(total_sq))
        scale = min(1.0, self.grad_clip / max(norm, 1e-8))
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
            step_val = (m / bc1) / (np.sqrt(v / bc2) + eps)
            param -= np.float32(lr_cur) * step_val.astype(np.float32)
        # Keep UNK embedding anchored at 0
        self.E[0] = 0.0

    def _bptt_step(
        self,
        inp_seq: np.ndarray,
        tgt_seq: np.ndarray,
        h1: np.ndarray,
        h2: np.ndarray,
        fw_mem: Optional[np.ndarray],
        lr_cur: float,
    ) -> Tuple[float, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Run one truncated BPTT window of shape (B, T)."""
        B, T = inp_seq.shape
        H = self.hidden_dim
        caches = []
        probs_list = []
        loss_sum = 0.0
        valid_count = 0

        for t in range(T):
            h1, h2, fw_mem, logits, cache = self._step_batch(inp_seq[:, t], h1, h2, fw_mem)
            probs = _softmax(logits)
            tgts = tgt_seq[:, t]
            mask = tgts > 0
            if np.any(mask):
                p_true = np.maximum(probs[mask, tgts[mask]], 1e-12)
                loss_sum += float(-np.sum(np.log(p_true)))
                valid_count += int(np.sum(mask))
            caches.append(cache)
            probs_list.append(probs)

        if valid_count == 0:
            return 0.0, h1, h2, fw_mem

        inv_n = np.float32(1.0 / float(valid_count))
        grads = {name: np.zeros_like(getattr(self, name)) for name in self._param_names()}
        dh1_next = np.zeros((B, H), dtype=np.float32)
        dh2_next = np.zeros((B, H), dtype=np.float32)

        for t in reversed(range(T)):
            c = caches[t]
            probs = probs_list[t]
            tgts = tgt_seq[:, t]
            mask = (tgts > 0).astype(np.float32)

            dlogits = probs.copy()
            dlogits[np.arange(B), tgts] -= 1.0
            dlogits *= (mask[:, None] * inv_n)

            grads["W_out"] += c["readout"].T @ dlogits
            grads["b_out"] += dlogits.sum(axis=0)
            dread = dlogits @ self.W_out.T

            dh1 = dread[:, :H] + dh1_next
            dh2 = dread[:, H : 2 * H] + dh2_next

            if self.fw_dim > 0 and c["fw_cache"] is not None:
                F = self.fw_dim
                kvq, _q, fw_prev = c["fw_cache"]
                dfw_read = dread[:, 2 * H :]
                dq = np.einsum("bij,bi->bj", fw_prev, dfw_read)
                dkvq = np.zeros_like(kvq)
                dkvq[:, 2 * F :] = dq * (1.0 - kvq[:, 2 * F :] ** 2)
                grads["W_fw"] += c["h1_next"].T @ dkvq
                grads["b_fw"] += dkvq.sum(axis=0)
                dh1 = dh1 + dkvq @ self.W_fw.T

            # Backprop through slow layer (Layer 2)
            z2, r2, c2, h2_prev, gh2 = c["z2"], c["r2"], c["c2"], c["h2"], c["gh2"]
            dz2 = dh2 * (c2 - h2_prev) * z2 * (1.0 - z2)
            dc2 = dh2 * z2 * (1.0 - c2 * c2)
            dr2 = (dc2 * gh2[:, 2 * H :]) * r2 * (1.0 - r2)
            dg2 = np.concatenate([dz2, dr2, dc2], axis=1)
            dgh2 = np.concatenate([dz2, dr2, dc2 * r2], axis=1)

            grads["W_x2"] += c["h1_next"].T @ dg2
            grads["b_2"] += dg2.sum(axis=0)
            grads["U_h2"] += h2_prev.T @ dgh2
            dh2_next = dh2 * (1.0 - z2) + dgh2 @ self.U_h2.T
            dh1 = dh1 + dg2 @ self.W_x2.T

            # Backprop through fast layer (Layer 1)
            z1, r1, c1, h1_prev, gh1 = c["z1"], c["r1"], c["c1"], c["h1"], c["gh1"]
            dz1 = dh1 * (c1 - h1_prev) * z1 * (1.0 - z1)
            dc1 = dh1 * z1 * (1.0 - c1 * c1)
            dr1 = (dc1 * gh1[:, 2 * H :]) * r1 * (1.0 - r1)
            dg1 = np.concatenate([dz1, dr1, dc1], axis=1)
            dgh1 = np.concatenate([dz1, dr1, dc1 * r1], axis=1)

            grads["W_x1"] += c["x"].T @ dg1
            grads["b_1"] += dg1.sum(axis=0)
            grads["U_h1"] += h1_prev.T @ dgh1
            dh1_next = dh1 * (1.0 - z1) + dgh1 @ self.U_h1.T
            dx = dg1 @ self.W_x1.T
            np.add.at(grads["E"], c["syms"], dx)

        self._adam_update(grads, lr_cur)
        self.total_tokens_trained += valid_count
        mean_loss = loss_sum / float(valid_count)
        self.last_loss = mean_loss
        return mean_loss, h1, h2, fw_mem

    def fit_stream(
        self,
        tokens: Sequence[int],
        *,
        epochs: int = 1,
        log_every: int = 0,
    ) -> "SymbolWorldModel":
        """Train on a discrete token stream via multi-stream truncated BPTT."""
        arr = np.clip(np.asarray(tokens, dtype=np.int32).reshape(-1), 0, self.vocab_size - 1)
        n = len(arr)
        T = min(self.bptt_len, max(n // 8, 4))
        B = min(self.batch_streams, max(n // (T * 2), 1))
        usable = (n - 1) // B
        if usable <= T:
            return self
        streams = arr[: B * usable + 1]
        inp_all = streams[:-1].reshape(B, usable)
        tgt_all = streams[1:].reshape(B, usable)
        n_windows = usable // T
        total_steps = max(int(epochs) * n_windows, 1)
        step_idx = 0

        for ep in range(int(epochs)):
            h1 = np.zeros((B, self.hidden_dim), dtype=np.float32)
            h2 = np.zeros((B, self.hidden_dim), dtype=np.float32)
            fw = (
                np.zeros((B, self.fw_dim, self.fw_dim), dtype=np.float32)
                if self.fw_dim > 0 else None
            )
            ep_losses = []
            for w in range(n_windows):
                s = w * T
                e = s + T
                frac = float(step_idx) / float(total_steps)
                lr_cur = self.lr * (self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + np.cos(np.pi * frac)))
                loss, h1, h2, fw = self._bptt_step(
                    inp_all[:, s:e], tgt_all[:, s:e], h1, h2, fw, float(lr_cur),
                )
                ep_losses.append(loss)
                step_idx += 1
                if log_every > 0 and step_idx % log_every == 0:
                    print(
                        f"  [SymbolWorldModel] ep={ep+1}/{epochs} step={step_idx}/{total_steps} "
                        f"loss={float(np.mean(ep_losses[-log_every:])):.4f} lr={lr_cur:.5f}",
                        flush=True,
                    )
        return self

    def evaluate_stream(
        self,
        tokens: Sequence[int],
        *,
        warmup: int = 16,
    ) -> Dict[str, float]:
        """Teacher-forced evaluation on an unseen token stream (read-only)."""
        arr = np.clip(np.asarray(tokens, dtype=np.int32).reshape(-1), 0, self.vocab_size - 1)
        st = self.zero_state()
        nlls = []
        top1 = 0
        top5 = 0
        for i in range(len(arr) - 1):
            self.observe(int(arr[i]), state=st)
            if i + 1 < warmup:
                continue
            tgt = int(arr[i + 1])
            if tgt <= 0:
                continue
            probs = self.predict_probs(state=st)
            nlls.append(-float(np.log(max(float(probs[tgt]), 1e-12))))
            top5_ids = np.argpartition(-probs, min(5, len(probs) - 1))[:5]
            top5_ids = top5_ids[np.argsort(-probs[top5_ids])]
            if int(top5_ids[0]) == tgt:
                top1 += 1
            if tgt in top5_ids:
                top5 += 1
        n = max(len(nlls), 1)
        mean_nll = float(np.mean(nlls)) if nlls else float("nan")
        return {
            "tokens": float(len(nlls)),
            "nll": mean_nll,
            "ppl": float(np.exp(mean_nll)) if np.isfinite(mean_nll) else float("nan"),
            "top1": float(top1) / float(n),
            "top5": float(top5) / float(n),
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
        """Open-loop continuation from a prompt using a forked read-only state."""
        rng = np.random.default_rng(seed)
        st = self.zero_state()
        seq = [min(max(int(t), 0), self.vocab_size - 1) for t in prompt_tokens]
        for tok in seq:
            self.observe(tok, state=st)
        out: List[int] = []
        for _ in range(int(length)):
            cands = self.propose_top_k(k=top_k, state=st, exclude_unk=True)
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
            self.observe(nxt, state=st)
        return out
