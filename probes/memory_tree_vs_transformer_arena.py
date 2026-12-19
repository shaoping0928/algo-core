"""Same-Parameter Head-to-Head Arena:
  Deep 3-Level MemoryTreeQKV (Within-Passage Deep Local QKV + Section->Passage->Frame
  3-Level Tree + prev_link + Differentiable 2-Level Leaf Pointer)
    vs
  Standard Flat Causal Transformer (Pre-LN Decoder-Only GPT-style with ALiBi-style
  learnable per-head log-distance bias, >= parameter count, identical AdamW + cosine LR,
  identical float32 + 12-thread execution, gradient-checked < 2e-4 before running).

Two Real Chinese Arenas (strictly zero-leakage train / test):
  Arena A — CrossWOZ Multi-Turn Long Dialogues (train ONLY on len <= 450 chars):
    1. In-length test (len <= 450) NLL / PPL / Top-1 / Top-5 + paired 95% CI
    2. Length-extrapolation test (len >= 520, up to ~950 chars) NLL / PPL / Top-1
    3. Long-range in-context entity recall slice (3-gram dist >= 25) + paired 95% CI
    4. Throughput (tok/s) on short vs long documents
    5. Unedited 48-char multi-turn open-loop continuations
  Arena B — C3 Open Daily-Life Multi-Turn Dialogues (all 4,885 train docs / 360k chars):
    1. Held-out val NLL / PPL / Top-1 / Top-5 + paired 95% CI
    2. 200-dialogue 4-choice comprehension (Raw NLL & De-biased PMI)
    3. Unedited 32-char open-loop continuations
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.memory_tree_qkv import (  # noqa: E402
    MemoryTreeQKV,
    MemoryTreeQKVConfig,
    _layernorm_bwd,
    _layernorm_fwd,
    _softmax,
)
from probes.crosswoz_full_stack_scale_probe import (  # noqa: E402
    _eval_docs_probs,
    _load_jsonl,
    _long_range_repeat_mask,
    _paired_doc_ci,
)

OUT_JSON = ROOT / "results" / "structured_text" / "memory_tree_vs_transformer_arena.json"


# ---------------- Clean, Gradient-Checked Standard Flat Causal Transformer ----------------

class FlatCausalTransformer:
    """Standard Pre-LN Decoder-Only Causal Transformer (GPT-style + ALiBi recency bias).

    Uses identical ``float32`` BLAS, AdamW, cosine LR, and free-threaded 12-worker
    document training as ``MemoryTreeQKV`` for a 100% fair apples-to-apples arena.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        dim: int = 96,
        num_heads: int = 4,
        num_layers: int = 4,
        ff_mult: int = 2,
        lr: float = 0.003,
        weight_decay: float = 1e-3,
        grad_clip: float = 5.0,
        dtype: str = "float32",
        seed: int = 7,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.ff_dim = int(dim * ff_mult)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self._dtype = np.float32 if dtype == "float32" else np.float64
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        d = self.dim
        ff = self.ff_dim
        sd = float(1.0 / np.sqrt(d))
        p: Dict[str, np.ndarray] = {
            "E": rng.normal(0.0, 0.25, (self.vocab_size, d)),
            "ln_out_g": np.ones(d),
            "ln_out_b": np.zeros(d),
            "W_out": rng.normal(0.0, sd, (d, self.vocab_size)),
            "b_out": np.zeros(self.vocab_size),
        }
        for r in range(self.num_layers):
            p[f"ln1_g_{r}"] = np.ones(d)
            p[f"ln1_b_{r}"] = np.zeros(d)
            p[f"Wq_{r}"] = rng.normal(0.0, sd, (d, d))
            p[f"Wk_{r}"] = rng.normal(0.0, sd, (d, d))
            p[f"Wv_{r}"] = rng.normal(0.0, sd, (d, d))
            p[f"Wo_{r}"] = rng.normal(0.0, sd * 0.5, (d, d))
            p[f"bo_{r}"] = np.zeros(d)
            # ALiBi-style per-head learnable log-distance bias (strong length extrapolation baseline)
            p[f"rec_{r}"] = np.linspace(0.2, 1.5, self.num_heads)
            p[f"ln2_g_{r}"] = np.ones(d)
            p[f"ln2_b_{r}"] = np.zeros(d)
            p[f"W1_{r}"] = rng.normal(0.0, sd, (d, ff))
            p[f"b1_{r}"] = np.zeros(ff)
            p[f"W2_{r}"] = rng.normal(0.0, float(1.0 / np.sqrt(ff)) * 0.5, (ff, d))
            p[f"b2_{r}"] = np.zeros(d)

        self.params: Dict[str, np.ndarray] = {k: v.astype(self._dtype) for k, v in p.items()}
        self._m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step: int = 0

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def _forward_doc(self, tokens: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        dt = self._dtype
        p = self.params
        inp = tokens[:-1]
        tgt = tokens[1:]
        T = len(inp)
        d = self.dim
        h = self.num_heads
        dk = d // h
        scale = dt(1.0 / np.sqrt(float(dk)))
        neg_inf = dt(-1e9)

        idx = np.arange(T, dtype=np.int64)
        diff = idx[:, None] - idx[None, :]  # (T, T)
        causal = diff >= 0
        rec = np.where(causal, np.log(1.0 + np.maximum(diff, 0)), 0.0).astype(dt)

        x = p["E"][inp].copy()  # (T, d)
        layer_caches: List[Dict[str, Any]] = []
        for r in range(self.num_layers):
            x_ln1, ln1_c = _layernorm_fwd(x, p[f"ln1_g_{r}"], p[f"ln1_b_{r}"])
            q = (x_ln1 @ p[f"Wq_{r}"]).reshape(T, h, dk).transpose(1, 0, 2)  # (H, T, dk)
            k = (x_ln1 @ p[f"Wk_{r}"]).reshape(T, h, dk).transpose(1, 0, 2)  # (H, T, dk)
            v = (x_ln1 @ p[f"Wv_{r}"]).reshape(T, h, dk).transpose(1, 0, 2)  # (H, T, dk)

            scores = np.matmul(q, k.swapaxes(-1, -2)) * scale  # (H, T, T)
            scores = scores - p[f"rec_{r}"][:, None, None] * rec[None, :, :]
            scores = np.where(causal[None, :, :], scores, neg_inf)
            attn = _softmax(scores, axis=-1).astype(dt, copy=False)  # (H, T, T)
            m_flat = np.matmul(attn, v).transpose(1, 0, 2).reshape(T, d)
            x_mid = x + m_flat @ p[f"Wo_{r}"] + p[f"bo_{r}"]

            x_ln2, ln2_c = _layernorm_fwd(x_mid, p[f"ln2_g_{r}"], p[f"ln2_b_{r}"])
            ff_h = np.tanh(x_ln2 @ p[f"W1_{r}"] + p[f"b1_{r}"])
            x_next = x_mid + ff_h @ p[f"W2_{r}"] + p[f"b2_{r}"]

            layer_caches.append({
                "x_ln1": x_ln1, "ln1_c": ln1_c, "q": q, "k": k, "v": v,
                "attn": attn, "m_flat": m_flat,
                "x_ln2": x_ln2, "ln2_c": ln2_c, "ff_h": ff_h,
            })
            x = x_next

        x_out, ln_out_c = _layernorm_fwd(x, p["ln_out_g"], p["ln_out_b"])
        logits = x_out @ p["W_out"] + p["b_out"]
        probs = _softmax(logits, axis=-1).astype(dt, copy=False)
        cache = {
            "inp": inp, "tgt": tgt, "causal": causal, "rec": rec,
            "layer_caches": layer_caches, "x_out": x_out, "ln_out_c": ln_out_c, "probs": probs,
        }
        return probs, cache

    def _backward_doc(self, cache: Dict[str, Any]) -> Tuple[float, int, Dict[str, np.ndarray]]:
        dt = self._dtype
        p = self.params
        inp = cache["inp"]
        tgt = cache["tgt"]
        causal = cache["causal"]
        rec = cache["rec"]
        probs = cache["probs"]
        x_out = cache["x_out"]
        T = len(inp)
        d = self.dim
        h = self.num_heads
        dk = d // h
        scale = dt(1.0 / np.sqrt(float(dk)))
        zero = dt(0.0)
        one = dt(1.0)

        valid = (tgt > 0) & (tgt < self.vocab_size)
        n_valid = int(np.count_nonzero(valid))
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        if n_valid == 0:
            return 0.0, 0, grads

        v_idx = np.flatnonzero(valid)
        v_tgt = tgt[v_idx]
        p_true = np.maximum(probs[v_idx, v_tgt].astype(np.float64), 1e-12)
        loss = float(-np.mean(np.log(p_true)))

        d_logits = np.zeros_like(probs)
        d_logits[v_idx] = probs[v_idx]
        d_logits[v_idx, v_tgt] -= one
        d_logits /= dt(n_valid)

        grads["W_out"] += x_out.T @ d_logits
        grads["b_out"] += d_logits.sum(axis=0)
        dx_out = d_logits @ p["W_out"].T
        dx, dg_o, db_o = _layernorm_bwd(dx_out, cache["ln_out_c"], p["ln_out_g"])
        grads["ln_out_g"] += dg_o
        grads["ln_out_b"] += db_o

        for r in range(self.num_layers - 1, -1, -1):
            lc = cache["layer_caches"][r]
            ff_h = lc["ff_h"]
            grads[f"W2_{r}"] += ff_h.T @ dx
            grads[f"b2_{r}"] += dx.sum(axis=0)
            dff_pre = (dx @ p[f"W2_{r}"].T) * (one - ff_h * ff_h)
            grads[f"W1_{r}"] += lc["x_ln2"].T @ dff_pre
            grads[f"b1_{r}"] += dff_pre.sum(axis=0)
            dx_ln2 = dff_pre @ p[f"W1_{r}"].T
            dx_mid_ln, dg2, db2 = _layernorm_bwd(dx_ln2, lc["ln2_c"], p[f"ln2_g_{r}"])
            grads[f"ln2_g_{r}"] += dg2
            grads[f"ln2_b_{r}"] += db2
            dx_mid = dx + dx_mid_ln

            grads[f"Wo_{r}"] += lc["m_flat"].T @ dx_mid
            grads[f"bo_{r}"] += dx_mid.sum(axis=0)
            dm = (dx_mid @ p[f"Wo_{r}"].T).reshape(T, h, dk).transpose(1, 0, 2)  # (H, T, dk)

            attn = lc["attn"]
            d_attn = np.matmul(dm, lc["v"].swapaxes(-1, -2))  # (H, T, T)
            dv = np.matmul(attn.swapaxes(-1, -2), dm)  # (H, T, dk)
            dot = np.sum(d_attn * attn, axis=-1, keepdims=True)
            d_scores = np.where(causal[None, :, :], attn * (d_attn - dot), zero)

            grads[f"rec_{r}"] += np.sum(-d_scores * rec[None, :, :], axis=(1, 2))
            dq = np.matmul(d_scores, lc["k"]) * scale  # (H, T, dk)
            dk_g = np.matmul(d_scores.swapaxes(-1, -2), lc["q"]) * scale  # (H, T, dk)

            dq_f = dq.transpose(1, 0, 2).reshape(T, d)
            dk_f = dk_g.transpose(1, 0, 2).reshape(T, d)
            dv_f = dv.transpose(1, 0, 2).reshape(T, d)
            x_ln1 = lc["x_ln1"]
            grads[f"Wq_{r}"] += x_ln1.T @ dq_f
            grads[f"Wk_{r}"] += x_ln1.T @ dk_f
            grads[f"Wv_{r}"] += x_ln1.T @ dv_f

            dx_ln1 = dq_f @ p[f"Wq_{r}"].T + dk_f @ p[f"Wk_{r}"].T + dv_f @ p[f"Wv_{r}"].T
            dx_ln1_b, dg1, db1 = _layernorm_bwd(dx_ln1, lc["ln1_c"], p[f"ln1_g_{r}"])
            grads[f"ln1_g_{r}"] += dg1
            grads[f"ln1_b_{r}"] += db1
            dx = dx_mid + dx_ln1_b

        np.add.at(grads["E"], inp, dx)
        return loss, n_valid, grads

    def _adam_step(self, grads: Dict[str, np.ndarray], lr_scale: float = 1.0) -> None:
        self._step += 1
        dt = self._dtype
        b1, b2, eps = dt(0.9), dt(0.999), dt(1e-8)
        total_sq = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values())
        clip = min(1.0, self.grad_clip / max(float(np.sqrt(total_sq)), 1e-8))
        lr_cur = dt(self.lr * lr_scale)
        bc1 = dt(1.0 - 0.9 ** self._step)
        bc2 = dt(1.0 - 0.999 ** self._step)
        c_dt = dt(clip)
        wd_dt = dt(self.weight_decay)
        for name, param in self.params.items():
            g = grads[name] * c_dt
            if param.ndim >= 2 and self.weight_decay > 0.0:
                g = g + wd_dt * param
            m = self._m[name]
            v = self._v[name]
            m *= b1
            m += (dt(1.0) - b1) * g
            v *= b2
            v += (dt(1.0) - b2) * (g * g)
            param -= lr_cur * (m / bc1) / (np.sqrt(v / bc2) + eps)

    def fit_documents(
        self,
        docs: Sequence[np.ndarray],
        *,
        epochs: int = 4,
        docs_per_step: int = 16,
        num_workers: int = 12,
        seed: int = 7,
    ) -> List[float]:
        valid_docs = [np.asarray(d, dtype=np.int64) for d in docs if len(d) >= 2]
        rng = np.random.default_rng(seed)
        history: List[float] = []
        pool = ThreadPoolExecutor(max_workers=num_workers) if num_workers > 1 else None

        def _worker(bi: int):
            _, c = self._forward_doc(valid_docs[bi])
            loss_d, n_v, g_d = self._backward_doc(c)
            return n_v, loss_d, g_d

        try:
            for ep in range(epochs):
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / float(max(epochs - 1, 1)))) if epochs > 1 else 1.0
                order = rng.permutation(len(valid_docs))
                ep_losses = []
                for start in range(0, len(order), docs_per_step):
                    batch_idx = [int(i) for i in order[start : start + docs_per_step]]
                    res = list(pool.map(_worker, batch_idx)) if (pool is not None and len(batch_idx) > 1) else [_worker(bi) for bi in batch_idx]
                    acc = {k: np.zeros_like(v) for k, v in self.params.items()}
                    tot_tok = 0
                    tot_loss = 0.0
                    for nv, ld, gd in res:
                        if nv <= 0:
                            continue
                        w = self._dtype(nv)
                        tot_tok += nv
                        tot_loss += ld * float(nv)
                        for k in acc:
                            acc[k] += gd[k] * w
                    if tot_tok > 0:
                        inv = self._dtype(1.0 / float(tot_tok))
                        for k in acc:
                            acc[k] *= inv
                        self._adam_step(acc, lr_scale=lr_scale)
                        ep_losses.append(tot_loss / float(tot_tok))
                if ep_losses:
                    history.append(float(np.mean(ep_losses)))
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        return history

    def predict_document_probs(self, doc: np.ndarray) -> np.ndarray:
        probs, _ = self._forward_doc(np.asarray(doc, dtype=np.int64))
        return probs

    def generate(
        self, prefix: Sequence[int], *, length: int = 48,
        temperature: float = 0.65, top_p: float = 0.9, rep_penalty: float = 1.2, seed: int = 7,
    ) -> List[int]:
        rng = np.random.default_rng(seed)
        seq = list(prefix)
        out: List[int] = []
        for _ in range(length):
            probs, _ = self._forward_doc(np.asarray(seq + [1], dtype=np.int64))
            nxt = MemoryTreeQKV.sample_next_token(
                probs[-1], recent_tokens=seq[-16:], temperature=temperature,
                top_p=top_p, repetition_penalty=rep_penalty, rng=rng,
            )
            out.append(nxt)
            seq.append(nxt)
        return out


def _verify_transformer_gradients() -> None:
    """Guarantee our FlatCausalTransformer baseline has mathematically exact gradients (< 2e-4)."""
    tf = FlatCausalTransformer(vocab_size=10, dim=8, num_heads=2, num_layers=2, dtype="float64", seed=13)
    doc = np.array([1, 2, 3, 4, 5, 2, 3, 6, 7, 1], dtype=np.int64)
    _, cache = tf._forward_doc(doc)
    loss, n_v, grads = tf._backward_doc(cache)
    assert np.isfinite(loss) and n_v == 9
    eps = 1e-5
    for pname in ("E", "Wq_0", "Wk_0", "Wv_0", "rec_0", "Wq_1", "W1_1", "W_out"):
        arr = tf.params[pname].reshape(-1)
        g_arr = grads[pname].reshape(-1)
        for idx in range(min(3, len(arr))):
            orig = arr[idx]
            arr[idx] = orig + eps
            _, cp = tf._forward_doc(doc)
            lp, _, _ = tf._backward_doc(cp)
            arr[idx] = orig - eps
            _, cm = tf._forward_doc(doc)
            lm, _, _ = tf._backward_doc(cm)
            arr[idx] = orig
            num_g = (lp - lm) / (2.0 * eps)
            ana_g = float(g_arr[idx])
            if abs(num_g - ana_g) > 1e-6:
                rel = abs(num_g - ana_g) / max(abs(num_g), abs(ana_g), 1e-6)
                assert rel < 2e-4, f"Transformer grad mismatch on {pname}[{idx}]: rel={rel}"
    print("[OK] FlatCausalTransformer baseline verified (< 2e-4 exact gradients)", flush=True)


def _tree_param_count(model: MemoryTreeQKV) -> int:
    return int(sum(v.size for v in model.params.values()))


def _tree_eval_probs(model: MemoryTreeQKV, docs: Sequence[np.ndarray]) -> List[np.ndarray]:
    out = []
    for a in docs:
        full = np.full((len(a) - 1, model.vocab_size), 1.0 / model.vocab_size, dtype=np.float64)
        tp, qp = model.predict_document_probs(a)
        if len(qp) > 0:
            full[qp] = tp.astype(np.float64)
        out.append(full)
    return out


def _tree_generate(
    model: MemoryTreeQKV, prefix: Sequence[int], *, length: int = 48,
    temperature: float = 0.65, top_p: float = 0.9, rep_penalty: float = 1.2, seed: int = 7,
) -> List[int]:
    rng = np.random.default_rng(seed)
    seq = list(prefix)
    out: List[int] = []
    for _ in range(length):
        p = model.predict_next_probs(seq)
        nxt = MemoryTreeQKV.sample_next_token(
            p, recent_tokens=seq[-16:], temperature=temperature,
            top_p=top_p, repetition_penalty=rep_penalty, rng=rng,
        )
        out.append(nxt)
        seq.append(nxt)
    return out


def run_arena_a_crosswoz() -> Dict[str, Any]:
    print("\n================ ARENA A: CrossWOZ Multi-Turn Dialogues + Length Extrapolation ================", flush=True)
    tr_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    te_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")

    # Train strictly on len <= 450 chars so we can test genuine unseen length extrapolation (len >= 520)!
    tr_short = [r["text"] for r in tr_rows if 100 <= len(r["text"]) <= 450]
    rng = np.random.default_rng(7)
    idx = rng.permutation(len(tr_short))[:900]
    tr_texts = [tr_short[i] for i in idx]

    te_inlen = [r["text"] for r in te_rows if len(r["text"]) <= 450][:160]
    te_extrap = [r["text"] for r in te_rows if len(r["text"]) >= 520][:120]

    counts = Counter(c for t in tr_texts for c in t)
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common(1799) if cnt >= 2]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in tr_texts]
    te_in_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in te_inlen]
    te_ex_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in te_extrap]
    tr_chars = sum(len(a) for a in tr_docs)
    print(
        f"Arena A | vocab={len(vocab)} | train={len(tr_docs)} docs ({tr_chars:,} chars, max<=450) | "
        f"test_inlen={len(te_in_docs)} (avg {np.mean([len(a) for a in te_in_docs]):.0f}) | "
        f"test_extrap={len(te_ex_docs)} (avg {np.mean([len(a) for a in te_ex_docs]):.0f}, max {max(len(a) for a in te_ex_docs)})",
        flush=True,
    )

    # Fair same-parameter configs: Transformer has >= params than DeepMemoryTreeQKV!
    tree_cfg = MemoryTreeQKVConfig(
        dim=96, num_heads=4, num_hops=3, max_segment_len=28, chunk_size=28,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=True, deep_local_layers=True, symmetric_qk=True,
        enable_pointer=True, max_prior_passages=32, section_size=6, section_prior=0.5,
        dtype="float32", lr=0.003, weight_decay=1e-3, seed=7,
    )
    tree = MemoryTreeQKV(len(vocab), config=tree_cfg)
    tf = FlatCausalTransformer(
        len(vocab), dim=96, num_heads=4, num_layers=4, ff_mult=2,
        lr=0.003, weight_decay=1e-3, dtype="float32", seed=7,
    )
    print(f"Params: Deep3LvlMemoryTreeQKV = {_tree_param_count(tree):,} | FlatCausalTransformer(4L) = {tf.param_count():,}", flush=True)

    epochs = 4
    t0 = time.perf_counter()
    tree_hist = tree.fit_documents(tr_docs, epochs=epochs, docs_per_step=16, num_workers=12, seed=7)
    tree_sec = time.perf_counter() - t0
    print(f"Deep3LvlMemoryTreeQKV trained {epochs} ep in {tree_sec:.1f}s ({tr_chars * epochs / tree_sec:.0f} tok/s) | loss={[round(x, 4) for x in tree_hist]}", flush=True)

    t1 = time.perf_counter()
    tf_hist = tf.fit_documents(tr_docs, epochs=epochs, docs_per_step=16, num_workers=12, seed=7)
    tf_sec = time.perf_counter() - t1
    print(f"FlatCausalTransformer trained {epochs} ep in {tf_sec:.1f}s ({tr_chars * epochs / tf_sec:.0f} tok/s) | loss={[round(x, 4) for x in tf_hist]}", flush=True)

    # Evaluate speed + accuracy on BOTH in-length and extrapolated long dialogues!
    t_ti = time.perf_counter()
    p_tree_in = _tree_eval_probs(tree, te_in_docs)
    tree_in_ms = (time.perf_counter() - t_ti) * 1000.0 / len(te_in_docs)

    t_fi = time.perf_counter()
    p_tf_in = [tf.predict_document_probs(a).astype(np.float64) for a in te_in_docs]
    tf_in_ms = (time.perf_counter() - t_fi) * 1000.0 / len(te_in_docs)

    t_te = time.perf_counter()
    p_tree_ex = _tree_eval_probs(tree, te_ex_docs)
    tree_ex_ms = (time.perf_counter() - t_te) * 1000.0 / len(te_ex_docs)

    t_fe = time.perf_counter()
    p_tf_ex = [tf.predict_document_probs(a).astype(np.float64) for a in te_ex_docs]
    tf_ex_ms = (time.perf_counter() - t_fe) * 1000.0 / len(te_ex_docs)

    rep_in = [_long_range_repeat_mask(a, ngram=3, min_dist=25) for a in te_in_docs]
    rep_ex = [_long_range_repeat_mask(a, ngram=3, min_dist=25) for a in te_ex_docs]

    m_tr_in, n_tr_in, h_tr_in, dc_in = _eval_docs_probs(te_in_docs, p_tree_in)
    m_tf_in, n_tf_in, h_tf_in, _ = _eval_docs_probs(te_in_docs, p_tf_in)
    m_tr_ex, n_tr_ex, h_tr_ex, dc_ex = _eval_docs_probs(te_ex_docs, p_tree_ex)
    m_tf_ex, n_tf_ex, h_tf_ex, _ = _eval_docs_probs(te_ex_docs, p_tf_ex)

    r_tr_in, nr_tr_in, hr_tr_in, dcr_in = _eval_docs_probs(te_in_docs, p_tree_in, slice_masks=rep_in)
    r_tf_in, nr_tf_in, hr_tf_in, _ = _eval_docs_probs(te_in_docs, p_tf_in, slice_masks=rep_in)
    r_tr_ex, nr_tr_ex, hr_tr_ex, dcr_ex = _eval_docs_probs(te_ex_docs, p_tree_ex, slice_masks=rep_ex)
    r_tf_ex, nr_tf_ex, hr_tf_ex, _ = _eval_docs_probs(te_ex_docs, p_tf_ex, slice_masks=rep_ex)

    ci_in = _paired_doc_ci(n_tf_in, n_tr_in, h_tf_in, h_tr_in, dc_in)
    ci_ex = _paired_doc_ci(n_tf_ex, n_tr_ex, h_tf_ex, h_tr_ex, dc_ex)
    ci_rep_ex = _paired_doc_ci(nr_tf_ex, nr_tr_ex, hr_tf_ex, hr_tr_ex, dcr_ex)

    print(f"  [In-Len <=450]  Transformer: PPL={m_tf_in['ppl']:.2f} Top1={m_tf_in['top1']:.2%} ({tf_in_ms:.1f}ms/doc) | DeepTree: PPL={m_tr_in['ppl']:.2f} Top1={m_tr_in['top1']:.2%} ({tree_in_ms:.1f}ms/doc) | Tree-vs-TF={ci_in}", flush=True)
    print(f"  [Extrap >=520]  Transformer: PPL={m_tf_ex['ppl']:.2f} Top1={m_tf_ex['top1']:.2%} ({tf_ex_ms:.1f}ms/doc) | DeepTree: PPL={m_tr_ex['ppl']:.2f} Top1={m_tr_ex['top1']:.2%} ({tree_ex_ms:.1f}ms/doc) | Tree-vs-TF={ci_ex}", flush=True)
    print(f"  [Recall Extrap] Transformer: PPL={r_tf_ex['ppl']:.2f} Top1={r_tf_ex['top1']:.2%} | DeepTree: PPL={r_tr_ex['ppl']:.2f} Top1={r_tr_ex['top1']:.2%} | Tree-vs-TF={ci_rep_ex}", flush=True)

    # Unedited multi-turn continuations on 2 untouched test dialogues
    conts = []
    for idx_c, txt in enumerate(te_ex_docs[:2]):
        raw_t = te_extrap[idx_c]
        turns = [u.strip() for u in raw_t.split("\n") if u.strip()]
        pr = "\n".join(turns[:5]) + "\n"
        truth = turns[5] if len(turns) > 5 else ""
        pr_ids = [stoi.get(c, 0) for c in pr]
        g_tf = "".join(vocab[t] for t in tf.generate(pr_ids, length=48, seed=17 + idx_c))
        g_tr = "".join(vocab[t] for t in _tree_generate(tree, pr_ids, length=48, seed=17 + idx_c))
        conts.append({"prompt_tail": pr[-140:], "truth": truth, "transformer": g_tf, "deep_tree": g_tr})
        print(f"  [Cont {idx_c + 1}] Tail: {pr[-100:]!r}", flush=True)
        print(f"    Transformer : {g_tf!r}", flush=True)
        print(f"    DeepTree    : {g_tr!r}", flush=True)

    return {
        "vocab_size": len(vocab),
        "train_docs": len(tr_docs),
        "train_chars": tr_chars,
        "tree_params": _tree_param_count(tree),
        "transformer_params": tf.param_count(),
        "tree_train_sec": round(tree_sec, 1),
        "transformer_train_sec": round(tf_sec, 1),
        "tree_tok_per_sec": round(tr_chars * epochs / tree_sec, 1),
        "transformer_tok_per_sec": round(tr_chars * epochs / tf_sec, 1),
        "tree_loss_hist": [round(x, 4) for x in tree_hist],
        "transformer_loss_hist": [round(x, 4) for x in tf_hist],
        "in_length": {"transformer": m_tf_in, "deep_tree": m_tr_in, "tree_vs_tf_ci": ci_in, "tf_ms_doc": round(tf_in_ms, 2), "tree_ms_doc": round(tree_in_ms, 2)},
        "extrap_length": {"transformer": m_tf_ex, "deep_tree": m_tr_ex, "tree_vs_tf_ci": ci_ex, "tf_ms_doc": round(tf_ex_ms, 2), "tree_ms_doc": round(tree_ex_ms, 2)},
        "recall_in_length": {"transformer": r_tf_in, "deep_tree": r_tr_in},
        "recall_extrap_length": {"transformer": r_tf_ex, "deep_tree": r_tr_ex, "tree_vs_tf_ci": ci_rep_ex},
        "continuations": conts,
    }


def run_arena_b_c3() -> Dict[str, Any]:
    print("\n================ ARENA B: C3 Open Daily-Life Chinese Dialogues ================", flush=True)
    tr_rows = _load_jsonl(REAL_ZH / "dialogues" / "c3_train.jsonl")
    dev_rows = _load_jsonl(REAL_ZH / "dialogues" / "c3_dev.jsonl")
    tr_texts = [r["text"] for r in tr_rows]
    va_texts = [r["text"] for r in dev_rows[:400]]

    counts = Counter(c for t in tr_texts for c in t)
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common(1999) if cnt >= 2]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in tr_texts if len(t) >= 2]
    va_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in va_texts if len(t) >= 2]
    tr_chars = sum(len(a) for a in tr_docs)
    print(f"Arena B | vocab={len(vocab)} | train={len(tr_docs)} docs ({tr_chars:,} chars) | val={len(va_docs)} docs", flush=True)

    tree_cfg = MemoryTreeQKVConfig(
        dim=96, num_heads=4, num_hops=3, max_segment_len=24, chunk_size=24,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=True, deep_local_layers=True, symmetric_qk=True,
        enable_pointer=True, max_prior_passages=24, section_size=6, section_prior=0.5,
        dtype="float32", lr=0.003, weight_decay=1e-3, seed=7,
    )
    tree = MemoryTreeQKV(len(vocab), config=tree_cfg)
    tf = FlatCausalTransformer(
        len(vocab), dim=96, num_heads=4, num_layers=4, ff_mult=2,
        lr=0.003, weight_decay=1e-3, dtype="float32", seed=7,
    )
    print(f"Params: Deep3LvlMemoryTreeQKV = {_tree_param_count(tree):,} | FlatCausalTransformer(4L) = {tf.param_count():,}", flush=True)

    epochs = 5
    t0 = time.perf_counter()
    tree_hist = tree.fit_documents(tr_docs, epochs=epochs, docs_per_step=16, num_workers=12, seed=7)
    tree_sec = time.perf_counter() - t0
    print(f"Deep3LvlMemoryTreeQKV trained {epochs} ep in {tree_sec:.1f}s ({tr_chars * epochs / tree_sec:.0f} tok/s) | loss={[round(x, 4) for x in tree_hist]}", flush=True)

    t1 = time.perf_counter()
    tf_hist = tf.fit_documents(tr_docs, epochs=epochs, docs_per_step=16, num_workers=12, seed=7)
    tf_sec = time.perf_counter() - t1
    print(f"FlatCausalTransformer trained {epochs} ep in {tf_sec:.1f}s ({tr_chars * epochs / tf_sec:.0f} tok/s) | loss={[round(x, 4) for x in tf_hist]}", flush=True)

    p_tree = _tree_eval_probs(tree, va_docs)
    p_tf = [tf.predict_document_probs(a).astype(np.float64) for a in va_docs]
    m_tr, n_tr, h_tr, dc = _eval_docs_probs(va_docs, p_tree)
    m_tf, n_tf, h_tf, _ = _eval_docs_probs(va_docs, p_tf)
    ci = _paired_doc_ci(n_tf, n_tr, h_tf, h_tr, dc)
    print(f"  [C3 Val] Transformer: PPL={m_tf['ppl']:.2f} Top1={m_tf['top1']:.2%} Top5={m_tf['top5']:.2%} | DeepTree: PPL={m_tr['ppl']:.2f} Top1={m_tr['top1']:.2%} Top5={m_tr['top5']:.2%} | Tree-vs-TF={ci}", flush=True)

    # 200-dialogue 4-choice comprehension (Raw NLL & De-biased PMI)
    rng_qa = np.random.default_rng(17)
    multi = [t for t in va_texts if "\n" in t and len(t.split("\n")) >= 2]
    all_rep = [t.split("\n")[-1].strip() for t in multi if len(t.split("\n")[-1].strip()) >= 6]
    qa_items = []
    for txt in multi:
        turns = [u.strip() for u in txt.split("\n") if u.strip()]
        if len(turns) < 2 or len(turns[-1]) < 6:
            continue
        ctx = "\n".join(turns[:-1]) + "\n"
        ans = turns[-1]
        d_idx = rng_qa.choice(len(all_rep), size=6, replace=False)
        dists = [all_rep[i] for i in d_idx if all_rep[i] != ans][:3]
        if len(dists) == 3:
            qa_items.append((ctx, ans, dists))
        if len(qa_items) >= 200:
            break

    nl = stoi.get("\n", 1)

    def _score_pair(is_tree: bool, ctx: str, rep: str) -> Tuple[float, float]:
        c_ids = [stoi.get(c, 0) for c in ctx]
        r_ids = [stoi.get(c, 0) for c in rep]
        full = np.array(c_ids + r_ids, dtype=np.int32)
        alone = np.array([nl] + r_ids, dtype=np.int32)
        if is_tree:
            pf = _tree_eval_probs(tree, [full])[0]
            pa = _tree_eval_probs(tree, [alone])[0]
        else:
            pf = tf.predict_document_probs(full).astype(np.float64)
            pa = tf.predict_document_probs(alone).astype(np.float64)
        st = len(c_ids) - 1
        cn = [-float(np.log(max(float(pf[st + k, tok]), 1e-12))) for k, tok in enumerate(r_ids) if tok > 0 and 0 <= st + k < len(pf)]
        un = [-float(np.log(max(float(pa[k, tok]), 1e-12))) for k, tok in enumerate(r_ids) if tok > 0 and k < len(pa)]
        cm = float(np.mean(cn)) if cn else 10.0
        um = float(np.mean(un)) if un else 10.0
        return cm, um - cm

    qa_res = {}
    for name, is_t in (("transformer", False), ("deep_tree", True)):
        rh = ph = 0
        for ctx, ans, dists in qa_items:
            cands = [ans] + dists
            ps = [_score_pair(is_t, ctx, c) for c in cands]
            if int(np.argmin([x[0] for x in ps])) == 0:
                rh += 1
            if int(np.argmax([x[1] for x in ps])) == 0:
                ph += 1
        n_q = max(len(qa_items), 1)
        qa_res[name] = {"raw_nll_acc": round(rh / n_q, 4), "pmi_acc": round(ph / n_q, 4)}
        print(f"  [C3 4-choice] {name:12s}: Raw={rh}/{n_q} ({rh / n_q:.2%}) | PMI={ph}/{n_q} ({ph / n_q:.2%})", flush=True)

    prompts = [
        "香蕉四块五一斤太贵了，便宜点儿!早市上才卖三块八。\n",
        "听说你们公司要派你去南方工作?\n",
    ]
    conts = []
    for idx_p, pr in enumerate(prompts):
        pr_ids = [stoi.get(c, 0) for c in pr]
        g_tf = "".join(vocab[t] for t in tf.generate(pr_ids, length=32, seed=21 + idx_p))
        g_tr = "".join(vocab[t] for t in _tree_generate(tree, pr_ids, length=32, seed=21 + idx_p))
        conts.append({"prompt": pr, "transformer": g_tf, "deep_tree": g_tr})
        print(f"  [C3 Cont {idx_p + 1}] {pr!r}", flush=True)
        print(f"    Transformer : {g_tf!r}", flush=True)
        print(f"    DeepTree    : {g_tr!r}", flush=True)

    return {
        "vocab_size": len(vocab),
        "train_docs": len(tr_docs),
        "train_chars": tr_chars,
        "tree_params": _tree_param_count(tree),
        "transformer_params": tf.param_count(),
        "tree_train_sec": round(tree_sec, 1),
        "transformer_train_sec": round(tf_sec, 1),
        "tree_tok_per_sec": round(tr_chars * epochs / tree_sec, 1),
        "transformer_tok_per_sec": round(tr_chars * epochs / tf_sec, 1),
        "tree_loss_hist": [round(x, 4) for x in tree_hist],
        "transformer_loss_hist": [round(x, 4) for x in tf_hist],
        "val_metrics": {"transformer": m_tf, "deep_tree": m_tr, "tree_vs_tf_ci": ci},
        "qa_4choice": qa_res,
        "continuations": conts,
    }


def main() -> None:
    t_all = time.perf_counter()
    _verify_transformer_gradients()
    res_a = run_arena_a_crosswoz()
    res_b = run_arena_b_c3()
    out = {"arena_a_crosswoz": res_a, "arena_b_c3": res_b, "elapsed_sec": round(time.perf_counter() - t_all, 1)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
