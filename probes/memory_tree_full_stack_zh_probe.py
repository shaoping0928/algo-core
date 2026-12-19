"""End-to-end Full-Vocab Integrated System Probe on Real Chinese C3 Dialogues:

  RC (SymbolWorldModel, OpenCL GPU, vocab=2,672, 99.88% val coverage)
    + MemoryTreeQKV (3-level Section-Passage-Frame residual, 12-thread float32)
    + ContextFeatureModel (multi-order suffix + structural context)
    + ContextCopyHead (content-agnostic pointer-copy rules)
  wired cleanly inside ``ContextualSymbolModel``.

Zero-leakage split discipline:
  - ``train`` (4,885 docs): trains RC ``SymbolWorldModel`` & ``ContextFeatureModel``
  - ``discovery[:600]`` (600 docs): trains residual ``MemoryTreeQKV`` & ``ContextCopyHead``
  - ``discovery[600:]`` (214 docs): early-stopping, ``context_weight`` tuning, 2-fold copy validation
  - ``val`` (814 untouched docs / 53,318 chars): final blind evaluation:
      1. Full 2,672-vocab & 1,024-vocab aligned NLL / PPL / Top-1 / Top-5 + paired 95% CI
      2. 200-dialogue 4-choice C3 dialogue comprehension (same seed=17 set as scaled probe)
      3. Unedited 32-char open-loop continuations via ``ContextualSymbolModel.generate``
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REAL_ZH) not in sys.path:
    sys.path.insert(0, str(REAL_ZH))

from core.arch import build_symbol_world  # noqa: E402
from core.arch.context_copy import ContextCopyConfig, ContextCopyHead  # noqa: E402
from core.arch.context_features import ContextFeatureConfig  # noqa: E402
from core.arch.contextual_symbol import ContextualSymbolConfig, ContextualSymbolModel  # noqa: E402
from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig  # noqa: E402
from core.arch.verified_memory import VerifiedMemoryConfig  # noqa: E402
from residual_controls import paired  # noqa: E402
from train_docs import documents  # noqa: E402
import probes.wiki_zhihu_text_probe as wiki  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "memory_tree_full_stack_zh_probe.json"


def _encode(rows: Sequence[dict], stoi: Dict[str, int]) -> List[np.ndarray]:
    return [np.array([stoi.get(c, 0) for c in r["text"]], dtype=np.int32) for r in rows]


def _batch_rc_logits(model, docs: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Exact document-reset batched RC logits (identical to sequence_logits_hidden)."""
    out: List[np.ndarray] = [np.zeros((0, model.vocab_size), dtype=np.float32)] * len(docs)
    order = np.argsort([len(x) for x in docs])
    for start in range(0, len(order), 48):
        g = order[start : start + 48]
        width = len(docs[g[-1]]) - 1
        if width <= 0:
            continue
        a = np.zeros((len(g), width), dtype=np.int32)
        for i, j in enumerate(g):
            a[i, : len(docs[j]) - 1] = docs[j][:-1]
        mat = []
        state = None
        for t in range(0, width, 64):
            x, state = model._rollout_circuit_window_cpu(a[:, t : t + 64], state)
            y = model._batch_logits(x.reshape(-1, x.shape[-1]), return_hidden=False)
            mat.append(y.reshape(len(g), x.shape[1], -1))
        y_all = np.concatenate(mat, axis=1)
        for i, j in enumerate(g):
            out[j] = y_all[i, : len(docs[j]) - 1].copy()
    return out


def _eval_docs_probs(
    docs: Sequence[np.ndarray],
    doc_probs: Sequence[np.ndarray],
    subset_set: set[int] | None = None,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    all_nll: List[np.ndarray] = []
    all_hit: List[np.ndarray] = []
    tot_nll = 0.0
    tot_top1 = 0
    tot_top5 = 0
    tot_n = 0
    sub_nll = 0.0
    sub_top1 = 0
    sub_n = 0
    for a, p in zip(docs, doc_probs):
        y = a[1:]
        valid = y > 0
        if not np.any(valid):
            continue
        pv = p[valid].astype(np.float64)
        yv = y[valid]
        rows = np.arange(len(yv))
        pt = np.maximum(pv[rows, yv], 1e-12)
        nlls = -np.log(pt)
        hits = (pv.argmax(axis=1) == yv).astype(np.float64)
        top5 = np.argpartition(-pv, min(5, pv.shape[1]) - 1, axis=1)[:, : min(5, pv.shape[1])]
        tot_nll += float(nlls.sum())
        tot_top1 += int(hits.sum())
        tot_top5 += int(np.any(top5 == yv[:, None], axis=1).sum())
        tot_n += len(yv)
        all_nll.append(nlls)
        all_hit.append(hits)
        if subset_set is not None:
            smask = np.array([int(t) in subset_set for t in yv], dtype=bool)
            if np.any(smask):
                sub_nll += float(nlls[smask].sum())
                sub_top1 += int(hits[smask].sum())
                sub_n += int(smask.sum())
    mean_nll = tot_nll / max(tot_n, 1)
    metrics = {
        "tokens": tot_n,
        "nll": round(mean_nll, 5),
        "ppl": round(float(np.exp(mean_nll)), 2),
        "top1": round(tot_top1 / max(tot_n, 1), 5),
        "top5": round(tot_top5 / max(tot_n, 1), 5),
    }
    if subset_set is not None and sub_n > 0:
        sn = sub_nll / sub_n
        metrics["on_1k_nll"] = round(sn, 5)
        metrics["on_1k_ppl"] = round(float(np.exp(sn)), 2)
        metrics["on_1k_top1"] = round(sub_top1 / sub_n, 5)
    return metrics, np.concatenate(all_nll), np.concatenate(all_hit)


def _score_reply_nll(
    wrapper: ContextualSymbolModel,
    ctx_str: str,
    reply_str: str,
    stoi: Dict[str, int],
    *,
    use_context: bool,
    use_memory_tree: bool,
    use_copy_head: bool,
) -> float:
    ctx_ids = [stoi.get(c, 0) for c in ctx_str]
    rep_ids = [stoi.get(c, 0) for c in reply_str]
    full = np.array(ctx_ids + rep_ids, dtype=np.int32)
    probs = wrapper.predict_stream(
        full,
        use_context=use_context,
        use_memory=False,
        use_memory_tree=use_memory_tree,
        use_copy_head=use_copy_head,
    )
    start = len(ctx_ids) - 1
    nlls = []
    for k, tok in enumerate(rep_ids):
        if tok > 0 and 0 <= start + k < len(probs):
            nlls.append(-float(np.log(max(float(probs[start + k, tok]), 1e-12))))
    return float(np.mean(nlls)) if nlls else 10.0


def main() -> None:
    t_all = time.perf_counter()
    rows = documents("c3")
    counts = Counter(c for r in rows["train"] for c in r["text"])
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common() if cnt >= 2]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    top1k_set = set(range(1, min(1024, len(vocab))))
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_docs = _encode(rows["train"], stoi)
    disc_docs = _encode(rows["discovery"], stoi)
    va_docs = _encode(rows["val"], stoi)
    disc_tr, disc_dev = disc_docs[:600], disc_docs[600:]

    val_tot = sum(len(a) - 1 for a in va_docs)
    val_known = sum(int(np.count_nonzero(a[1:])) for a in va_docs)
    print(
        f"Vocab={len(vocab)} (val coverage={val_known / max(val_tot, 1):.4%}) | "
        f"train={len(tr_docs)} docs, disc_tr={len(disc_tr)}, disc_dev={len(disc_dev)}, val={len(va_docs)}",
        flush=True,
    )

    # ---------------- Stage 1: Full-Vocab RC SymbolWorldModel (OpenCL GPU) ----------------
    print("\n=== Stage 1: Training Full-Vocab RC SymbolWorldModel (OpenCL GPU) ===", flush=True)
    t0 = time.perf_counter()
    rc = build_symbol_world(
        vocab, hidden_dim=128, batch_size=256, seed=7,
        propagation="conditional", use_gpu=True,
    )
    # Build 0-separated training stream so EdgeBank never creates cross-doc edges
    raw_len = sum(len(a) for a in tr_docs)
    tr_stream = np.zeros(raw_len + len(tr_docs), dtype=np.int32)
    off = 0
    for a in tr_docs:
        tr_stream[off : off + len(a)] = a
        off += len(a) + 1
    rc.fit_stream(tr_stream, epochs=3, stream_chunks=32, window_steps=64, log_every=800)
    rc_sec = time.perf_counter() - t0
    print(f"RC trained on {rc.backend} in {rc_sec:.1f}s (last_loss={rc.last_loss:.4f})", flush=True)

    # ---------------- Stage 2: ContextFeatureModel ----------------
    print("\n=== Stage 2: Fitting ContextFeatureModel & Caching Discovery/Val RC Logits ===", flush=True)
    t1 = time.perf_counter()
    wrapper = ContextualSymbolModel(
        rc,
        ContextualSymbolConfig(
            context=ContextFeatureConfig(
                orders=(2, 3, 4),
                boundary_ids=tuple(stoi[ch] for ch in ("\n", "。") if ch in stoi),
            ),
            memory=VerifiedMemoryConfig(weight=0.0),
            context_weight=0.30,
        ),
    )
    for a in tr_docs:
        wrapper.context_features.fit(a)

    disc_tr_logits = _batch_rc_logits(rc, disc_tr)
    disc_dev_logits = _batch_rc_logits(rc, disc_dev)
    va_logits = _batch_rc_logits(rc, va_docs)
    disc_tr_ctx = [wrapper.context_features.probabilities(a) for a in disc_tr]
    disc_dev_ctx = [wrapper.context_features.probabilities(a) for a in disc_dev]
    va_ctx = [wrapper.context_features.probabilities(a) for a in va_docs]
    print(f"Context & RC logits ready in {time.perf_counter() - t1:.1f}s", flush=True)

    # Tune context_weight strictly on disc_dev (no val leakage)
    dev_rc_probs = [wiki._softmax(l).astype(np.float32) for l in disc_dev_logits]
    best_cw, best_cw_nll = 0.0, float("inf")
    for cw in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        blended = [(1.0 - cw) * p + cw * c for p, c in zip(dev_rc_probs, disc_dev_ctx)]
        m, _, _ = _eval_docs_probs(disc_dev, blended)
        if m["nll"] < best_cw_nll:
            best_cw_nll = m["nll"]
            best_cw = cw
    wrapper.reconfigure(
        ContextualSymbolConfig(
            context=wrapper.config.context,
            memory=wrapper.config.memory,
            context_weight=best_cw,
        )
    )
    print(f"Tuned context_weight on disc_dev: {best_cw:.2f} (dev NLL={best_cw_nll:.4f})", flush=True)

    # ---------------- Stage 3: Residual 3-Level MemoryTreeQKV over Full-Vocab RC ----------------
    print("\n=== Stage 3: Training 3-Level Residual MemoryTreeQKV (12-thread float32) ===", flush=True)
    t2 = time.perf_counter()
    tree_cfg = MemoryTreeQKVConfig(
        dim=48, num_heads=4, num_hops=2, max_segment_len=24, chunk_size=24,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=False, symmetric_qk=True, enable_pointer=True,
        residual_zero_init=True, max_prior_passages=16, section_size=6,
        section_prior=0.5, dtype="float32", lr=0.003, weight_decay=2e-3, seed=7,
    )
    tree = MemoryTreeQKV(len(vocab), config=tree_cfg)
    tree.params["b_ptr_gate"][0] = np.float32(-3.0)

    best_dev_tree = float("inf")
    best_params = None
    best_ep = 0
    for ep in range(1, 9):
        tree.fit_documents(
            disc_tr, base_logits_list=disc_tr_logits, epochs=1,
            docs_per_step=16, num_workers=12, seed=7 + ep * 19,
        )
        dev_tp = []
        for a, bl in zip(disc_dev, disc_dev_logits):
            bp = wiki._softmax(bl).astype(np.float64)
            tp, qp = tree.predict_document_probs(a, base_logits=bl)
            if len(qp) > 0:
                bp[qp] = tp
            dev_tp.append(bp)
        m_dev, _, _ = _eval_docs_probs(disc_dev, dev_tp)
        print(f"  tree ep={ep} dev_nll={m_dev['nll']:.5f} top1={m_dev['top1']:.4%}", flush=True)
        if m_dev["nll"] < best_dev_tree - 1e-5:
            best_dev_tree = m_dev["nll"]
            best_params = {k: v.copy() for k, v in tree.params.items()}
            best_ep = ep
        elif ep >= best_ep + 2:
            break
    if best_params is not None:
        tree.params = best_params
    tree_sec = time.perf_counter() - t2
    wrapper.memory_tree = tree
    print(f"Residual MemoryTreeQKV selected ep={best_ep} in {tree_sec:.1f}s", flush=True)

    # Re-tune context_weight on disc_dev AFTER adding residual tree (still zero val touch)
    dev_tree_probs = []
    for a, bl in zip(disc_dev, disc_dev_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        dev_tree_probs.append(bp)
    best_cw_full, best_cw_full_nll = best_cw, float("inf")
    for cw in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        blended = [(1.0 - cw) * p + cw * c for p, c in zip(dev_tree_probs, disc_dev_ctx)]
        m, _, _ = _eval_docs_probs(disc_dev, blended)
        if m["nll"] < best_cw_full_nll:
            best_cw_full_nll = m["nll"]
            best_cw_full = cw
    print(f"Tuned full context_weight on disc_dev: {best_cw_full:.2f} (dev NLL={best_cw_full_nll:.4f})", flush=True)

    # ---------------- Stage 4: ContextCopyHead (zero val touch, 2-fold on disc_dev) ----------------
    print("\n=== Stage 4: Fitting & Validating ContextCopyHead ===", flush=True)
    t3 = time.perf_counter()

    def _fit_copy(tr_p_list: List[np.ndarray], dev_p_list: List[np.ndarray]) -> ContextCopyHead:
        tr_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in disc_tr])
        dev_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in disc_dev])
        tr_p = np.vstack(tr_p_list).astype(np.float32)
        dev_p = np.vstack(dev_p_list).astype(np.float32)
        head = ContextCopyHead(
            vocab,
            ContextCopyConfig(
                suffix_orders=(1, 2, 3, 4), max_window=256,
                include_anchor_copy=False,  # fast & doc-local pure suffix pointer
            ),
        )
        # Fit strictly with per-document pointers (never matching across doc boundary)
        import core.arch.context_copy as cp_mod
        from unittest.mock import patch

        doc_map = {tr_s.tobytes(): disc_tr, dev_s.tobytes(): disc_dev}
        orig_ptr = cp_mod.PointerCopyRule.pointers_and_contexts

        def _doc_ptrs(rule, stream, profiler=None):
            dlist = doc_map.get(np.asarray(stream, dtype=np.int32).tobytes())
            if dlist is None:
                return orig_ptr(rule, stream, profiler)
            parts = [orig_ptr(rule, d, profiler) for d in dlist]
            return tuple(np.concatenate(x) for x in zip(*parts))

        with patch.object(cp_mod.PointerCopyRule, "pointers_and_contexts", _doc_ptrs):
            head.fit_and_validate(tr_s, tr_p, [(dev_s, dev_p)], validation_folds=2, from_logits=False)
        head.freeze()
        return head

    tr_rc_ctx = [(1.0 - best_cw) * wiki._softmax(bl) + best_cw * c for bl, c in zip(disc_tr_logits, disc_tr_ctx)]
    dev_rc_ctx = [(1.0 - best_cw) * p + best_cw * c for p, c in zip(dev_rc_probs, disc_dev_ctx)]
    copy_no_tree = _fit_copy(tr_rc_ctx, dev_rc_ctx)

    tr_tree_p = []
    for a, bl in zip(disc_tr, disc_tr_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        tr_tree_p.append(bp)
    tr_full_ctx = [(1.0 - best_cw_full) * p + best_cw_full * c for p, c in zip(tr_tree_p, disc_tr_ctx)]
    dev_full_ctx = [(1.0 - best_cw_full) * p + best_cw_full * c for p, c in zip(dev_tree_probs, disc_dev_ctx)]
    copy_full = _fit_copy(tr_full_ctx, dev_full_ctx)

    wrapper.reconfigure(
        ContextualSymbolConfig(
            context=wrapper.config.context,
            memory=wrapper.config.memory,
            context_weight=best_cw_full,
        )
    )
    wrapper.copy_head = copy_full
    print(
        f"Copy rules active: no_tree={[r.rule_id for r in copy_no_tree.active_rules]} | "
        f"full={[r.rule_id for r in copy_full.active_rules]} ({time.perf_counter() - t3:.1f}s)",
        flush=True,
    )

    # ---------------- Stage 5: Blind Val Evaluation (814 untouched docs) ----------------
    print("\n=== Stage 5: Blind Held-Out Evaluation on 814 Untouched C3 Val Dialogues ===", flush=True)
    va_rc_p = [wiki._softmax(bl).astype(np.float64) for bl in va_logits]
    va_rc_ctx_p = [(1.0 - best_cw) * p + best_cw * c for p, c in zip(va_rc_p, va_ctx)]
    va_rc_ctx_copy_p = [
        copy_no_tree.apply_stream_probs(a, p).astype(np.float64)
        for a, p in zip(va_docs, va_rc_ctx_p)
    ]

    va_tree_p = []
    for a, bl in zip(va_docs, va_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        va_tree_p.append(bp)
    va_full_ctx_p = [(1.0 - best_cw_full) * p + best_cw_full * c for p, c in zip(va_tree_p, va_ctx)]
    va_full_p = [
        copy_full.apply_stream_probs(a, p).astype(np.float64)
        for a, p in zip(va_docs, va_full_ctx_p)
    ]

    # Sanity check: wrapper.predict_stream matches va_full_p on doc 0!
    check_p = wrapper.predict_stream(va_docs[0])
    max_diff = float(np.max(np.abs(check_p - va_full_p[0])))
    assert max_diff < 1e-4, f"wrapper.predict_stream mismatch: {max_diff}"

    stages = [
        ("rc_2672", va_rc_p),
        ("rc_plus_tree", va_tree_p),
        ("rc_plus_ctx", va_rc_ctx_p),
        ("rc_plus_ctx_copy", va_rc_ctx_copy_p),
        ("full_rc_tree_ctx_copy", va_full_p),
    ]
    val_summary: Dict[str, dict] = {}
    stage_nlls: Dict[str, np.ndarray] = {}
    stage_hits: Dict[str, np.ndarray] = {}
    for name, plist in stages:
        m, n_arr, h_arr = _eval_docs_probs(va_docs, plist, subset_set=top1k_set)
        val_summary[name] = m
        stage_nlls[name] = n_arr
        stage_hits[name] = h_arr
        print(
            f"  {name:22s}: full NLL={m['nll']:.5f} PPL={m['ppl']:6.2f} Top1={m['top1']:.2%} Top5={m['top5']:.2%} | "
            f"1k-sub NLL={m['on_1k_nll']:.5f} PPL={m['on_1k_ppl']:6.2f} Top1={m['on_1k_top1']:.2%}",
            flush=True,
        )

    # Paired bootstrap CI (doc-level) for Full vs RC+Ctx+Copy and RC+Tree vs RC
    doc_lens = [int(np.count_nonzero(a[1:])) for a in va_docs]
    def _paired_ci(base_name: str, new_name: str) -> dict:
        # Build flat dummy pack-like arrays via residual_controls.paired
        # paired(base_p, new_p, targets, doc_lens) expects probs — compute exact doc-grouped bootstrap directly!
        rng_b = np.random.default_rng(123)
        b_nll, n_nll = stage_nlls[base_name], stage_nlls[new_name]
        b_hit, n_hit = stage_hits[base_name], stage_hits[new_name]
        doc_dnll = np.zeros(len(doc_lens), dtype=np.float64)
        doc_dhit = np.zeros(len(doc_lens), dtype=np.float64)
        doc_cnt = np.array(doc_lens, dtype=np.float64)
        c0 = 0
        for i, L in enumerate(doc_lens):
            if L > 0:
                doc_dnll[i] = float((b_nll[c0 : c0 + L] - n_nll[c0 : c0 + L]).sum())
                doc_dhit[i] = float((n_hit[c0 : c0 + L] - b_hit[c0 : c0 + L]).sum())
            c0 += L
        tot = float(doc_cnt.sum())
        gain = float(doc_dnll.sum() / tot)
        net_hits = int(round(doc_dhit.sum()))
        top1_diff = float(doc_dhit.sum() / tot)
        boots_nll = []
        boots_top1 = []
        for _ in range(1000):
            idx = rng_b.integers(0, len(doc_lens), size=len(doc_lens))
            w = float(doc_cnt[idx].sum())
            boots_nll.append(float(doc_dnll[idx].sum() / w))
            boots_top1.append(float(doc_dhit[idx].sum() / w))
        return {
            "nll_gain": round(gain, 5),
            "nll_ci95": [round(float(np.percentile(boots_nll, 2.5)), 5), round(float(np.percentile(boots_nll, 97.5)), 5)],
            "net_hits": net_hits,
            "top1_gain": round(top1_diff, 5),
            "top1_ci95": [round(float(np.percentile(boots_top1, 2.5)), 5), round(float(np.percentile(boots_top1, 97.5)), 5)],
        }

    ci_tree_vs_rc = _paired_ci("rc_2672", "rc_plus_tree")
    ci_full_vs_stack = _paired_ci("rc_plus_ctx_copy", "full_rc_tree_ctx_copy")
    ci_full_vs_rc = _paired_ci("rc_2672", "full_rc_tree_ctx_copy")
    print(f"  Paired CI (RC+Tree vs RC):           {ci_tree_vs_rc}", flush=True)
    print(f"  Paired CI (Full vs RC+Ctx+Copy):     {ci_full_vs_stack}", flush=True)
    print(f"  Paired CI (Full vs RC alone):        {ci_full_vs_rc}", flush=True)

    # ---------------- Stage 6: 200-Dialogue 4-Choice C3 Comprehension ----------------
    print("\n=== Stage 6: 200-Dialogue Real Chinese 4-Choice Dialogue Comprehension ===", flush=True)
    # Single-dialogue short-sequence scoring avoids per-call OpenCL buffer setup overhead
    rc.gpu = None
    rng_qa = np.random.default_rng(17)
    multi = [r["text"] for r in rows["val"] if "\n" in r["text"] and len(r["text"].split("\n")) >= 2]
    all_replies = [t.split("\n")[-1].strip() for t in multi if len(t.split("\n")[-1].strip()) >= 6]
    qa_items = []
    for txt in multi:
        turns = [u.strip() for u in txt.split("\n") if u.strip()]
        if len(turns) < 2 or len(turns[-1]) < 6:
            continue
        ctx = "\n".join(turns[:-1]) + "\n"
        ans = turns[-1]
        d_idx = rng_qa.choice(len(all_replies), size=6, replace=False)
        dists = [all_replies[i] for i in d_idx if all_replies[i] != ans][:3]
        if len(dists) == 3:
            qa_items.append((ctx, ans, dists))
        if len(qa_items) >= 200:
            break

    qa_arms = [
        ("rc_2672", False, False, False),
        ("rc_plus_tree", False, True, False),
        ("rc_plus_ctx_copy", True, False, True),
        ("full_rc_tree_ctx_copy", True, True, True),
    ]
    qa_scores: Dict[str, float] = {}
    qa_samples = []
    for arm_name, u_ctx, u_tree, u_copy in qa_arms:
        # Use matching copy_head and context_weight for no-tree vs full
        if u_tree:
            wrapper.copy_head = copy_full
            wrapper.reconfigure(ContextualSymbolConfig(
                context=wrapper.config.context, memory=wrapper.config.memory, context_weight=best_cw_full,
            ))
        else:
            wrapper.copy_head = copy_no_tree
            wrapper.reconfigure(ContextualSymbolConfig(
                context=wrapper.config.context, memory=wrapper.config.memory, context_weight=best_cw,
            ))
        hits = 0
        for idx, (ctx, ans, dists) in enumerate(qa_items):
            cands = [ans] + dists
            scs = [
                _score_reply_nll(
                    wrapper, ctx, c, stoi,
                    use_context=u_ctx, use_memory_tree=u_tree, use_copy_head=u_copy,
                )
                for c in cands
            ]
            pick = int(np.argmin(scs))
            if pick == 0:
                hits += 1
            if arm_name == "full_rc_tree_ctx_copy" and idx < 4:
                qa_samples.append({
                    "context": ctx,
                    "true_reply": ans,
                    "full_picked": cands[pick],
                    "full_correct": bool(pick == 0),
                })
        acc = hits / max(len(qa_items), 1)
        qa_scores[arm_name] = round(acc, 4)
        print(f"  4-choice {arm_name:22s}: {hits}/{len(qa_items)} = {acc:.2%}", flush=True)

    # Restore full integrated wrapper
    wrapper.copy_head = copy_full
    wrapper.reconfigure(ContextualSymbolConfig(
        context=wrapper.config.context, memory=wrapper.config.memory, context_weight=best_cw_full,
    ))

    # ---------------- Stage 7: Unedited Open-Loop Continuations via ContextualSymbolModel.generate ----------------
    print("\n=== Stage 7: Unedited 32-Char Open-Loop Continuations (Full Integrated System) ===", flush=True)
    prompts = [
        ("香蕉四块五一斤太贵了，便宜点儿!早市上才卖三块八。\n", "大姐，这还贵呀?您去大商场还有超市看看，都卖七八块呢。"),
        ("这些字写得真好，是谁写的?\n除了小丽还会有", "谁?咱们班再也找不出第二个人能写得这么好了。"),
        ("听说你们公司要派你去南方工作?\n", "是呀，虽说那边环境好，待遇也不错，可我还是觉得在家里最好。"),
    ]
    conts = []
    for idx, (pr, truth) in enumerate(prompts):
        pr_ids = [stoi.get(c, 0) for c in pr]
        gen_full_ids = wrapper.generate(
            pr_ids, length=32, temperature=0.7, top_k=24, rep_penalty=1.25,
            seed=7 + idx, use_context=True, use_memory=False,
            use_memory_tree=True, use_copy_head=True,
        )
        gen_notree_ids = wrapper.generate(
            pr_ids, length=32, temperature=0.7, top_k=24, rep_penalty=1.25,
            seed=7 + idx, use_context=True, use_memory=False,
            use_memory_tree=False, use_copy_head=True,
        )
        gen_full = "".join(vocab[t] for t in gen_full_ids)
        gen_notree = "".join(vocab[t] for t in gen_notree_ids)
        conts.append({
            "prompt": pr,
            "truth": truth,
            "rc_ctx_copy": gen_notree,
            "full_rc_tree_ctx_copy": gen_full,
        })
        print(f"  [Prompt {idx + 1}] {pr!r}", flush=True)
        print(f"    Truth          : {truth!r}", flush=True)
        print(f"    RC+Ctx+Copy    : {gen_notree!r}", flush=True)
        print(f"    Full (+Tree)   : {gen_full!r}", flush=True)

    result = {
        "vocab_size": len(vocab),
        "val_coverage": round(val_known / max(val_tot, 1), 5),
        "rc_backend": rc.backend,
        "rc_train_sec": round(rc_sec, 1),
        "tree_train_sec": round(tree_sec, 1),
        "best_tree_epoch": best_ep,
        "context_weight_no_tree": best_cw,
        "context_weight_full": best_cw_full,
        "copy_rules_no_tree": [r.rule_id for r in copy_no_tree.active_rules],
        "copy_rules_full": [r.rule_id for r in copy_full.active_rules],
        "val_metrics": val_summary,
        "paired_ci": {
            "rc_plus_tree_vs_rc": ci_tree_vs_rc,
            "full_vs_rc_ctx_copy": ci_full_vs_stack,
            "full_vs_rc": ci_full_vs_rc,
        },
        "dialogue_4choice_qa": {
            "n_dialogues": len(qa_items),
            "chance": 0.25,
            "scores": qa_scores,
            "samples": qa_samples,
        },
        "continuations": conts,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
