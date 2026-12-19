"""Large-Scale Low-Entropy Real Chinese Full-Stack Probe on CrossWOZ (2.26M chars):

  RC (SymbolWorldModel, OpenCL GPU, per-document zero-reset, hidden_dim=192, full vocab)
    + MemoryTreeQKV (3-level Section-Passage-Frame residual, dim=64, 4 heads, 3 hops, 12-thread float32)
    + ContextFeatureModel (orders 2,3,4 fitted on all 5,012 train dialogues)
    + ContextCopyHead (suffix_orders 1..4, max_window=512 covering full 450-char dialogues)
  wired cleanly inside ``ContextualSymbolModel``.

Strict zero-leakage splits (official CrossWOZ train / dev / test):
  - ``crosswoz_train`` (5,012 docs / 2.26M chars): trains RC & ContextFeatureModel
  - ``crosswoz_dev[:350]`` (350 docs / ~158k chars): trains residual MemoryTreeQKV & ContextCopyHead
  - ``crosswoz_dev[350:]`` (150 docs / ~68k chars): early-stopping, context_weight tuning, 2-fold copy validation
  - ``crosswoz_test`` (500 untouched docs / 226k chars): 4-dimensional blind evaluation:
      1. Full ablation NLL / PPL / Top-1 / Top-5 + doc-level paired 95% bootstrap CI
      2. Task-agnostic Long-Range In-Context Entity Recall slice (3-gram spans repeated >=25 chars earlier)
      3. 200-dialogue 4-choice Reply Comprehension under BOTH Raw NLL AND De-biased PMI
      4. Unedited 48-char multi-turn open-loop continuations via ``ContextualSymbolModel.generate``
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Dict, List, Sequence, Tuple
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import build_symbol_world  # noqa: E402
import core.arch.context_copy as cp_mod  # noqa: E402
from core.arch.context_copy import ContextCopyConfig, ContextCopyHead  # noqa: E402
from core.arch.context_features import ContextFeatureConfig  # noqa: E402
from core.arch.contextual_symbol import ContextualSymbolConfig, ContextualSymbolModel  # noqa: E402
from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig  # noqa: E402
from core.arch.verified_memory import VerifiedMemoryConfig  # noqa: E402
import probes.wiki_zhihu_text_probe as wiki  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "crosswoz_full_stack_scale_probe.json"
RC_CACHE = ROOT / "results" / "structured_text" / "crosswoz_full_rc_192.pkl"


def _load_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _encode(rows: Sequence[dict], stoi: Dict[str, int]) -> List[np.ndarray]:
    return [np.array([stoi.get(c, 0) for c in r["text"]], dtype=np.int32) for r in rows]


def _batch_rc_logits(model, docs: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Exact per-document zero-reset batched RC logits."""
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


def _long_range_repeat_mask(doc: np.ndarray, *, ngram: int = 3, min_dist: int = 25) -> np.ndarray:
    """Task-agnostic mask for target positions t whose (ngram)-gram ending at t+1
    already occurred at least ``min_dist`` tokens earlier in the SAME document.
    Captures repeated entity names, prices, addresses, and phrases with zero hardcoding.
    """
    n = len(doc) - 1
    mask = np.zeros(n, dtype=bool)
    if n <= min_dist + ngram:
        return mask
    toks = doc.tolist()
    seen_first: Dict[Tuple[int, ...], int] = {}
    for t in range(ngram - 1, len(toks)):
        key = tuple(toks[t - ngram + 1 : t + 1])
        if 0 in key:
            continue
        first_pos = seen_first.get(key)
        if first_pos is None:
            seen_first[key] = t
        elif (t - first_pos) >= min_dist:
            # Target position predicting toks[t] is index t - 1 in probs
            mask[t - 1] = True
    return mask


def _eval_docs_probs(
    docs: Sequence[np.ndarray],
    doc_probs: Sequence[np.ndarray],
    slice_masks: Sequence[np.ndarray] | None = None,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, List[int]]:
    all_nll: List[np.ndarray] = []
    all_hit: List[np.ndarray] = []
    doc_counts: List[int] = []
    tot_nll = 0.0
    tot_top1 = 0
    tot_top5 = 0
    tot_n = 0
    for idx, (a, p) in enumerate(zip(docs, doc_probs)):
        y = a[1:]
        valid = y > 0
        if slice_masks is not None:
            valid = valid & slice_masks[idx]
        if not np.any(valid):
            doc_counts.append(0)
            continue
        pv = p[valid].astype(np.float64)
        yv = y[valid]
        rows = np.arange(len(yv))
        pt = np.maximum(pv[rows, yv], 1e-12)
        nlls = -np.log(pt)
        hits = (pv.argmax(axis=1) == yv).astype(np.float64)
        k5 = min(5, pv.shape[1])
        top5 = np.argpartition(-pv, k5 - 1, axis=1)[:, :k5]
        tot_nll += float(nlls.sum())
        tot_top1 += int(hits.sum())
        tot_top5 += int(np.any(top5 == yv[:, None], axis=1).sum())
        tot_n += len(yv)
        doc_counts.append(len(yv))
        all_nll.append(nlls)
        all_hit.append(hits)
    mean_nll = tot_nll / max(tot_n, 1)
    metrics = {
        "tokens": tot_n,
        "nll": round(mean_nll, 5),
        "ppl": round(float(np.exp(mean_nll)), 2),
        "top1": round(tot_top1 / max(tot_n, 1), 5),
        "top5": round(tot_top5 / max(tot_n, 1), 5),
    }
    return (
        metrics,
        np.concatenate(all_nll) if all_nll else np.zeros(0, dtype=np.float64),
        np.concatenate(all_hit) if all_hit else np.zeros(0, dtype=np.float64),
        doc_counts,
    )


def _paired_doc_ci(
    b_nll: np.ndarray, n_nll: np.ndarray,
    b_hit: np.ndarray, n_hit: np.ndarray,
    doc_counts: Sequence[int],
) -> Dict[str, object]:
    rng_b = np.random.default_rng(123)
    n_d = len(doc_counts)
    doc_dnll = np.zeros(n_d, dtype=np.float64)
    doc_dhit = np.zeros(n_d, dtype=np.float64)
    doc_cnt = np.array(doc_counts, dtype=np.float64)
    c0 = 0
    for i, L in enumerate(doc_counts):
        if L > 0:
            doc_dnll[i] = float((b_nll[c0 : c0 + L] - n_nll[c0 : c0 + L]).sum())
            doc_dhit[i] = float((n_hit[c0 : c0 + L] - b_hit[c0 : c0 + L]).sum())
        c0 += L
    tot = max(float(doc_cnt.sum()), 1.0)
    gain = float(doc_dnll.sum() / tot)
    net_hits = int(round(doc_dhit.sum()))
    top1_diff = float(doc_dhit.sum() / tot)
    boots_nll = []
    boots_top1 = []
    for _ in range(1000):
        idx = rng_b.integers(0, n_d, size=n_d)
        w = max(float(doc_cnt[idx].sum()), 1.0)
        boots_nll.append(float(doc_dnll[idx].sum() / w))
        boots_top1.append(float(doc_dhit[idx].sum() / w))
    return {
        "nll_gain": round(gain, 5),
        "nll_ci95": [round(float(np.percentile(boots_nll, 2.5)), 5), round(float(np.percentile(boots_nll, 97.5)), 5)],
        "net_hits": net_hits,
        "top1_gain": round(top1_diff, 5),
        "top1_ci95": [round(float(np.percentile(boots_top1, 2.5)), 5), round(float(np.percentile(boots_top1, 97.5)), 5)],
    }


def _score_reply_nll_and_pmi(
    wrapper: ContextualSymbolModel,
    ctx_str: str,
    reply_str: str,
    stoi: Dict[str, int],
    *,
    use_context: bool,
    use_memory_tree: bool,
    use_copy_head: bool,
) -> Tuple[float, float]:
    """Return (conditional_nll, pmi_score = unconditional_nll - conditional_nll)."""
    ctx_ids = [stoi.get(c, 0) for c in ctx_str]
    rep_ids = [stoi.get(c, 0) for c in reply_str]
    full = np.array(ctx_ids + rep_ids, dtype=np.int32)
    probs_cond = wrapper.predict_stream(
        full,
        use_context=use_context,
        use_memory=False,
        use_memory_tree=use_memory_tree,
        use_copy_head=use_copy_head,
    )
    start = len(ctx_ids) - 1
    cond_nlls = []
    for k, tok in enumerate(rep_ids):
        if tok > 0 and 0 <= start + k < len(probs_cond):
            cond_nlls.append(-float(np.log(max(float(probs_cond[start + k, tok]), 1e-12))))
    cond_mean = float(np.mean(cond_nlls)) if cond_nlls else 10.0

    # Unconditional prior of reply alone (starting from newline boundary)
    nl = stoi.get("\n", 1)
    alone = np.array([nl] + rep_ids, dtype=np.int32)
    probs_uncond = wrapper.predict_stream(
        alone,
        use_context=use_context,
        use_memory=False,
        use_memory_tree=use_memory_tree,
        use_copy_head=use_copy_head,
    )
    uncond_nlls = []
    for k, tok in enumerate(rep_ids):
        if tok > 0 and k < len(probs_uncond):
            uncond_nlls.append(-float(np.log(max(float(probs_uncond[k, tok]), 1e-12))))
    uncond_mean = float(np.mean(uncond_nlls)) if uncond_nlls else 10.0
    return cond_mean, (uncond_mean - cond_mean)


def main() -> None:
    t_all = time.perf_counter()
    tr_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    dev_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_dev.jsonl")
    te_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")

    counts = Counter(c for r in tr_rows for c in r["text"])
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common() if cnt >= 2]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_docs = _encode(tr_rows, stoi)
    dev_docs = _encode(dev_rows, stoi)
    te_docs = _encode(te_rows, stoi)
    disc_tr, disc_dev = dev_docs[:350], dev_docs[350:]

    te_tot = sum(len(a) - 1 for a in te_docs)
    te_known = sum(int(np.count_nonzero(a[1:])) for a in te_docs)
    tr_chars = sum(len(a) for a in tr_docs)
    print(
        f"CrossWOZ Scale | vocab={len(vocab)} (test coverage={te_known / max(te_tot, 1):.4%}) | "
        f"train={len(tr_docs)} docs ({tr_chars:,} chars) | "
        f"dev_tr={len(disc_tr)}, dev_es={len(disc_dev)} | test={len(te_docs)} docs ({te_tot:,} targets)",
        flush=True,
    )

    # ---------------- Stage 1: Full-Vocab RC SymbolWorldModel (OpenCL GPU, exact per-doc reset) ----------------
    print("\n=== Stage 1: Full-Vocab RC SymbolWorldModel (OpenCL GPU, hidden_dim=192, per-doc reset) ===", flush=True)
    t0 = time.perf_counter()
    if RC_CACHE.is_file():
        with RC_CACHE.open("rb") as f:
            cached_vocab, rc = pickle.load(f)
        if cached_vocab == vocab:
            print(f"Loaded cached RC from {RC_CACHE}", flush=True)
        else:
            rc = None
    else:
        rc = None

    if rc is None:
        rc = build_symbol_world(
            vocab, hidden_dim=192, batch_size=512, seed=7,
            propagation="conditional", use_gpu=True,
        )
        rc.fit_documents(tr_docs, epochs=2, group_size=48, window_steps=64, log_every=1000)
        RC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with RC_CACHE.open("wb") as f:
            pickle.dump((vocab, rc), f, protocol=5)
        print(f"Saved RC checkpoint to {RC_CACHE}", flush=True)
    rc_sec = time.perf_counter() - t0
    print(f"Stage 1 done in {rc_sec:.1f}s (backend={rc.backend}, trained_tokens={rc.total_tokens_trained:,}, last_loss={rc.last_loss:.4f})", flush=True)

    # ---------------- Stage 2: ContextFeatureModel & RC Logits Cache ----------------
    print("\n=== Stage 2: ContextFeatureModel (2.26M chars) & Dev/Test RC Logits ===", flush=True)
    t1 = time.perf_counter()
    wrapper = ContextualSymbolModel(
        rc,
        ContextualSymbolConfig(
            context=ContextFeatureConfig(
                orders=(2, 3, 4),
                boundary_ids=tuple(stoi[ch] for ch in ("\n", "。") if ch in stoi),
            ),
            memory=VerifiedMemoryConfig(weight=0.0),
            context_weight=0.25,
        ),
    )
    for a in tr_docs:
        wrapper.context_features.fit(a)

    disc_tr_logits = _batch_rc_logits(rc, disc_tr)
    disc_dev_logits = _batch_rc_logits(rc, disc_dev)
    te_logits = _batch_rc_logits(rc, te_docs)
    disc_tr_ctx = [wrapper.context_features.probabilities(a) for a in disc_tr]
    disc_dev_ctx = [wrapper.context_features.probabilities(a) for a in disc_dev]
    te_ctx = [wrapper.context_features.probabilities(a) for a in te_docs]
    print(f"Context & RC logits cached in {time.perf_counter() - t1:.1f}s", flush=True)

    dev_rc_probs = [wiki._softmax(l).astype(np.float32) for l in disc_dev_logits]
    best_cw, best_cw_nll = 0.0, float("inf")
    for cw in (0.0, 0.10, 0.20, 0.25, 0.35, 0.45):
        blended = [(1.0 - cw) * p + cw * c for p, c in zip(dev_rc_probs, disc_dev_ctx)]
        m, _, _, _ = _eval_docs_probs(disc_dev, blended)
        if m["nll"] < best_cw_nll:
            best_cw_nll = m["nll"]
            best_cw = cw
    print(f"Tuned no-tree context_weight on dev_es: {best_cw:.2f} (dev_es NLL={best_cw_nll:.5f})", flush=True)

    # ---------------- Stage 3: 3-Level Residual MemoryTreeQKV (dim=64, 3 hops, 12-thread float32) ----------------
    print("\n=== Stage 3: Training 3-Level Residual MemoryTreeQKV (dim=64, 3 hops, section_size=6) ===", flush=True)
    t2 = time.perf_counter()
    tree_cfg = MemoryTreeQKVConfig(
        dim=64, num_heads=4, num_hops=3, max_segment_len=28, chunk_size=28,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=False, symmetric_qk=True, enable_pointer=True,
        residual_zero_init=True, max_prior_passages=24, section_size=6,
        section_prior=0.5, dtype="float32", lr=0.003, weight_decay=2e-3, seed=7,
    )
    tree = MemoryTreeQKV(len(vocab), config=tree_cfg)
    tree.params["b_ptr_gate"][0] = np.float32(-3.0)

    best_dev_tree = float("inf")
    best_params = None
    best_ep = 0
    for ep in range(1, 9):
        t_ep = time.perf_counter()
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
        m_dev, _, _, _ = _eval_docs_probs(disc_dev, dev_tp)
        print(
            f"  tree ep={ep} dev_es_nll={m_dev['nll']:.5f} ppl={m_dev['ppl']:.2f} "
            f"top1={m_dev['top1']:.2%} ({time.perf_counter() - t_ep:.1f}s)",
            flush=True,
        )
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

    dev_tree_probs = []
    for a, bl in zip(disc_dev, disc_dev_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        dev_tree_probs.append(bp)
    best_cw_full, best_cw_full_nll = best_cw, float("inf")
    for cw in (0.0, 0.10, 0.20, 0.25, 0.35, 0.45):
        blended = [(1.0 - cw) * p + cw * c for p, c in zip(dev_tree_probs, disc_dev_ctx)]
        m, _, _, _ = _eval_docs_probs(disc_dev, blended)
        if m["nll"] < best_cw_full_nll:
            best_cw_full_nll = m["nll"]
            best_cw_full = cw
    print(f"Tuned full context_weight on dev_es: {best_cw_full:.2f} (dev_es NLL={best_cw_full_nll:.5f})", flush=True)

    # ---------------- Stage 4: ContextCopyHead (max_window=512, zero test touch) ----------------
    print("\n=== Stage 4: Fitting & Validating ContextCopyHead (max_window=512) ===", flush=True)
    t3 = time.perf_counter()

    def _fit_copy(tr_p_list: List[np.ndarray], dev_p_list: List[np.ndarray]) -> ContextCopyHead:
        tr_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in disc_tr])
        dev_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in disc_dev])
        tr_p = np.vstack(tr_p_list).astype(np.float32)
        dev_p = np.vstack(dev_p_list).astype(np.float32)
        head = ContextCopyHead(
            vocab,
            ContextCopyConfig(
                suffix_orders=(1, 2, 3, 4), max_window=512,
                include_anchor_copy=False,
            ),
        )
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

    # ---------------- Stage 5: Blind Test on 500 Untouched CrossWOZ Test Dialogues (226k chars) ----------------
    print("\n=== Stage 5: Blind Test on 500 Untouched CrossWOZ Test Dialogues (226k chars) ===", flush=True)
    te_rc_p = [wiki._softmax(bl).astype(np.float64) for bl in te_logits]
    te_rc_ctx_p = [(1.0 - best_cw) * p + best_cw * c for p, c in zip(te_rc_p, te_ctx)]
    te_rc_ctx_copy_p = [
        copy_no_tree.apply_stream_probs(a, p).astype(np.float64)
        for a, p in zip(te_docs, te_rc_ctx_p)
    ]

    te_tree_p = []
    for a, bl in zip(te_docs, te_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        te_tree_p.append(bp)
    te_full_ctx_p = [(1.0 - best_cw_full) * p + best_cw_full * c for p, c in zip(te_tree_p, te_ctx)]
    te_full_p = [
        copy_full.apply_stream_probs(a, p).astype(np.float64)
        for a, p in zip(te_docs, te_full_ctx_p)
    ]

    # Exact consistency check with ContextualSymbolModel.predict_stream
    check_p = wrapper.predict_stream(te_docs[0])
    assert float(np.max(np.abs(check_p - te_full_p[0]))) < 1e-4

    repeat_masks = [_long_range_repeat_mask(a, ngram=3, min_dist=25) for a in te_docs]
    non_repeat_masks = [~m for m in repeat_masks]
    n_rep_toks = sum(int(m.sum()) for m in repeat_masks)
    print(f"Long-Range In-Context Repeat Slice (3-gram dist>=25): {n_rep_toks:,} tokens ({n_rep_toks / max(te_known, 1):.1%} of test)", flush=True)

    stages = [
        ("rc_base", te_rc_p),
        ("rc_plus_tree", te_tree_p),
        ("rc_plus_ctx", te_rc_ctx_p),
        ("rc_plus_ctx_copy", te_rc_ctx_copy_p),
        ("full_rc_tree_ctx_copy", te_full_p),
    ]
    test_all_summary: Dict[str, dict] = {}
    test_rep_summary: Dict[str, dict] = {}
    test_nonrep_summary: Dict[str, dict] = {}
    all_nlls: Dict[str, np.ndarray] = {}
    all_hits: Dict[str, np.ndarray] = {}
    rep_nlls: Dict[str, np.ndarray] = {}
    rep_hits: Dict[str, np.ndarray] = {}
    all_dcnts: List[int] = []
    rep_dcnts: List[int] = []

    for name, plist in stages:
        m_all, na, ha, dca = _eval_docs_probs(te_docs, plist)
        m_rep, nr, hr, dcr = _eval_docs_probs(te_docs, plist, slice_masks=repeat_masks)
        m_non, _, _, _ = _eval_docs_probs(te_docs, plist, slice_masks=non_repeat_masks)
        test_all_summary[name] = m_all
        test_rep_summary[name] = m_rep
        test_nonrep_summary[name] = m_non
        all_nlls[name], all_hits[name], all_dcnts = na, ha, dca
        rep_nlls[name], rep_hits[name], rep_dcnts = nr, hr, dcr
        print(
            f"  {name:22s}: ALL NLL={m_all['nll']:.5f} PPL={m_all['ppl']:5.2f} Top1={m_all['top1']:.2%} Top5={m_all['top5']:.2%} | "
            f"LONG-RECALL NLL={m_rep['nll']:.5f} PPL={m_rep['ppl']:5.2f} Top1={m_rep['top1']:.2%}",
            flush=True,
        )

    ci_all = {
        "rc_plus_tree_vs_rc": _paired_doc_ci(all_nlls["rc_base"], all_nlls["rc_plus_tree"], all_hits["rc_base"], all_hits["rc_plus_tree"], all_dcnts),
        "full_vs_rc_ctx_copy": _paired_doc_ci(all_nlls["rc_plus_ctx_copy"], all_nlls["full_rc_tree_ctx_copy"], all_hits["rc_plus_ctx_copy"], all_hits["full_rc_tree_ctx_copy"], all_dcnts),
        "full_vs_rc": _paired_doc_ci(all_nlls["rc_base"], all_nlls["full_rc_tree_ctx_copy"], all_hits["rc_base"], all_hits["full_rc_tree_ctx_copy"], all_dcnts),
    }
    ci_rep = {
        "rc_plus_tree_vs_rc": _paired_doc_ci(rep_nlls["rc_base"], rep_nlls["rc_plus_tree"], rep_hits["rc_base"], rep_hits["rc_plus_tree"], rep_dcnts),
        "full_vs_rc_ctx_copy": _paired_doc_ci(rep_nlls["rc_plus_ctx_copy"], rep_nlls["full_rc_tree_ctx_copy"], rep_hits["rc_plus_ctx_copy"], rep_hits["full_rc_tree_ctx_copy"], rep_dcnts),
        "full_vs_rc": _paired_doc_ci(rep_nlls["rc_base"], rep_nlls["full_rc_tree_ctx_copy"], rep_hits["rc_base"], rep_hits["full_rc_tree_ctx_copy"], rep_dcnts),
    }
    print(f"  Paired CI ALL         (Full vs RC+Ctx+Copy): {ci_all['full_vs_rc_ctx_copy']}", flush=True)
    print(f"  Paired CI LONG-RECALL (Full vs RC+Ctx+Copy): {ci_rep['full_vs_rc_ctx_copy']}", flush=True)
    print(f"  Paired CI LONG-RECALL (Full vs RC alone):    {ci_rep['full_vs_rc']}", flush=True)

    # ---------------- Stage 6: 200-Dialogue 4-Choice Reply Comprehension (Raw NLL & De-biased PMI) ----------------
    print("\n=== Stage 6: 200-Dialogue CrossWOZ 4-Choice Comprehension (Raw NLL vs De-biased PMI) ===", flush=True)
    # Disable GPU for short single-doc scoring to avoid per-call OpenCL buffer overhead
    rc.gpu = None
    rng_qa = np.random.default_rng(17)
    # Pick mid-dialogue substantive turns (turn >= 4, reply length >= 12) so context actually matters!
    pool_replies: List[str] = []
    candidates_items: List[Tuple[str, str]] = []
    for r in te_rows:
        turns = [u.strip() for u in r["text"].split("\n") if u.strip()]
        if len(turns) < 6:
            continue
        # Pick an informative assistant turn in the middle (skip generic "还有其他问题吗"/"再见")
        for ti in range(3, len(turns) - 2):
            rep = turns[ti]
            if len(rep) >= 14 and "祝您愉快" not in rep and "其他问题" not in rep:
                pool_replies.append(rep)
                candidates_items.append(("\n".join(turns[:ti]) + "\n", rep))
                break

    qa_items = []
    for ctx, ans in candidates_items[:200]:
        d_idx = rng_qa.choice(len(pool_replies), size=8, replace=False)
        dists = [pool_replies[i] for i in d_idx if pool_replies[i] != ans][:3]
        if len(dists) == 3:
            qa_items.append((ctx, ans, dists))

    qa_arms = [
        ("rc_base", False, False, False),
        ("rc_plus_tree", False, True, False),
        ("rc_plus_ctx_copy", True, False, True),
        ("full_rc_tree_ctx_copy", True, True, True),
    ]
    qa_results: Dict[str, Dict[str, float]] = {}
    for arm_name, u_ctx, u_tree, u_copy in qa_arms:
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
        raw_hits = 0
        pmi_hits = 0
        for ctx, ans, dists in qa_items:
            cands = [ans] + dists
            pairs = [
                _score_reply_nll_and_pmi(
                    wrapper, ctx, c, stoi,
                    use_context=u_ctx, use_memory_tree=u_tree, use_copy_head=u_copy,
                )
                for c in cands
            ]
            if int(np.argmin([p[0] for p in pairs])) == 0:
                raw_hits += 1
            if int(np.argmax([p[1] for p in pairs])) == 0:
                pmi_hits += 1
        n_q = max(len(qa_items), 1)
        qa_results[arm_name] = {
            "raw_nll_acc": round(raw_hits / n_q, 4),
            "pmi_acc": round(pmi_hits / n_q, 4),
        }
        print(
            f"  4-choice {arm_name:22s}: Raw-NLL={raw_hits}/{n_q} ({raw_hits / n_q:.2%}) | "
            f"PMI(de-biased)={pmi_hits}/{n_q} ({pmi_hits / n_q:.2%})",
            flush=True,
        )

    wrapper.copy_head = copy_full
    wrapper.reconfigure(ContextualSymbolConfig(
        context=wrapper.config.context, memory=wrapper.config.memory, context_weight=best_cw_full,
    ))

    # ---------------- Stage 7: Unedited 48-Char Multi-Turn Open-Loop Continuations ----------------
    print("\n=== Stage 7: Unedited 48-Char Multi-Turn Open-Loop Continuations (Untouched Test) ===", flush=True)
    cont_prompts = []
    for r in te_rows:
        turns = [u.strip() for u in r["text"].split("\n") if u.strip()]
        if len(turns) >= 8:
            # Cut right after a user follow-up question around turn 5..7
            cut = min(5, len(turns) - 2)
            pr = "\n".join(turns[:cut]) + "\n"
            truth = turns[cut]
            if len(truth) >= 12:
                cont_prompts.append((pr, truth))
        if len(cont_prompts) >= 4:
            break

    conts = []
    for idx, (pr, truth) in enumerate(cont_prompts):
        pr_ids = [stoi.get(c, 0) for c in pr]
        wrapper.copy_head = copy_full
        wrapper.reconfigure(ContextualSymbolConfig(
            context=wrapper.config.context, memory=wrapper.config.memory, context_weight=best_cw_full,
        ))
        gen_full_ids = wrapper.generate(
            pr_ids, length=48, temperature=0.65, top_k=24, rep_penalty=1.2,
            seed=7 + idx, use_context=True, use_memory=False,
            use_memory_tree=True, use_copy_head=True,
        )
        wrapper.copy_head = copy_no_tree
        wrapper.reconfigure(ContextualSymbolConfig(
            context=wrapper.config.context, memory=wrapper.config.memory, context_weight=best_cw,
        ))
        gen_notree_ids = wrapper.generate(
            pr_ids, length=48, temperature=0.65, top_k=24, rep_penalty=1.2,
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
        print(f"  [Test Dialogue {idx + 1}]", flush=True)
        print(f"    Context tail   : {pr[-160:]!r}", flush=True)
        print(f"    Truth reply    : {truth!r}", flush=True)
        print(f"    RC+Ctx+Copy    : {gen_notree!r}", flush=True)
        print(f"    Full (+Tree)   : {gen_full!r}", flush=True)

    result = {
        "dataset": "crosswoz",
        "vocab_size": len(vocab),
        "test_coverage": round(te_known / max(te_tot, 1), 5),
        "train_docs": len(tr_docs),
        "train_chars": tr_chars,
        "rc_config": {"hidden_dim": 192, "batch_size": 512, "epochs": 2, "propagation": "conditional", "per_doc_reset": True},
        "tree_config": {"dim": 64, "num_heads": 4, "num_hops": 3, "section_size": 6, "max_prior_passages": 24, "best_epoch": best_ep},
        "rc_train_sec": round(rc_sec, 1),
        "tree_train_sec": round(tree_sec, 1),
        "context_weight_no_tree": best_cw,
        "context_weight_full": best_cw_full,
        "copy_rules_no_tree": [r.rule_id for r in copy_no_tree.active_rules],
        "copy_rules_full": [r.rule_id for r in copy_full.active_rules],
        "test_all_metrics": test_all_summary,
        "test_long_range_recall_metrics": test_rep_summary,
        "test_non_repeat_metrics": test_nonrep_summary,
        "paired_ci_all": ci_all,
        "paired_ci_long_range_recall": ci_rep,
        "dialogue_4choice_qa": {
            "n_dialogues": len(qa_items),
            "chance": 0.25,
            "results": qa_results,
        },
        "continuations": conts,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
