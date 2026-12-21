"""Balanced Multi-Topic Low-Entropy Full-Stack Training & 6-Topic Comparison:

Trains the complete integrated system:
  RC (SymbolWorldModel, OpenCL GPU, per-document zero-reset, hidden_dim=192)
    + 3-Level Residual MemoryTreeQKV (dim=64, 4 heads, 3 hops, section_size=6, 12-thread float32)
    + ContextFeatureModel (orders 2,3,4)
    + ContextCopyHead (suffix_orders 1..4, max_window=512)
on a balanced ~1.62M-char mix of 4 low-entropy Chinese text domains (avoiding
single-domain CrossWOZ collapse AND avoiding high-entropy encyclopedia overload):
  1. CrossWOZ (task multi-turn dialogue):   ~450k train chars
  2. C3       (daily multi-turn dialogue):  ~366k train chars
  3. Tianji   (etiquette/social QA):        ~450k train chars
  4. Stories + Simple (stories + sentences): ~356k train chars

Saves reusable full-stack bundle to:
  results/structured_text/multitopic_balanced_full_stack_model.pkl

Evaluates strictly zero-leakage held-out test sets across all 6 topics
(including 100% unseen OOD wiki_zhihu prose) and compares directly against the
single-domain CrossWOZ model on both metrics and unedited 48-char continuations.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Dict, List, Sequence, Tuple
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
DATA_DIR = Path(r"C:\workspace\code\data")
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
from probes.crosswoz_full_stack_scale_probe import (  # noqa: E402
    _batch_rc_logits,
    _eval_docs_probs,
    _load_jsonl,
    _long_range_repeat_mask,
    _paired_doc_ci,
)

RC_CACHE = ROOT / "results" / "structured_text" / "multitopic_balanced_rc_192.pkl"
FULL_BUNDLE = ROOT / "results" / "structured_text" / "multitopic_balanced_full_stack_model.pkl"
PREV_CROSS_JSON = ROOT / "results" / "structured_text" / "crosswoz_cross_topic_eval.json"
OUT_JSON = ROOT / "results" / "structured_text" / "multitopic_balanced_full_stack_probe.json"


def _take_char_budget(texts: Sequence[str], budget: int) -> List[str]:
    out: List[str] = []
    tot = 0
    for t in texts:
        out.append(t)
        tot += len(t)
        if tot >= budget:
            break
    return out


def _load_tianji_file(name: str) -> List[str]:
    p = DATA_DIR / "tianji" / name
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out: List[str] = []
    for item in data:
        turns = []
        for turn in item.get("conversation", []):
            if turn.get("input"):
                turns.append(str(turn["input"]).strip())
            if turn.get("output"):
                turns.append(str(turn["output"]).strip())
        txt = "\n".join(turns)
        if len(txt) >= 16:
            out.append(txt[:500])
    return out


def _disjoint_pools(splits, stoi):
    """Keep whole, unique encoded documents. Test has priority over dev and train."""
    def key(t):
        return np.asarray([stoi.get(c, 0) for c in t], dtype=np.int32).tobytes()

    seen = {key(t) for _, _, texts in splits["test_topics"] for t in texts}

    def unique(pool):
        result = {}
        for name, docs in pool.items():
            result[name] = []
            for t in docs:
                k = key(t)
                if k not in seen:
                    seen.add(k)
                    result[name].append(t)
        return result

    dev = unique(splits["dev_es_by_domain"])
    return unique(splits["train_by_domain"]), dev


def _build_balanced_splits() -> Dict[str, object]:
    rng = np.random.default_rng(7)

    # 1. CrossWOZ (train subset ~450k, dev disjoint, test identical to cross-topic audit)
    cw_tr_all = [r["text"] for r in _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")]
    cw_tr_idx = rng.permutation(len(cw_tr_all))
    cw_train = _take_char_budget([cw_tr_all[i] for i in cw_tr_idx], 450_000)
    cw_dev_all = [r["text"] for r in _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_dev.jsonl")]
    cw_dev_tr, cw_dev_es = cw_dev_all[:80], cw_dev_all[80:120]
    cw_test = [r["text"] for r in _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")][:120]

    # 2. C3 (all train ~366k, dev disjoint from test=c3_dev[:350])
    c3_train = [r["text"] for r in _load_jsonl(REAL_ZH / "dialogues" / "c3_train.jsonl")]
    c3_dev_all = [r["text"] for r in _load_jsonl(REAL_ZH / "dialogues" / "c3_dev.jsonl")]
    c3_test = c3_dev_all[:350]
    c3_dev_tr, c3_dev_es = c3_dev_all[350:900], c3_dev_all[900:1150]

    # 3. Tianji (hold out etiquette[:150] identical to previous cross-topic audit!)
    tj_etiq = _load_tianji_file("tianji-etiquette-chinese-v0.1.json")
    tj_awk = _load_tianji_file("tianji-awkwardness-chinese-v0.1.json")
    tj_wish = _load_tianji_file("tianji-wishes-chinese-v0.1.json")
    tj_test = tj_etiq[:150]
    tj_pool = tj_etiq[150:] + tj_awk + tj_wish
    tj_perm = rng.permutation(len(tj_pool))
    tj_shuffled = [tj_pool[i] for i in tj_perm]
    tj_dev_tr = tj_shuffled[:260]
    tj_dev_es = tj_shuffled[260:360]
    tj_train = _take_char_budget(tj_shuffled[360:], 450_000)

    # 4. Stories + Simple (strictly zero-leakage splits)
    st_all = [r["text"] for r in _load_jsonl(REAL_ZH / "stories.jsonl")]
    st_perm = rng.permutation(len(st_all))
    st_shuf = [st_all[i] for i in st_perm]
    st_test = st_shuf[:24]       # strictly held-out unseen stories
    st_dev_tr = st_shuf[24:32]
    st_dev_es = st_shuf[32:36]
    st_train = st_shuf[36:] * 3  # light 3x upsample (~36k chars) so narrative grammar is learned

    sm_all = [r["text"] for r in _load_jsonl(REAL_ZH / "simple.jsonl")]
    sm_test = sm_all[:1500]      # identical to previous cross-topic audit
    # Filter obvious Traditional-only lines out of simple train/dev to avoid duplicate-char entropy bloat
    trad_markers = set("們這來時會個說國為過還對學開關點實車機長門問間見聽書寫買賣錢麼隻惡讓")
    sm_clean_rest = [t for t in sm_all[1500:] if not any(c in trad_markers for c in t)]
    sm_dev_tr = sm_clean_rest[:1200]
    sm_dev_es = sm_clean_rest[1200:1700]
    sm_rest = sm_clean_rest[1700:]
    sm_perm = rng.permutation(len(sm_rest))
    sm_train = _take_char_budget([sm_rest[i] for i in sm_perm], 320_000)

    # 5. Unseen OOD Wiki/Zhihu prose (0 training tokens!)
    wk_path = DATA_DIR / "wiki_test_100k.txt"
    raw_wk = wk_path.read_text(encoding="utf-8", errors="ignore")
    wk_test = [raw_wk[i : i + 360].strip() for i in range(0, min(len(raw_wk), 360 * 90), 360)]
    wk_test = [c for c in wk_test if len(c) >= 40]

    train_texts = cw_train + c3_train + tj_train + st_train + sm_train
    dev_tr_texts = cw_dev_tr + c3_dev_tr + tj_dev_tr + st_dev_tr + sm_dev_tr
    dev_es_texts = cw_dev_es + c3_dev_es + tj_dev_es + st_dev_es + sm_dev_es

    train_mix_stats = {
        "crosswoz": {"docs": len(cw_train), "chars": sum(len(t) for t in cw_train)},
        "c3": {"docs": len(c3_train), "chars": sum(len(t) for t in c3_train)},
        "tianji": {"docs": len(tj_train), "chars": sum(len(t) for t in tj_train)},
        "stories_x3": {"docs": len(st_train), "chars": sum(len(t) for t in st_train)},
        "simple": {"docs": len(sm_train), "chars": sum(len(t) for t in sm_train)},
    }
    test_topics = [
        ("crosswoz_test", "旅游/餐馆/酒店多轮对话（留出）", cw_test),
        ("c3_daily", "日常口语/工作/购物/家庭（留出）", c3_test),
        ("stories", "小学分级短故事（留出24篇）", st_test),
        ("tianji_etiquette", "人情世故/职场礼仪问答（留出）", tj_test),
        ("simple_sentences", "日常简短陈述句（留出）", sm_test),
        ("wiki_zhihu_prose", "完全未见OOD：知乎评测/科普长文", wk_test),
    ]
    return {
        "train": train_texts,
        "dev_tr": dev_tr_texts,
        "dev_es": dev_es_texts,
        "train_by_domain": {
            "crosswoz": cw_train, "c3": c3_train, "tianji": tj_train,
            "stories": st_train, "simple": sm_train,
        },
        "dev_es_by_domain": {
            "crosswoz": cw_dev_es, "c3": c3_dev_es, "tianji": tj_dev_es,
            "stories": st_dev_es, "simple": sm_dev_es,
        },
        "train_mix_stats": train_mix_stats,
        "test_topics": test_topics,
    }


def _encode_texts(texts: Sequence[str], stoi: Dict[str, int]) -> List[np.ndarray]:
    return [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts if len(t) >= 2]


def main() -> None:
    t_all = time.perf_counter()
    splits = _build_balanced_splits()
    train_texts: List[str] = splits["train"]
    dev_tr_texts: List[str] = splits["dev_tr"]
    dev_es_texts: List[str] = splits["dev_es"]
    test_topics = splits["test_topics"]

    counts = Counter(c for t in train_texts for c in t)
    tot_tr = sum(counts.values())
    tr_entropy = -sum((v / tot_tr) * math.log2(v / tot_tr) for v in counts.values())
    # Clean Simplified-focused vocab capped at 2,560 (~99.4%+ coverage, ~1.7x faster RC than 4k)
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common(2559) if cnt >= 3]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_docs = _encode_texts(train_texts, stoi)
    disc_tr = _encode_texts(dev_tr_texts, stoi)
    disc_dev = _encode_texts(dev_es_texts, stoi)
    tr_cov = sum(int(np.count_nonzero(a[1:])) for a in tr_docs) / max(sum(len(a) - 1 for a in tr_docs), 1)
    print(
        f"Multi-Topic Balanced Mix | vocab={len(vocab)} (train cov={tr_cov:.3%}, H={tr_entropy:.2f}b) | "
        f"train={len(tr_docs):,} docs ({tot_tr:,} chars) | dev_tr={len(disc_tr)}, dev_es={len(disc_dev)}",
        flush=True,
    )
    print(f"Mix breakdown: {splits['train_mix_stats']}", flush=True)

    # ---------------- Stage 1: Balanced Multi-Topic RC (OpenCL GPU, per-doc reset) ----------------
    print("\n=== Stage 1: Multi-Topic RC SymbolWorldModel (OpenCL GPU, hidden_dim=192, per-doc reset) ===", flush=True)
    t0 = time.perf_counter()
    rc = None
    if RC_CACHE.is_file():
        with RC_CACHE.open("rb") as f:
            cached_vocab, cached_rc = pickle.load(f)
        if cached_vocab == vocab:
            rc = cached_rc
            print(f"Loaded cached multi-topic RC from {RC_CACHE}", flush=True)
    if rc is None:
        rc = build_symbol_world(
            vocab, hidden_dim=192, batch_size=512, seed=7,
            propagation="conditional", use_gpu=True,
        )
        rc.fit_documents(tr_docs, epochs=2, group_size=64, window_steps=64, log_every=800)
        RC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with RC_CACHE.open("wb") as f:
            pickle.dump((vocab, rc), f, protocol=5)
        print(f"Saved multi-topic RC checkpoint to {RC_CACHE}", flush=True)
    rc_sec = time.perf_counter() - t0
    print(f"Stage 1 done in {rc_sec:.1f}s (backend={rc.backend}, trained_tokens={rc.total_tokens_trained:,}, last_loss={rc.last_loss:.4f})", flush=True)

    # ---------------- Stage 2: ContextFeatureModel & Dev Logits ----------------
    print("\n=== Stage 2: ContextFeatureModel & Dev Logits Cache ===", flush=True)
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
    disc_tr_ctx = [wrapper.context_features.probabilities(a) for a in disc_tr]
    disc_dev_ctx = [wrapper.context_features.probabilities(a) for a in disc_dev]
    dev_rc_probs = [wiki._softmax(l).astype(np.float32) for l in disc_dev_logits]

    best_cw, best_cw_nll = 0.0, float("inf")
    for cw in (0.0, 0.15, 0.25, 0.35, 0.45):
        blended = [(1.0 - cw) * p + cw * c for p, c in zip(dev_rc_probs, disc_dev_ctx)]
        m, _, _, _ = _eval_docs_probs(disc_dev, blended)
        if m["nll"] < best_cw_nll:
            best_cw_nll = m["nll"]
            best_cw = cw
    print(f"Context & logits ready in {time.perf_counter() - t1:.1f}s | no-tree cw={best_cw:.2f} (dev_es NLL={best_cw_nll:.5f})", flush=True)

    # ---------------- Stage 3: Multi-Topic 3-Level Residual MemoryTreeQKV ----------------
    print("\n=== Stage 3: Training Multi-Topic 3-Level Residual MemoryTreeQKV (dim=64, 3 hops, 12 threads) ===", flush=True)
    t2 = time.perf_counter()
    # Filter dev docs for tree to multi-token passages (>= 16 chars) so 1-sentence noise doesn't dilute batches
    tree_tr_idx = [i for i, a in enumerate(disc_tr) if len(a) >= 16]
    tree_tr_docs = [disc_tr[i] for i in tree_tr_idx]
    tree_tr_logits = [disc_tr_logits[i] for i in tree_tr_idx]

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
            tree_tr_docs, base_logits_list=tree_tr_logits, epochs=1,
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

    dev_tree_probs = []
    for a, bl in zip(disc_dev, disc_dev_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        dev_tree_probs.append(bp)
    best_cw_full, best_cw_full_nll = best_cw, float("inf")
    for cw in (0.0, 0.15, 0.25, 0.35, 0.45):
        blended = [(1.0 - cw) * p + cw * c for p, c in zip(dev_tree_probs, disc_dev_ctx)]
        m, _, _, _ = _eval_docs_probs(disc_dev, blended)
        if m["nll"] < best_cw_full_nll:
            best_cw_full_nll = m["nll"]
            best_cw_full = cw
    print(f"Tree done (ep={best_ep}, {tree_sec:.1f}s) | full cw={best_cw_full:.2f} (dev_es NLL={best_cw_full_nll:.5f})", flush=True)

    # ---------------- Stage 4: ContextCopyHead & Save Full Model Bundle ----------------
    print("\n=== Stage 4: Fitting ContextCopyHead & Saving Full Model Bundle ===", flush=True)

    def _fit_copy(tr_p_list: List[np.ndarray], dev_p_list: List[np.ndarray]) -> ContextCopyHead:
        tr_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in disc_tr])
        dev_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in disc_dev])
        tr_p = np.vstack(tr_p_list).astype(np.float32)
        dev_p = np.vstack(dev_p_list).astype(np.float32)
        head = ContextCopyHead(
            vocab,
            ContextCopyConfig(suffix_orders=(1, 2, 3, 4), max_window=512, include_anchor_copy=False),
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

    wrapper.reconfigure(ContextualSymbolConfig(
        context=wrapper.config.context, memory=wrapper.config.memory, context_weight=best_cw_full,
    ))
    wrapper.copy_head = copy_full

    bundle = {
        "vocab": vocab,
        "wrapper": wrapper,
        "copy_no_tree": copy_no_tree,
        "cw_no_tree": best_cw,
        "cw_full": best_cw_full,
        "best_tree_epoch": best_ep,
        "train_mix_stats": splits["train_mix_stats"],
    }
    with FULL_BUNDLE.open("wb") as f:
        pickle.dump(bundle, f, protocol=5)
    print(
        f"Saved multi-topic full-stack bundle to {FULL_BUNDLE} ({FULL_BUNDLE.stat().st_size / 1e6:.1f} MB) | "
        f"copy_rules={[r.rule_id for r in copy_full.active_rules]}",
        flush=True,
    )

    # ---------------- Stage 5: 6-Topic Blind Evaluation & Comparison vs Single-Domain CrossWOZ ----------------
    print("\n=== Stage 5: 6-Topic Held-Out Evaluation (Multi-Topic Balanced vs Single-Domain CrossWOZ) ===", flush=True)
    prev_topics = {}
    if PREV_CROSS_JSON.is_file():
        prev_topics = json.loads(PREV_CROSS_JSON.read_text(encoding="utf-8")).get("topics", {})

    topic_results: Dict[str, dict] = {}
    for key, desc, texts in test_topics:
        docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts if len(t) >= 3]
        tot_targets = sum(len(a) - 1 for a in docs)
        known_targets = sum(int(np.count_nonzero(a[1:])) for a in docs)
        cov = known_targets / max(tot_targets, 1)

        logits = _batch_rc_logits(rc, docs)
        ctx_p = [wrapper.context_features.probabilities(a) for a in docs]

        p_rc = [wiki._softmax(bl).astype(np.float64) for bl in logits]
        p_rc_ctx = [(1.0 - best_cw) * p + best_cw * c for p, c in zip(p_rc, ctx_p)]
        p_rc_ctx_copy = [copy_no_tree.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_rc_ctx)]

        p_tree = []
        for a, bl in zip(docs, logits):
            bp = wiki._softmax(bl).astype(np.float64)
            tp, qp = tree.predict_document_probs(a, base_logits=bl)
            if len(qp) > 0:
                bp[qp] = tp
            p_tree.append(bp)
        p_full_ctx = [(1.0 - best_cw_full) * p + best_cw_full * c for p, c in zip(p_tree, ctx_p)]
        p_full = [copy_full.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_full_ctx)]

        rep_masks = [_long_range_repeat_mask(a, ngram=3, min_dist=25) for a in docs]
        n_rep = sum(int(m.sum()) for m in rep_masks)

        m_rc, n_rc, h_rc, dcnt = _eval_docs_probs(docs, p_rc)
        m_cc, n_cc, h_cc, _ = _eval_docs_probs(docs, p_rc_ctx_copy)
        m_fl, n_fl, h_fl, _ = _eval_docs_probs(docs, p_full)
        rep_rc, _, _, _ = _eval_docs_probs(docs, p_rc, slice_masks=rep_masks)
        rep_fl, _, _, _ = _eval_docs_probs(docs, p_full, slice_masks=rep_masks)

        ci_vs_rc = _paired_doc_ci(n_rc, n_fl, h_rc, h_fl, dcnt)
        ci_vs_cc = _paired_doc_ci(n_cc, n_fl, h_cc, h_fl, dcnt)

        prev_ppl = prev_topics.get(key, {}).get("full_stack", {}).get("ppl")
        prev_top1 = prev_topics.get(key, {}).get("full_stack", {}).get("top1")
        topic_results[key] = {
            "desc": desc,
            "docs": len(docs),
            "known_targets": known_targets,
            "vocab_coverage": round(cov, 5),
            "rc_base": m_rc,
            "rc_plus_ctx_copy": m_cc,
            "full_stack": m_fl,
            "prev_single_domain_full_ppl": prev_ppl,
            "prev_single_domain_full_top1": prev_top1,
            "long_range_repeat_tokens": n_rep,
            "long_range_rc": rep_rc if n_rep > 0 else None,
            "long_range_full": rep_fl if n_rep > 0 else None,
            "ci_full_vs_rc": ci_vs_rc,
            "ci_full_vs_rc_ctx_copy": ci_vs_cc,
        }
        prev_str = f" (vs SingleDomain PPL={prev_ppl:.2f} Top1={prev_top1:.2%})" if prev_ppl is not None else ""
        print(
            f"  [{key:17s}] cov={cov:6.2%} | RC PPL={m_rc['ppl']:6.2f}({m_rc['top1']:5.2%}) -> "
            f"Full PPL={m_fl['ppl']:6.2f}({m_fl['top1']:5.2%}) "
            f"[+Tree vs CC={ci_vs_cc['nll_gain']:+.4f}]{prev_str}",
            flush=True,
        )

    # ---------------- Stage 6: Exact Same 6 Live Unedited 48-Char Continuations ----------------
    print("\n=== Stage 6: Live Unedited 48-Char Continuations Across All 6 Diverse Topics ===", flush=True)
    rc.gpu = None
    live_prompts = [
        ("旅游订店（CrossWOZ）", "你好，麻烦帮我推荐一个门票免费、评分4.5分以上的景点。\n"),
        ("日常买菜砍价（C3）", "香蕉四块五一斤太贵了，便宜点儿!早市上才卖三块八。\n"),
        ("职场工作聊天（C3）", "听说你们公司要派你去南方工作?\n"),
        ("小学短故事（Stories）", "从前有一只小猫，它非常喜欢去河边钓鱼。有一天早晨，小猫提着桶来到河边，"),
        ("人情礼仪问答（Tianji）", "饭局上给领导敬酒时怎么说？\n"),
        ("科技评测长文（未见OOD）", "回到一开始的对比视频，这款新车的隔音和底盘表现都很不错，"),
    ]
    conts = []
    for idx, (label, pr) in enumerate(live_prompts):
        pr_ids = [stoi.get(c, 0) for c in pr]
        unk_cnt = sum(1 for t in pr_ids if t == 0)
        wrapper.copy_head = copy_full
        wrapper.reconfigure(ContextualSymbolConfig(
            context=wrapper.config.context, memory=wrapper.config.memory, context_weight=best_cw_full,
        ))
        gen_full = "".join(vocab[t] for t in wrapper.generate(
            pr_ids, length=48, temperature=0.65, top_k=24, rep_penalty=1.2,
            seed=11 + idx, use_context=True, use_memory=False, use_memory_tree=True, use_copy_head=True,
        ))
        gen_notree = "".join(vocab[t] for t in wrapper.generate(
            pr_ids, length=48, temperature=0.65, top_k=24, rep_penalty=1.2,
            seed=11 + idx, use_context=True, use_memory=False, use_memory_tree=False, use_copy_head=True,
        ))
        conts.append({
            "topic": label,
            "prompt": pr,
            "prompt_unk_chars": unk_cnt,
            "rc_ctx_copy": gen_notree,
            "full_stack": gen_full,
        })
        print(f"  [{label}] (prompt <UNK>={unk_cnt}) {pr!r}", flush=True)
        print(f"    RC+Ctx+Copy : {gen_notree!r}", flush=True)
        print(f"    FullStack   : {gen_full!r}", flush=True)

    result = {
        "model_bundle_path": str(FULL_BUNDLE),
        "model_bundle_mb": round(FULL_BUNDLE.stat().st_size / 1e6, 2),
        "rc_checkpoint_path": str(RC_CACHE),
        "vocab_size": len(vocab),
        "train_entropy_bits": round(tr_entropy, 3),
        "train_mix_stats": splits["train_mix_stats"],
        "rc_train_sec": round(rc_sec, 1),
        "tree_train_sec": round(tree_sec, 1),
        "best_tree_epoch": best_ep,
        "context_weight_no_tree": best_cw,
        "context_weight_full": best_cw_full,
        "topics": topic_results,
        "live_continuations": conts,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
