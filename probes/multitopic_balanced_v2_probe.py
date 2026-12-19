"""Multi-Topic Low-Entropy Balanced v2 Probe (Fixing v1's 3 Diagnosed Bottlenecks):

Fixes compared to v1:
  1. Mixed-length / mixed-topic mini-batches in ``SymbolWorldModel.fit_documents``
     (``shuffle_pool=4096, interleave_groups=8``) eliminating topic-homogeneous
     gradient oscillation, with ``hidden_dim=256`` on OpenCL GPU.
  2. Strict zero-bypass on empty-memory first-passage queries in residual
     ``MemoryTreeQKV`` (``bypass_empty_memory=True``), guaranteeing 0.0000
     degradation on single-sentence inputs and cleaner cross-passage gradients.
  3. Entropy-gated ``ContextFeatureModel`` (``context_entropy_scale`` tuned on
     ``dev_es``) reducing cross-topic global n-gram bleed when ``RC + Tree`` is
     already confident, plus balanced story share (~62k chars vs 31k in v1).

Evaluates on the EXACT same 6 strictly held-out test sets and 6 live prompts as
v1 and Single-Domain CrossWOZ, saving ``multitopic_balanced_v2_full_stack_model.pkl``.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Dict, List, Sequence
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
from probes.multitopic_balanced_full_stack_probe import (  # noqa: E402
    _build_balanced_splits,
    _encode_texts,
)

RC_CACHE = ROOT / "results" / "structured_text" / "multitopic_balanced_v2_rc_256.pkl"
FULL_BUNDLE = ROOT / "results" / "structured_text" / "multitopic_balanced_v2_full_stack_model.pkl"
PREV_V1_JSON = ROOT / "results" / "structured_text" / "multitopic_balanced_full_stack_probe.json"
OUT_JSON = ROOT / "results" / "structured_text" / "multitopic_balanced_v2_probe.json"


def _blend_context(
    base_list: Sequence[np.ndarray],
    ctx_list: Sequence[np.ndarray],
    cw: float,
    ent_scale: float,
) -> List[np.ndarray]:
    if cw <= 0.0:
        return [p.astype(np.float64, copy=False) for p in base_list]
    out = []
    for p, c in zip(base_list, ctx_list):
        pf = p.astype(np.float64, copy=False)
        cf = c.astype(np.float64, copy=False)
        if ent_scale > 0.0:
            ent = -np.sum(pf * np.log(np.maximum(pf, 1e-12)), axis=-1, keepdims=True)
            w = cw * np.clip(ent / ent_scale, 0.0, 1.0)
        else:
            w = cw
        out.append((1.0 - w) * pf + w * cf)
    return out


def main() -> None:
    t_all = time.perf_counter()
    splits = _build_balanced_splits()
    # Add light extra stories copy (+3x -> total 6x = ~62k chars) using exact same train/test split!
    st_all = [r["text"] for r in _load_jsonl(REAL_ZH / "stories.jsonl")]
    rng_s = np.random.default_rng(7)
    # Match exact permutation order of _build_balanced_splits (advance rng identical to stories? Even simpler: derive directly from train_texts!)
    # Identify stories in splits["train"] cleanly: stories_x3 is right before simple!
    mix = splits["train_mix_stats"]
    off_st = mix["crosswoz"]["docs"] + mix["c3"]["docs"] + mix["tianji"]["docs"]
    n_st = mix["stories_x3"]["docs"]
    extra_stories = splits["train"][off_st : off_st + n_st]  # another 3x of strictly train-only stories

    train_texts: List[str] = list(splits["train"]) + list(extra_stories)
    dev_tr_texts: List[str] = splits["dev_tr"]
    dev_es_texts: List[str] = splits["dev_es"]
    test_topics = splits["test_topics"]

    counts = Counter(c for t in train_texts for c in t)
    tot_tr = sum(counts.values())
    tr_entropy = -sum((v / tot_tr) * math.log2(v / tot_tr) for v in counts.values())
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common(2559) if cnt >= 3]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_docs = _encode_texts(train_texts, stoi)
    disc_tr = _encode_texts(dev_tr_texts, stoi)
    disc_dev = _encode_texts(dev_es_texts, stoi)
    tr_cov = sum(int(np.count_nonzero(a[1:])) for a in tr_docs) / max(sum(len(a) - 1 for a in tr_docs), 1)
    print(
        f"Multi-Topic Balanced v2 | vocab={len(vocab)} (train cov={tr_cov:.3%}, H={tr_entropy:.2f}b) | "
        f"train={len(tr_docs):,} docs ({tot_tr:,} chars) | dev_tr={len(disc_tr)}, dev_es={len(disc_dev)}",
        flush=True,
    )

    # ---------------- Stage 1: Mixed-Batch RC (hidden_dim=256, shuffle_pool=4096, interleave=8) ----------------
    print("\n=== Stage 1: Mixed-Batch RC SymbolWorldModel (OpenCL GPU, hidden_dim=256, shuffle_pool=4096) ===", flush=True)
    t0 = time.perf_counter()
    rc = None
    if RC_CACHE.is_file():
        with RC_CACHE.open("rb") as f:
            cached_vocab, cached_rc = pickle.load(f)
        if cached_vocab == vocab:
            rc = cached_rc
            print(f"Loaded cached v2 RC from {RC_CACHE}", flush=True)
    if rc is None:
        rc = build_symbol_world(
            vocab, hidden_dim=256, batch_size=512, seed=7,
            propagation="conditional", use_gpu=True,
        )
        rc.fit_documents(
            tr_docs, epochs=2, group_size=48, window_steps=64,
            shuffle_pool=4096, interleave_groups=8, log_every=800,
        )
        RC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with RC_CACHE.open("wb") as f:
            pickle.dump((vocab, rc), f, protocol=5)
        print(f"Saved v2 RC checkpoint to {RC_CACHE}", flush=True)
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
            context_entropy_scale=0.0,
        ),
    )
    for a in tr_docs:
        wrapper.context_features.fit(a)

    disc_tr_logits = _batch_rc_logits(rc, disc_tr)
    disc_dev_logits = _batch_rc_logits(rc, disc_dev)
    disc_tr_ctx = [wrapper.context_features.probabilities(a) for a in disc_tr]
    disc_dev_ctx = [wrapper.context_features.probabilities(a) for a in disc_dev]
    dev_rc_probs = [wiki._softmax(l).astype(np.float32) for l in disc_dev_logits]

    def _tune_ctx(base_dev_p: Sequence[np.ndarray]) -> Tuple[float, float, float, float]:
        best_static_cw, best_static_nll = 0.0, float("inf")
        best_cw, best_es, best_nll = 0.0, 0.0, float("inf")
        for cw in (0.0, 0.15, 0.25, 0.35, 0.45):
            for es in (0.0, 2.5, 3.5, 5.0):
                if cw == 0.0 and es > 0.0:
                    continue
                blended = _blend_context(base_dev_p, disc_dev_ctx, cw, es)
                m, _, _, _ = _eval_docs_probs(disc_dev, blended)
                if es == 0.0 and m["nll"] < best_static_nll:
                    best_static_nll = m["nll"]
                    best_static_cw = cw
                if m["nll"] < best_nll:
                    best_nll = m["nll"]
                    best_cw = cw
                    best_es = es
        return best_cw, best_es, best_nll, best_static_nll

    cw_nt, es_nt, nll_nt, static_nll_nt = _tune_ctx(dev_rc_probs)
    print(
        f"Context & logits ready in {time.perf_counter() - t1:.1f}s | "
        f"no-tree best: cw={cw_nt:.2f}, ent_scale={es_nt:.1f} (dev NLL={nll_nt:.5f} vs static={static_nll_nt:.5f})",
        flush=True,
    )

    # ---------------- Stage 3: Residual 3-Level MemoryTreeQKV with bypass_empty_memory=True ----------------
    print("\n=== Stage 3: Training 3-Level Residual MemoryTreeQKV (bypass_empty_memory=True) ===", flush=True)
    t2 = time.perf_counter()
    tree_tr_idx = [i for i, a in enumerate(disc_tr) if len(a) >= 16]
    tree_tr_docs = [disc_tr[i] for i in tree_tr_idx]
    tree_tr_logits = [disc_tr_logits[i] for i in tree_tr_idx]

    tree_cfg = MemoryTreeQKVConfig(
        dim=64, num_heads=4, num_hops=3, max_segment_len=28, chunk_size=28,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=False, symmetric_qk=True, enable_pointer=True,
        residual_zero_init=True, bypass_empty_memory=True, max_prior_passages=24,
        section_size=6, section_prior=0.5, dtype="float32", lr=0.003, weight_decay=2e-3, seed=7,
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
    cw_full, es_full, nll_full, static_nll_full = _tune_ctx(dev_tree_probs)
    print(
        f"Tree done (ep={best_ep}, {tree_sec:.1f}s) | "
        f"full best: cw={cw_full:.2f}, ent_scale={es_full:.1f} (dev NLL={nll_full:.5f} vs static={static_nll_full:.5f})",
        flush=True,
    )

    # ---------------- Stage 4: ContextCopyHead & Save Full Bundle ----------------
    print("\n=== Stage 4: Fitting ContextCopyHead & Saving Full v2 Model Bundle ===", flush=True)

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

    tr_rc_p = [wiki._softmax(bl).astype(np.float64) for bl in disc_tr_logits]
    tr_rc_ctx = _blend_context(tr_rc_p, disc_tr_ctx, cw_nt, es_nt)
    dev_rc_ctx = _blend_context(dev_rc_probs, disc_dev_ctx, cw_nt, es_nt)
    copy_no_tree = _fit_copy(tr_rc_ctx, dev_rc_ctx)

    tr_tree_p = []
    for a, bl in zip(disc_tr, disc_tr_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        tr_tree_p.append(bp)
    tr_full_ctx = _blend_context(tr_tree_p, disc_tr_ctx, cw_full, es_full)
    dev_full_ctx = _blend_context(dev_tree_probs, disc_dev_ctx, cw_full, es_full)
    copy_full = _fit_copy(tr_full_ctx, dev_full_ctx)

    wrapper.reconfigure(ContextualSymbolConfig(
        context=wrapper.config.context, memory=wrapper.config.memory,
        context_weight=cw_full, context_entropy_scale=es_full,
    ))
    wrapper.copy_head = copy_full

    bundle = {
        "vocab": vocab,
        "wrapper": wrapper,
        "copy_no_tree": copy_no_tree,
        "cw_no_tree": cw_nt,
        "es_no_tree": es_nt,
        "cw_full": cw_full,
        "es_full": es_full,
        "best_tree_epoch": best_ep,
    }
    with FULL_BUNDLE.open("wb") as f:
        pickle.dump(bundle, f, protocol=5)
    print(f"Saved multi-topic v2 full-stack bundle to {FULL_BUNDLE} ({FULL_BUNDLE.stat().st_size / 1e6:.1f} MB)", flush=True)

    # ---------------- Stage 5: 6-Topic Blind Evaluation (v2 vs v1) ----------------
    print("\n=== Stage 5: 6-Topic Held-Out Evaluation (Multi-Topic v2 vs v1) ===", flush=True)
    v1_topics = {}
    if PREV_V1_JSON.is_file():
        v1_topics = json.loads(PREV_V1_JSON.read_text(encoding="utf-8")).get("topics", {})

    topic_results: Dict[str, dict] = {}
    for key, desc, texts in test_topics:
        docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts if len(t) >= 3]
        tot_targets = sum(len(a) - 1 for a in docs)
        known_targets = sum(int(np.count_nonzero(a[1:])) for a in docs)
        cov = known_targets / max(tot_targets, 1)

        logits = _batch_rc_logits(rc, docs)
        ctx_p = [wrapper.context_features.probabilities(a) for a in docs]

        p_rc = [wiki._softmax(bl).astype(np.float64) for bl in logits]
        p_rc_ctx = _blend_context(p_rc, ctx_p, cw_nt, es_nt)
        p_rc_ctx_copy = [copy_no_tree.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_rc_ctx)]

        p_tree = []
        for a, bl in zip(docs, logits):
            bp = wiki._softmax(bl).astype(np.float64)
            tp, qp = tree.predict_document_probs(a, base_logits=bl)
            if len(qp) > 0:
                bp[qp] = tp
            p_tree.append(bp)
        p_full_ctx = _blend_context(p_tree, ctx_p, cw_full, es_full)
        p_full = [copy_full.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_full_ctx)]

        m_rc, n_rc, h_rc, dcnt = _eval_docs_probs(docs, p_rc)
        m_cc, n_cc, h_cc, _ = _eval_docs_probs(docs, p_rc_ctx_copy)
        m_fl, n_fl, h_fl, _ = _eval_docs_probs(docs, p_full)
        ci_vs_cc = _paired_doc_ci(n_cc, n_fl, h_cc, h_fl, dcnt)
        ci_vs_rc = _paired_doc_ci(n_rc, n_fl, h_rc, h_fl, dcnt)

        v1_ppl = v1_topics.get(key, {}).get("full_stack", {}).get("ppl")
        v1_top1 = v1_topics.get(key, {}).get("full_stack", {}).get("top1")
        v1_rc_ppl = v1_topics.get(key, {}).get("rc_base", {}).get("ppl")
        topic_results[key] = {
            "desc": desc,
            "vocab_coverage": round(cov, 5),
            "rc_base": m_rc,
            "rc_plus_ctx_copy": m_cc,
            "full_stack": m_fl,
            "v1_rc_ppl": v1_rc_ppl,
            "v1_full_ppl": v1_ppl,
            "v1_full_top1": v1_top1,
            "ci_full_vs_rc": ci_vs_rc,
            "ci_full_vs_rc_ctx_copy": ci_vs_cc,
        }
        v1_str = f" (v1 RC={v1_rc_ppl:.2f} Full={v1_ppl:.2f}/{v1_top1:.2%})" if v1_ppl is not None else ""
        print(
            f"  [{key:17s}] cov={cov:6.2%} | RC PPL={m_rc['ppl']:6.2f}({m_rc['top1']:5.2%}) -> "
            f"Full PPL={m_fl['ppl']:6.2f}({m_fl['top1']:5.2%}) "
            f"[+Tree vs CC={ci_vs_cc['nll_gain']:+.4f}]{v1_str}",
            flush=True,
        )

    # ---------------- Stage 6: Live Unedited 48-Char Continuations (FullStack vs Pure RC+Tree+Copy) ----------------
    print("\n=== Stage 6: Live Unedited 48-Char Continuations Across All 6 Topics ===", flush=True)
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
        gen_full = "".join(vocab[t] for t in wrapper.generate(
            pr_ids, length=48, temperature=0.65, top_k=24, rep_penalty=1.2,
            seed=11 + idx, use_context=True, use_memory=False, use_memory_tree=True, use_copy_head=True,
        ))
        gen_no_ngram = "".join(vocab[t] for t in wrapper.generate(
            pr_ids, length=48, temperature=0.65, top_k=24, rep_penalty=1.2,
            seed=11 + idx, use_context=False, use_memory=False, use_memory_tree=True, use_copy_head=True,
        ))
        conts.append({
            "topic": label,
            "prompt": pr,
            "full_with_gated_ctx": gen_full,
            "rc_tree_copy_no_ngram": gen_no_ngram,
        })
        print(f"  [{label}] {pr!r}", flush=True)
        print(f"    Full (GatedCtx)  : {gen_full!r}", flush=True)
        print(f"    RC+Tree+Copy(无n-gram): {gen_no_ngram!r}", flush=True)

    result = {
        "model_bundle_path": str(FULL_BUNDLE),
        "model_bundle_mb": round(FULL_BUNDLE.stat().st_size / 1e6, 2),
        "vocab_size": len(vocab),
        "rc_train_sec": round(rc_sec, 1),
        "tree_train_sec": round(tree_sec, 1),
        "best_tree_epoch": best_ep,
        "cw_no_tree": cw_nt,
        "es_no_tree": es_nt,
        "cw_full": cw_full,
        "es_full": es_full,
        "static_dev_nll_full": round(static_nll_full, 5),
        "gated_dev_nll_full": round(nll_full, 5),
        "topics": topic_results,
        "live_continuations": conts,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
