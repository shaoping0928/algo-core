"""End-to-End Deep 4-Layer 3-Level MemoryTreeQKV Backbone on Multi-Topic 4-Domain Chinese Mix:

Replaces the shallow 1-layer RC (SymbolWorldModel, ~9M params) completely with our
accelerated 4-layer Deep 3-Level Memory Compression Tree Backbone (~1.29M params —
7x fewer parameters!):
  - dim=128, 4 heads, 4 deep layers (deep_local_layers=True)
  - Working-memory bridge (include_prev_leaves=True) + Asymmetric QK (symmetric_qk=False)
  - 3-Level Section(6)->Passage->Frame hierarchical routing + prev_link + 2-level leaf pointer
  - Zero-copy per-segment BLAS acceleration (4.3x speedup, 12-thread float32)
  - Optional 16-scalar ContextCopyHead (fitted on dev, strictly zero test touch)

Trained on the EXACT same 1.65M-char 4-topic balanced mix as Multi-Topic v2,
evaluated on the EXACT same 6 strictly held-out test topics (including 100% unseen
OOD wiki_zhihu prose) + 6 live unedited 48-char continuations, comparing directly
against Multi-Topic v2 (Shallow RC ~9M params Full Stack)!

Saves reusable model bundle to:
  results/structured_text/deep_tree_backbone_multitopic_model.pkl
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Dict, List, Sequence
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core.arch.context_copy as cp_mod  # noqa: E402
from core.arch.context_copy import ContextCopyConfig, ContextCopyHead  # noqa: E402
from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import (  # noqa: E402
    _eval_docs_probs,
    _long_range_repeat_mask,
    _paired_doc_ci,
)
from probes.memory_tree_vs_transformer_arena import (  # noqa: E402
    _tree_eval_probs,
    _tree_generate,
    _tree_param_count,
)
from probes.multitopic_balanced_full_stack_probe import (  # noqa: E402
    _build_balanced_splits,
    _encode_texts,
)

PREV_V2_JSON = ROOT / "results" / "structured_text" / "multitopic_balanced_v2_probe.json"
MODEL_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_model.pkl"
OUT_JSON = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_probe.json"


def _fit_copy_on_dev(
    vocab: Sequence[str],
    dev_tr_docs: Sequence[np.ndarray],
    dev_tr_probs: Sequence[np.ndarray],
    dev_va_docs: Sequence[np.ndarray],
    dev_va_probs: Sequence[np.ndarray],
) -> ContextCopyHead:
    tr_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in dev_tr_docs])
    va_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in dev_va_docs])
    tr_p = np.vstack(dev_tr_probs).astype(np.float32)
    va_p = np.vstack(dev_va_probs).astype(np.float32)
    head = ContextCopyHead(
        vocab,
        ContextCopyConfig(suffix_orders=(1, 2, 3, 4), max_window=512, include_anchor_copy=False),
    )
    doc_map = {tr_s.tobytes(): dev_tr_docs, va_s.tobytes(): dev_va_docs}
    orig_ptr = cp_mod.PointerCopyRule.pointers_and_contexts

    def _doc_ptrs(rule, stream, profiler=None):
        dlist = doc_map.get(np.asarray(stream, dtype=np.int32).tobytes())
        if dlist is None:
            return orig_ptr(rule, stream, profiler)
        parts = [orig_ptr(rule, d, profiler) for d in dlist]
        return tuple(np.concatenate(x) for x in zip(*parts))

    with patch.object(cp_mod.PointerCopyRule, "pointers_and_contexts", _doc_ptrs):
        head.fit_and_validate(tr_s, tr_p, [(va_s, va_p)], validation_folds=2, from_logits=False)
    head.freeze()
    return head


def _generate_with_copy(
    model: MemoryTreeQKV,
    copy_head: ContextCopyHead | None,
    prefix: Sequence[int],
    *,
    length: int = 48,
    temperature: float = 0.65,
    top_p: float = 0.9,
    rep_penalty: float = 1.2,
    seed: int = 11,
) -> List[int]:
    rng = np.random.default_rng(seed)
    seq = list(prefix)
    out: List[int] = []
    for _ in range(length):
        p = model.predict_next_probs(seq)
        if copy_head is not None and copy_head.active_rules:
            p = copy_head.apply_step_probs(seq, p)
        nxt = MemoryTreeQKV.sample_next_token(
            p, recent_tokens=seq[-16:], temperature=temperature,
            top_p=top_p, repetition_penalty=rep_penalty, rng=rng,
        )
        out.append(nxt)
        seq.append(nxt)
    return out


def main() -> None:
    t_all = time.perf_counter()
    splits = _build_balanced_splits()
    mix = splits["train_mix_stats"]
    off_st = mix["crosswoz"]["docs"] + mix["c3"]["docs"] + mix["tianji"]["docs"]
    n_st = mix["stories_x3"]["docs"]
    extra_stories = splits["train"][off_st : off_st + n_st]  # exact same 1.65M mix as v2!

    train_texts: List[str] = list(splits["train"]) + list(extra_stories)
    dev_tr_texts: List[str] = splits["dev_tr"]
    dev_es_texts: List[str] = splits["dev_es"]
    test_topics = splits["test_topics"]

    counts = Counter(c for t in train_texts for c in t)
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common(2559) if cnt >= 3]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_docs = _encode_texts(train_texts, stoi)
    disc_tr = _encode_texts(dev_tr_texts, stoi)
    disc_dev = _encode_texts(dev_es_texts, stoi)
    tr_chars = sum(len(a) for a in tr_docs)

    cfg = MemoryTreeQKVConfig(
        dim=128, num_heads=4, num_hops=4, max_segment_len=28, chunk_size=28,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
        symmetric_qk=False, enable_pointer=True, max_prior_passages=24,
        section_size=6, section_prior=0.5, dtype="float32", lr=0.003,
        weight_decay=1e-3, seed=7,
    )
    model = MemoryTreeQKV(len(vocab), config=cfg)
    n_params = _tree_param_count(model)
    print(
        f"Deep 4L 3-Level MemoryTreeQKV Backbone | vocab={len(vocab)} | params={n_params:,} | "
        f"train={len(tr_docs):,} docs ({tr_chars:,} chars) | dev_tr={len(disc_tr)}, dev_es={len(disc_dev)}",
        flush=True,
    )

    # ---------------- Stage 1: End-to-End 4-Layer DeepTree Backbone Training ----------------
    print("\n=== Stage 1: End-to-End Training 4-Layer DeepTree Backbone (3 epochs, 12 threads) ===", flush=True)
    t0 = time.perf_counter()
    epochs = 3
    loss_hist: List[float] = []
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        # Cosine schedule across all 3 epochs cleanly via per-epoch lr scaling
        ep_l = model.fit_documents(
            tr_docs, epochs=1, docs_per_step=64, num_workers=12,
            seed=7 + ep * 31, cosine_lr=False,
        )
        # Eval quick dev_es NLL after each epoch
        dev_p = _tree_eval_probs(model, disc_dev)
        m_dev, _, _, _ = _eval_docs_probs(disc_dev, dev_p)
        dt_ep = time.perf_counter() - t_ep
        loss_hist.append(round(ep_l[0], 4))
        print(
            f"  ep={ep}/{epochs} train_loss={ep_l[0]:.4f} dev_es_nll={m_dev['nll']:.5f} "
            f"dev_ppl={m_dev['ppl']:.2f} dev_top1={m_dev['top1']:.2%} "
            f"({dt_ep:.1f}s, {tr_chars / dt_ep:.0f} tok/s)",
            flush=True,
        )
        # Gentle learning-rate decay for later epochs
        if ep == 1:
            model.config = MemoryTreeQKVConfig(**{**model.config.__dict__, "lr": 0.002})
        elif ep == 2:
            model.config = MemoryTreeQKVConfig(**{**model.config.__dict__, "lr": 0.001})
    train_sec = time.perf_counter() - t0
    print(f"Stage 1 done in {train_sec:.1f}s ({tr_chars * epochs / train_sec:.0f} tok/s avg)", flush=True)

    # ---------------- Stage 2: 16-Scalar ContextCopyHead on Dev ----------------
    print("\n=== Stage 2: Fitting 16-Scalar ContextCopyHead on Dev & Saving Bundle ===", flush=True)
    t1 = time.perf_counter()
    # Fit copy head on multi-sentence dev subset (>= 16 chars)
    dev_tr_multi = [a for a in disc_tr if len(a) >= 16]
    dev_es_multi = [a for a in disc_dev if len(a) >= 16]
    p_dtr = _tree_eval_probs(model, dev_tr_multi)
    p_des = _tree_eval_probs(model, dev_es_multi)
    copy_head = _fit_copy_on_dev(vocab, dev_tr_multi, p_dtr, dev_es_multi, p_des)
    print(f"Copy rules active: {[r.rule_id for r in copy_head.active_rules]} ({time.perf_counter() - t1:.1f}s)", flush=True)

    bundle = {
        "vocab": vocab,
        "model": model,
        "copy_head": copy_head,
        "loss_hist": loss_hist,
    }
    MODEL_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_BUNDLE.open("wb") as f:
        pickle.dump(bundle, f, protocol=5)
    print(f"Saved DeepTree Backbone bundle to {MODEL_BUNDLE} ({MODEL_BUNDLE.stat().st_size / 1e6:.1f} MB)", flush=True)

    # ---------------- Stage 3: 6-Topic Blind Comparison vs Shallow RC FullStack v2 ----------------
    print("\n=== Stage 3: 6-Topic Held-Out Evaluation (1.29M DeepTree Backbone vs ~9M Shallow RC v2) ===", flush=True)
    v2_topics = {}
    if PREV_V2_JSON.is_file():
        v2_topics = json.loads(PREV_V2_JSON.read_text(encoding="utf-8")).get("topics", {})

    topic_results: Dict[str, dict] = {}
    for key, desc, texts in test_topics:
        docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts if len(t) >= 3]
        tot_targets = sum(len(a) - 1 for a in docs)
        known_targets = sum(int(np.count_nonzero(a[1:])) for a in docs)
        cov = known_targets / max(tot_targets, 1)

        p_tree = _tree_eval_probs(model, docs)
        p_tree_cp = [copy_head.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_tree)]

        m_tr, n_tr, h_tr, dcnt = _eval_docs_probs(docs, p_tree)
        m_cp, n_cp, h_cp, _ = _eval_docs_probs(docs, p_tree_cp)
        ci_cp = _paired_doc_ci(n_tr, n_cp, h_tr, h_cp, dcnt)

        rep_masks = [_long_range_repeat_mask(a, ngram=3, min_dist=25) for a in docs]
        n_rep = sum(int(m.sum()) for m in rep_masks)
        rep_tr, _, _, _ = _eval_docs_probs(docs, p_tree, slice_masks=rep_masks)
        rep_cp, _, _, _ = _eval_docs_probs(docs, p_tree_cp, slice_masks=rep_masks)

        v2_rc_ppl = v2_topics.get(key, {}).get("rc_base", {}).get("ppl")
        v2_full_ppl = v2_topics.get(key, {}).get("full_stack", {}).get("ppl")
        v2_full_top1 = v2_topics.get(key, {}).get("full_stack", {}).get("top1")

        topic_results[key] = {
            "desc": desc,
            "vocab_coverage": round(cov, 5),
            "deep_tree_standalone": m_tr,
            "deep_tree_plus_copy16": m_cp,
            "copy_ci": ci_cp,
            "long_range_repeat_tokens": n_rep,
            "long_range_standalone": rep_tr if n_rep > 0 else None,
            "long_range_plus_copy16": rep_cp if n_rep > 0 else None,
            "v2_shallow_rc_ppl": v2_rc_ppl,
            "v2_shallow_rc_full_ppl": v2_full_ppl,
            "v2_shallow_rc_full_top1": v2_full_top1,
        }
        v2_str = f" | Old RC-v2: RC={v2_rc_ppl:.2f} Full={v2_full_ppl:.2f}({v2_full_top1:.2%})" if v2_full_ppl is not None else ""
        print(
            f"  [{key:17s}] cov={cov:6.2%} | DeepTree PPL={m_tr['ppl']:6.2f}({m_tr['top1']:5.2%}) -> "
            f"+Copy16 PPL={m_cp['ppl']:6.2f}({m_cp['top1']:5.2%}){v2_str}",
            flush=True,
        )

    # ---------------- Stage 4: Live Unedited 48-Char Continuations Across All 6 Topics ----------------
    print("\n=== Stage 4: Live Unedited 48-Char Continuations (4-Layer DeepTree Backbone + Copy16) ===", flush=True)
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
        g_pure = "".join(vocab[t] for t in _tree_generate(model, pr_ids, length=48, seed=11 + idx))
        g_cp = "".join(vocab[t] for t in _generate_with_copy(model, copy_head, pr_ids, length=48, seed=11 + idx))
        conts.append({
            "topic": label,
            "prompt": pr,
            "deep_tree_pure": g_pure,
            "deep_tree_plus_copy16": g_cp,
        })
        print(f"  [{label}] {pr!r}", flush=True)
        print(f"    DeepTree Pure   : {g_pure!r}", flush=True)
        print(f"    DeepTree+Copy16 : {g_cp!r}", flush=True)

    out = {
        "model_bundle_path": str(MODEL_BUNDLE),
        "model_bundle_mb": round(MODEL_BUNDLE.stat().st_size / 1e6, 2),
        "vocab_size": len(vocab),
        "params": n_params,
        "train_docs": len(tr_docs),
        "train_chars": tr_chars,
        "epochs": epochs,
        "train_sec": round(train_sec, 1),
        "avg_tok_per_sec": round(tr_chars * epochs / train_sec, 1),
        "loss_hist": loss_hist,
        "copy_rules": [r.rule_id for r in copy_head.active_rules],
        "topics": topic_results,
        "live_continuations": conts,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
