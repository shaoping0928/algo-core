"""Save complete bundled CrossWOZ Full-Stack Model (RC + 3-Level MemoryTreeQKV +
ContextFeature + ContextCopyHead) and evaluate zero-shot cross-topic transfer
across 6 distinct Chinese text domains:

  1. crosswoz_test    : In-domain multi-turn Beijing travel/dining/hotel dialogue
  2. c3_val           : Open daily-life multi-turn dialogue (shopping/work/family)
  3. stories          : Elementary graded narrative stories (non-dialogue)
  4. tianji_etiquette : Social etiquette & workplace advice QA
  5. simple           : Short everyday standalone Chinese sentences
  6. wiki_zhihu       : Complex open-domain prose / tech / encyclopedia

Also runs unedited 48-char open-loop continuations on 6 diverse topic prompts
to directly observe how the CrossWOZ-trained system generalizes (or over-anchors
to its training domain) on unseen topics.
"""
from __future__ import annotations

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
DATA_DIR = Path(r"C:\workspace\code\data")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core.arch.context_copy as cp_mod  # noqa: E402
from core.arch.context_copy import ContextCopyConfig, ContextCopyHead  # noqa: E402
from core.arch.context_features import ContextFeatureConfig  # noqa: E402
from core.arch.contextual_symbol import ContextualSymbolConfig, ContextualSymbolModel  # noqa: E402
from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig  # noqa: E402
from core.arch.verified_memory import VerifiedMemoryConfig  # noqa: E402
import probes.wiki_zhihu_text_probe as wiki  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import (  # noqa: E402
    _batch_rc_logits,
    _encode,
    _eval_docs_probs,
    _load_jsonl,
    _long_range_repeat_mask,
    _paired_doc_ci,
)

RC_CACHE = ROOT / "results" / "structured_text" / "crosswoz_full_rc_192.pkl"
FULL_BUNDLE = ROOT / "results" / "structured_text" / "crosswoz_full_stack_model.pkl"
OUT_JSON = ROOT / "results" / "structured_text" / "crosswoz_cross_topic_eval.json"


def _build_or_load_bundle() -> Tuple[List[str], ContextualSymbolModel, ContextCopyHead, float]:
    """Load saved full-stack bundle, or assemble & save it from cached RC checkpoint."""
    if FULL_BUNDLE.is_file():
        with FULL_BUNDLE.open("rb") as f:
            bundle = pickle.load(f)
        print(f"Loaded full-stack bundle from {FULL_BUNDLE}", flush=True)
        return bundle["vocab"], bundle["wrapper"], bundle["copy_no_tree"], bundle["cw_no_tree"]

    assert RC_CACHE.is_file(), f"Missing cached RC checkpoint: {RC_CACHE}"
    t0 = time.perf_counter()
    with RC_CACHE.open("rb") as f:
        vocab, rc = pickle.load(f)
    stoi = {ch: i for i, ch in enumerate(vocab)}
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    dev_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_dev.jsonl")
    tr_docs = _encode(tr_rows, stoi)
    dev_docs = _encode(dev_rows, stoi)
    disc_tr, disc_dev = dev_docs[:350], dev_docs[350:]

    print(f"Loaded RC ({len(vocab)} vocab) in {time.perf_counter() - t0:.1f}s; building ContextFeature...", flush=True)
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

    cw_no_tree = 0.25
    cw_full = 0.25

    print("Training 3-level residual MemoryTreeQKV (dim=64, 3 hops, 12 threads)...", flush=True)
    tree_cfg = MemoryTreeQKVConfig(
        dim=64, num_heads=4, num_hops=3, max_segment_len=28, chunk_size=28,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=False, symmetric_qk=True, enable_pointer=True,
        residual_zero_init=True, max_prior_passages=24, section_size=6,
        section_prior=0.5, dtype="float32", lr=0.003, weight_decay=2e-3, seed=7,
    )
    tree = MemoryTreeQKV(len(vocab), config=tree_cfg)
    tree.params["b_ptr_gate"][0] = np.float32(-3.0)
    best_dev = float("inf")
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
        m_dev, _, _, _ = _eval_docs_probs(disc_dev, dev_tp)
        print(f"  tree ep={ep} dev_nll={m_dev['nll']:.5f} top1={m_dev['top1']:.2%}", flush=True)
        if m_dev["nll"] < best_dev - 1e-5:
            best_dev = m_dev["nll"]
            best_params = {k: v.copy() for k, v in tree.params.items()}
            best_ep = ep
        elif ep >= best_ep + 2:
            break
    if best_params is not None:
        tree.params = best_params
    wrapper.memory_tree = tree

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

    tr_rc_ctx = [(1.0 - cw_no_tree) * wiki._softmax(bl) + cw_no_tree * c for bl, c in zip(disc_tr_logits, disc_tr_ctx)]
    dev_rc_ctx = [(1.0 - cw_no_tree) * p + cw_no_tree * c for p, c in zip(dev_rc_probs, disc_dev_ctx)]
    copy_no_tree = _fit_copy(tr_rc_ctx, dev_rc_ctx)

    tr_tree_p = []
    for a, bl in zip(disc_tr, disc_tr_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        tr_tree_p.append(bp)
    dev_tree_p = []
    for a, bl in zip(disc_dev, disc_dev_logits):
        bp = wiki._softmax(bl).astype(np.float64)
        tp, qp = tree.predict_document_probs(a, base_logits=bl)
        if len(qp) > 0:
            bp[qp] = tp
        dev_tree_p.append(bp)
    tr_full_ctx = [(1.0 - cw_full) * p + cw_full * c for p, c in zip(tr_tree_p, disc_tr_ctx)]
    dev_full_ctx = [(1.0 - cw_full) * p + cw_full * c for p, c in zip(dev_tree_p, disc_dev_ctx)]
    copy_full = _fit_copy(tr_full_ctx, dev_full_ctx)
    wrapper.copy_head = copy_full

    bundle = {
        "vocab": vocab,
        "wrapper": wrapper,
        "copy_no_tree": copy_no_tree,
        "cw_no_tree": cw_no_tree,
        "cw_full": cw_full,
        "best_tree_epoch": best_ep,
    }
    with FULL_BUNDLE.open("wb") as f:
        pickle.dump(bundle, f, protocol=5)
    print(f"Saved complete full-stack model bundle to {FULL_BUNDLE} ({FULL_BUNDLE.stat().st_size / 1e6:.1f} MB)", flush=True)
    return vocab, wrapper, copy_no_tree, cw_no_tree


def _load_topics() -> List[Tuple[str, str, List[str]]]:
    topics: List[Tuple[str, str, List[str]]] = []

    # 1. CrossWOZ test (in-domain)
    cw_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")[:120]
    topics.append(("crosswoz_test", "同域：旅游/餐馆/酒店多轮对话", [r["text"] for r in cw_rows]))

    # 2. C3 dev (daily-life multi-turn dialogue)
    c3_rows = _load_jsonl(REAL_ZH / "dialogues" / "c3_dev.jsonl")[:350]
    topics.append(("c3_daily", "异域对话：日常口语/工作/购物/家庭", [r["text"] for r in c3_rows]))

    # 3. Stories (elementary graded narrative stories)
    st_rows = _load_jsonl(REAL_ZH / "stories.jsonl")
    topics.append(("stories", "异域叙事：小学分级短故事", [r["text"] for r in st_rows]))

    # 4. Tianji etiquette (social etiquette / workplace QA)
    tj_path = DATA_DIR / "tianji" / "tianji-etiquette-chinese-v0.1.json"
    if tj_path.is_file():
        tj_raw = json.loads(tj_path.read_text(encoding="utf-8"))
        tj_texts = []
        for item in tj_raw[:150]:
            conv = item.get("conversation", [])
            turns = []
            for turn in conv:
                if turn.get("input"):
                    turns.append(str(turn["input"]).strip())
                if turn.get("output"):
                    turns.append(str(turn["output"]).strip())
            txt = "\n".join(turns)
            if len(txt) >= 20:
                tj_texts.append(txt[:500])
        topics.append(("tianji_etiquette", "异域问答：人情世故/职场礼仪", tj_texts))

    # 5. Simple everyday standalone sentences
    sm_rows = _load_jsonl(REAL_ZH / "simple.jsonl")[:1500]
    topics.append(("simple_sentences", "异域短句：日常简短陈述句", [r["text"] for r in sm_rows]))

    # 6. Wiki/Zhihu prose (complex open-domain text)
    wk_path = DATA_DIR / "wiki_test_100k.txt"
    if wk_path.is_file():
        raw_wk = wk_path.read_text(encoding="utf-8", errors="ignore")
        chunks = [raw_wk[i : i + 360].strip() for i in range(0, min(len(raw_wk), 360 * 90), 360)]
        chunks = [c for c in chunks if len(c) >= 40]
        topics.append(("wiki_zhihu_prose", "高熵复杂文：知乎评测/科普长文", chunks))

    return topics


def main() -> None:
    t_all = time.perf_counter()
    vocab, wrapper, copy_no_tree, cw_no_tree = _build_or_load_bundle()
    stoi = {ch: i for i, ch in enumerate(vocab)}
    rc = wrapper.model
    tree = wrapper.memory_tree
    copy_full = wrapper.copy_head
    cw_full = wrapper.config.context_weight
    assert tree is not None and copy_full is not None

    topics = _load_topics()
    topic_results: Dict[str, dict] = {}

    print("\n=== Zero-Shot Cross-Topic Transfer Evaluation (CrossWOZ-Trained Full Stack) ===", flush=True)
    for key, desc, texts in topics:
        docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts if len(t) >= 3]
        tot_targets = sum(len(a) - 1 for a in docs)
        known_targets = sum(int(np.count_nonzero(a[1:])) for a in docs)
        cov = known_targets / max(tot_targets, 1)

        logits = _batch_rc_logits(rc, docs)
        ctx_p = [wrapper.context_features.probabilities(a) for a in docs]

        p_rc = [wiki._softmax(bl).astype(np.float64) for bl in logits]
        p_rc_ctx = [(1.0 - cw_no_tree) * p + cw_no_tree * c for p, c in zip(p_rc, ctx_p)]
        p_rc_ctx_copy = [copy_no_tree.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_rc_ctx)]

        p_tree = []
        for a, bl in zip(docs, logits):
            bp = wiki._softmax(bl).astype(np.float64)
            tp, qp = tree.predict_document_probs(a, base_logits=bl)
            if len(qp) > 0:
                bp[qp] = tp
            p_tree.append(bp)
        p_full_ctx = [(1.0 - cw_full) * p + cw_full * c for p, c in zip(p_tree, ctx_p)]
        p_full = [copy_full.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_full_ctx)]

        rep_masks = [_long_range_repeat_mask(a, ngram=3, min_dist=25) for a in docs]
        n_rep = sum(int(m.sum()) for m in rep_masks)

        m_rc, n_rc, h_rc, dcnt = _eval_docs_probs(docs, p_rc)
        m_tr, n_tr, h_tr, _ = _eval_docs_probs(docs, p_tree)
        m_cc, n_cc, h_cc, _ = _eval_docs_probs(docs, p_rc_ctx_copy)
        m_fl, n_fl, h_fl, _ = _eval_docs_probs(docs, p_full)

        rep_rc, _, _, _ = _eval_docs_probs(docs, p_rc, slice_masks=rep_masks)
        rep_fl, _, _, _ = _eval_docs_probs(docs, p_full, slice_masks=rep_masks)

        ci_full_vs_rc = _paired_doc_ci(n_rc, n_fl, h_rc, h_fl, dcnt)
        ci_full_vs_cc = _paired_doc_ci(n_cc, n_fl, h_cc, h_fl, dcnt)

        topic_results[key] = {
            "desc": desc,
            "docs": len(docs),
            "known_targets": known_targets,
            "vocab_coverage": round(cov, 5),
            "rc_base": m_rc,
            "rc_plus_tree": m_tr,
            "rc_plus_ctx_copy": m_cc,
            "full_stack": m_fl,
            "long_range_repeat_tokens": n_rep,
            "long_range_rc": rep_rc if n_rep > 0 else None,
            "long_range_full": rep_fl if n_rep > 0 else None,
            "ci_full_vs_rc": ci_full_vs_rc,
            "ci_full_vs_rc_ctx_copy": ci_full_vs_cc,
        }
        rep_str = (
            f" | Repeat({n_rep}): RC PPL={rep_rc['ppl']:.2f}({rep_rc['top1']:.1%}) -> Full PPL={rep_fl['ppl']:.2f}({rep_fl['top1']:.1%})"
            if n_rep > 20 else ""
        )
        print(
            f"  [{key:17s}] cov={cov:6.2%} | RC PPL={m_rc['ppl']:6.2f}({m_rc['top1']:5.2%}) -> "
            f"RC+Ctx+Copy PPL={m_cc['ppl']:6.2f}({m_cc['top1']:5.2%}) -> "
            f"Full PPL={m_fl['ppl']:6.2f}({m_fl['top1']:5.2%}) "
            f"[dNLL vs RC={ci_full_vs_rc['nll_gain']:+.4f}, vs CC={ci_full_vs_cc['nll_gain']:+.4f}]{rep_str}",
            flush=True,
        )

    # ---------------- Live Unedited 48-Char Continuations Across 6 Diverse Topics ----------------
    print("\n=== Live Unedited 48-Char Continuations Across 6 Diverse Topics ===", flush=True)
    rc.gpu = None
    live_prompts = [
        ("旅游订店（同域）", "你好，麻烦帮我推荐一个门票免费、评分4.5分以上的景点。\n"),
        ("日常买菜砍价（C3）", "香蕉四块五一斤太贵了，便宜点儿!早市上才卖三块八。\n"),
        ("职场工作聊天（C3）", "听说你们公司要派你去南方工作?\n"),
        ("小学短故事（Stories）", "从前有一只小猫，它非常喜欢去河边钓鱼。有一天早晨，小猫提着桶来到河边，"),
        ("人情礼仪问答（Tianji）", "饭局上给领导敬酒时怎么说？\n"),
        ("科技评测长文（Wiki/Zhihu）", "回到一开始的对比视频，这款新车的隔音和底盘表现都很不错，"),
    ]
    conts = []
    for idx, (label, pr) in enumerate(live_prompts):
        pr_ids = [stoi.get(c, 0) for c in pr]
        unk_cnt = sum(1 for t in pr_ids if t == 0)
        wrapper.copy_head = copy_full
        wrapper.reconfigure(ContextualSymbolConfig(
            context=wrapper.config.context, memory=wrapper.config.memory, context_weight=cw_full,
        ))
        gen_full = "".join(vocab[t] for t in wrapper.generate(
            pr_ids, length=48, temperature=0.65, top_k=24, rep_penalty=1.2,
            seed=11 + idx, use_context=True, use_memory=False, use_memory_tree=True, use_copy_head=True,
        ))
        gen_rc = "".join(vocab[t] for t in wrapper.generate(
            pr_ids, length=48, temperature=0.65, top_k=24, rep_penalty=1.2,
            seed=11 + idx, use_context=True, use_memory=False, use_memory_tree=False, use_copy_head=False,
        ))
        conts.append({
            "topic": label,
            "prompt": pr,
            "prompt_unk_chars": unk_cnt,
            "rc_plus_ctx": gen_rc,
            "full_stack": gen_full,
        })
        print(f"  [{label}] (prompt <UNK>={unk_cnt}) {pr!r}", flush=True)
        print(f"    RC+Ctx    : {gen_rc!r}", flush=True)
        print(f"    FullStack : {gen_full!r}", flush=True)

    result = {
        "model_bundle_path": str(FULL_BUNDLE),
        "model_bundle_mb": round(FULL_BUNDLE.stat().st_size / 1e6, 2),
        "rc_checkpoint_path": str(RC_CACHE),
        "vocab_size": len(vocab),
        "topics": topic_results,
        "live_continuations": conts,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
