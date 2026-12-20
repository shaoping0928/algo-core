"""2-Cycle Fast-Slow Neuro-Symbolic Co-Evolution + Full 2x2 Ablation (Strictly Aligned Positions).

Fixes P0-1 (exact same intra-document token positions across ALL arms, zero cross-document
"0 -> doc_start" leakage during fitting, validation, gating, or blind testing) and adds
the full P1-5 2x2 orthogonal ablation separating Verified Rule Distillation from KL Replay:

  Arm 0 : Frozen 4.22M d256_13M DeepTree baseline
  Arm 1 : Frozen + Cycle-1 External v2 Rules (exact per-doc eval, 0 extra doc-start tokens!)
  Arm 2a: Naive FT (Hard CE on 56k wiki_fit; NO rules, NO replay)
  Arm 2b: FT + KL Replay ONLY (Hard CE on wiki_fit + frozen KL replay anchor; NO rules!)
  Arm 3a: Rule Soft-Distill ONLY (Rule teacher soft-distill on wiki_fit; NO replay!)
  Arm 3b: Cycle-1 Internalized FULL (Rule teacher soft-distill + KL replay; PURE backbone!)
  Arm 4 : Cycle-1 Internalized FULL + Cycle-2 Wave-2 External Rules (exact per-doc eval!)
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.context_feature_library import FeatureContentGate  # noqa: E402
from core.arch.feature_proposal import FeatureProposalConfig  # noqa: E402
from core.arch.memory_tree_qkv import MemoryTreeQKV  # noqa: E402
from core.arch.semantic_feature_bridge import (  # noqa: E402
    SemanticBridgeConfig,
    SemanticSignalBridge,
    internalize_verified_rules,
)
from probes.coevolution_rule_internalization_probe import (  # noqa: E402
    _eval_5orig_topics,
    _eval_backbone_docs,
    _per_doc_rule_logits,
)
from probes.multitopic_balanced_full_stack_probe import (  # noqa: E402
    _build_balanced_splits,
    _encode_texts,
)
from probes.neuro_symbolic_v2_closed_loop_probe import _run_gpu_arm  # noqa: E402

MODEL_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_d256_13m_model.pkl"
WIKI_PATH = ROOT.parent / "data" / "wiki_zhihu" / "corpus_full.txt"
OUT_JSON = ROOT / "results" / "structured_text" / "coevolution_d256_13m_probe.json"
OUT_C1_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_d256_13m_coevo_c1_model.pkl"


def _eval_rule_docs(
    model: MemoryTreeQKV,
    bridge: SemanticSignalBridge,
    apply_fn,
    docs: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    """Strictly per-document rule evaluation matching ``_eval_backbone_docs`` position-for-position."""
    V = model.vocab_size
    tot_nll = 0.0
    tot_hits = 0
    tot_n = 0
    for d in docs:
        arr = np.asarray(d, dtype=np.int64).reshape(-1)
        if len(arr) < 2:
            continue
        b_lo, _ = bridge.transform_document(model, arr)
        r_lo = apply_fn(arr, b_lo)
        tgts = arr[1:]
        valid = (tgts > 0) & (tgts < V)
        if not np.any(valid):
            continue
        idx = np.flatnonzero(valid)
        y = tgts[idx]
        lo = r_lo[idx].astype(np.float64)
        sh = lo - lo.max(axis=1, keepdims=True)
        ex = np.exp(np.clip(sh, -30.0, 0.0))
        probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        rows = np.arange(len(idx))
        tot_nll += float(-np.sum(np.log(np.maximum(probs[rows, y], 1e-12))))
        tot_hits += int(np.sum(np.argmax(probs, axis=1) == y))
        tot_n += len(idx)
    mean_nll = tot_nll / max(tot_n, 1)
    return {
        "tokens": tot_n,
        "nll": round(mean_nll, 5),
        "ppl": round(float(np.exp(min(mean_nll, 20.0))), 2),
        "top1": round(tot_hits / max(tot_n, 1), 4),
        "hits": tot_hits,
    }


def _eval_base_logits_only(
    model: MemoryTreeQKV,
    docs: Sequence[Sequence[int]],
) -> List[np.ndarray]:
    """Extract per-document frozen teacher probs for hard-CE + KL-replay control (Arm 2b)."""
    out: List[np.ndarray] = []
    for d in docs:
        arr = np.asarray(d, dtype=np.int64).reshape(-1)
        T = len(arr)
        probs = np.zeros((max(T - 1, 0), model.vocab_size), dtype=np.float32)
        if T >= 2:
            raw = model.extract_document_signals(arr)
            if len(raw["q_pos"]) > 0:
                probs[raw["q_pos"]] = raw["probs"]
        out.append(probs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test on tiny slice")
    ap.add_argument("--bundle", type=str, default=str(MODEL_BUNDLE), help="Base model .pkl bundle path")
    ap.add_argument("--lr", type=float, default=0.00018, help="Gentle µP-scaled internalization LR for dim=256")
    ap.add_argument("--epochs", type=int, default=3, help="Internalization / FT epochs")
    args = ap.parse_args()

    t_all = time.perf_counter()
    bundle_p = Path(args.bundle)
    assert bundle_p.is_file(), f"Missing model bundle: {bundle_p}"
    with bundle_p.open("rb") as f:
        bundle = pickle.load(f)
    vocab: List[str] = bundle["vocab"]
    base_model: MemoryTreeQKV = bundle["model"]
    copy_head = bundle.get("copy_head")
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)
    boundary_ids = tuple(stoi[ch] for ch in ("\n", "。", "！", "？") if ch in stoi)
    gate = FeatureContentGate(min_normalized_entropy=0.15, max_top_bucket_share=0.92)

    # 1. Strictly disjoint unseen wiki_zhihu splits (streamed line-by-line)
    need_total = 10_000 if args.smoke else 112_000
    wiki_paras: List[str] = []
    tot_read = 0
    with WIKI_PATH.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.strip()
            if 40 <= len(p) <= 320:
                wiki_paras.append(p)
                tot_read += len(p)
                if tot_read >= need_total:
                    break

    def _take_chars(paras: List[str], start: int, target: int) -> Tuple[List[str], int]:
        out, tot, i = [], 0, start
        while i < len(paras) and tot < target:
            out.append(paras[i])
            tot += len(paras[i])
            i += 1
        return out, i

    if args.smoke:
        w_fit_txt, cur = _take_chars(wiki_paras, 0, 4000)
        w_v1_txt, cur = _take_chars(wiki_paras, cur, 1500)
        w_v2_txt, cur = _take_chars(wiki_paras, cur, 1500)
        w_te_txt, cur = _take_chars(wiki_paras, cur, 2500)
    else:
        w_fit_txt, cur = _take_chars(wiki_paras, 0, 56000)
        w_v1_txt, cur = _take_chars(wiki_paras, cur, 12000)
        w_v2_txt, cur = _take_chars(wiki_paras, cur, 12000)
        w_te_txt, cur = _take_chars(wiki_paras, cur, 28000)

    w_fit = _encode_texts(w_fit_txt, stoi)
    w_v1 = _encode_texts(w_v1_txt, stoi)
    w_v2 = _encode_texts(w_v2_txt, stoi)
    w_te = _encode_texts(w_te_txt, stoi)

    # 2. Original 5-topic blind tests + separate OOD wiki_test_100k.txt + balanced dev_tr replay pool
    splits = _build_balanced_splits()
    dev_tr_docs = _encode_texts(splits["dev_tr"], stoi)
    rng_r = np.random.default_rng(19)
    n_rep = 80 if args.smoke else 700
    r_idx = rng_r.choice(len(dev_tr_docs), size=min(n_rep, len(dev_tr_docs)), replace=False)
    replay_docs = [dev_tr_docs[int(i)] for i in r_idx]

    orig_test_docs: Dict[str, List[np.ndarray]] = {}
    ood_prose_docs: List[np.ndarray] = []
    cap_eval = 15 if args.smoke else 120
    for key, _, texts in splits["test_topics"]:
        enc = [np.array([stoi.get(c, 0) for c in t], dtype=np.int64) for t in texts[:cap_eval] if len(t) >= 3]
        if key == "wiki_zhihu_prose":
            ood_prose_docs = enc
        else:
            orig_test_docs[key] = enc

    n_epochs = 1 if args.smoke else int(args.epochs)
    print(
        f"Co-Evolution 2x2 Ablation ({bundle_p.name}, V={V}, smoke={args.smoke}) | "
        f"wiki_fit={len(w_fit)} ({sum(len(d) for d in w_fit):,}c) | "
        f"replay={len(replay_docs)} ({sum(len(d) for d in replay_docs):,}c) | "
        f"wiki_te={len(w_te)} ({sum(len(d) for d in w_te):,}c) | ood_prose={len(ood_prose_docs)}",
        flush=True,
    )

    # =========================================================================
    # ARM 0: Frozen Base Backbone
    # =========================================================================
    m0_wiki = _eval_backbone_docs(base_model, w_te)
    m0_prose = _eval_backbone_docs(base_model, ood_prose_docs)
    m0_orig = _eval_5orig_topics(base_model, orig_test_docs)
    print(
        f"\n[Arm 0: Frozen Base] tok={m0_wiki['tokens']} | wiki_qa PPL={m0_wiki['ppl']:.2f} ({m0_wiki['top1']:.2%}) | "
        f"ood_prose PPL={m0_prose['ppl']:.2f} ({m0_prose['top1']:.2%}) | "
        f"5-Orig PPL={m0_orig['_overall_5orig']['ppl']:.2f} ({m0_orig['_overall_5orig']['top1']:.2%})",
        flush=True,
    )

    # =========================================================================
    # ARM 1: Cycle 1 (Fast -> Slow) External v2 Rules (STRICTLY aligned positions!)
    # =========================================================================
    t1 = time.perf_counter()
    bridge1 = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=12 if args.smoke else 32,
        n_topic_concepts=8 if args.smoke else 16,
        n_memory_concepts=8 if args.smoke else 16,
        residual_guided_split=True,
        min_split_count=16 if args.smoke else 64,
        seed=13,
    )).fit(base_model, w_fit, vocab=vocab, record_examples=False)
    wf_s1, wf_l1, wf_sig1, wf_t1 = bridge1.pack_documents_stream(base_model, w_fit, return_targets=True)
    wv1_s1, wv1_l1, wv1_sig1, wv1_t1 = bridge1.pack_documents_stream(base_model, w_v1, return_targets=True)
    wv2_s1, wv2_l1, wv2_sig1, wv2_t1 = bridge1.pack_documents_stream(base_model, w_v2, return_targets=True)
    prov1 = bridge1.make_live_provider(
        base_model, precomputed=[(wf_s1, wf_sig1), (wv1_s1, wv1_sig1), (wv2_s1, wv2_sig1)],
    )
    pcfg1 = FeatureProposalConfig(
        max_offset=6, max_primitive_proposals=6 if args.smoke else 8, max_compositions=2 if args.smoke else 4,
        max_bucket_count=1024, include_zero_offset=True, include_symbol_classes=True,
        include_anchor_features=True, max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
        pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
        external_signals=bridge1.signal_specs(), external_signal_lags=(0, 1),
    )
    res1 = _run_gpu_arm(
        "Cycle1_External_Rules", vocab, boundary_ids,
        wf_s1, wf_l1, wv1_s1, wv1_l1, wv2_s1, wv2_l1,
        prov1, pcfg1, support_shrinkage=4.0, use_entropy_gate=True,
        fit_targets=wf_t1, val1_targets=wv1_t1, val2_targets=wv2_t1,
    )
    m1_wiki = _eval_rule_docs(base_model, bridge1, res1["apply_fn"], w_te)
    assert m1_wiki["tokens"] == m0_wiki["tokens"], f"Token count mismatch Arm1 vs Arm0: {m1_wiki['tokens']} vs {m0_wiki['tokens']}"
    print(
        f"[Arm 1: Cycle1 External v2 Rules] ({time.perf_counter()-t1:.1f}s) tok={m1_wiki['tokens']} prom={res1['n_promoted']} gate={res1['gate_params']} | "
        f"wiki_qa PPL={m1_wiki['ppl']:.2f} ({m1_wiki['top1']:.2%}, {m1_wiki['hits']-m0_wiki['hits']:+d} hits)",
        flush=True,
    )
    for r in res1["promoted_rules"]:
        print(f"      + {r['expression']} (buckets={r['buckets']}, v1={r['v1_gain']:+.5f}, v2={r['v2_gain']:+.5f})", flush=True)

    # Precompute rule teacher logits for w_fit (reused by Arm 3a & Arm 3b)
    rule_teacher_logits = _per_doc_rule_logits(base_model, bridge1, res1["apply_fn"], w_fit)

    # =========================================================================
    # ARM 2a: Naive FT (Hard CE on wiki_fit; NO rules, NO replay)
    # =========================================================================
    t2a = time.perf_counter()
    m_naive = copy.deepcopy(base_model)
    m_naive.config = replace(m_naive.config, lr=float(args.lr))
    naive_hist = m_naive.fit_documents(
        w_fit, epochs=n_epochs, docs_per_step=32, max_tokens_per_step=2048,
        seed=17, cosine_lr=True, use_gpu=True,
    )
    m2a_wiki = _eval_backbone_docs(m_naive, w_te)
    m2a_prose = _eval_backbone_docs(m_naive, ood_prose_docs)
    m2a_orig = _eval_5orig_topics(m_naive, orig_test_docs)
    f_2a = m2a_orig["_overall_5orig"]["nll"] - m0_orig["_overall_5orig"]["nll"]
    print(
        f"[Arm 2a: Naive FT (NoRules / NoReplay)] ({time.perf_counter()-t2a:.1f}s) | "
        f"wiki_qa PPL={m2a_wiki['ppl']:.2f} ({m2a_wiki['top1']:.2%}, {m2a_wiki['hits']-m0_wiki['hits']:+d}) | "
        f"ood_prose PPL={m2a_prose['ppl']:.2f} | 5-Orig PPL={m2a_orig['_overall_5orig']['ppl']:.2f} (ΔNLL={f_2a:+.5f})",
        flush=True,
    )

    # =========================================================================
    # ARM 2b: Hard-CE FT + KL Replay ONLY (NO rules! — isolates Replay effect)
    # =========================================================================
    t2b = time.perf_counter()
    m_rep_only = copy.deepcopy(base_model)
    rep_only_stats = internalize_verified_rules(
        m_rep_only,
        w_fit,
        rule_teacher_logits,  # unused because adapt_soft_weight=0.0!
        is_logits=True,
        replay_docs=replay_docs,
        adapt_soft_weight=0.0,
        replay_soft_weight=0.90,
        epochs=n_epochs,
        lr=float(args.lr),
        docs_per_step=32,
        max_tokens_per_step=2048,
        use_gpu=True,
        seed=17,
    )
    m2b_wiki = _eval_backbone_docs(m_rep_only, w_te)
    m2b_prose = _eval_backbone_docs(m_rep_only, ood_prose_docs)
    m2b_orig = _eval_5orig_topics(m_rep_only, orig_test_docs)
    f_2b = m2b_orig["_overall_5orig"]["nll"] - m0_orig["_overall_5orig"]["nll"]
    print(
        f"[Arm 2b: Hard-CE FT + KL Replay ONLY (NoRules)] ({time.perf_counter()-t2b:.1f}s) | "
        f"wiki_qa PPL={m2b_wiki['ppl']:.2f} ({m2b_wiki['top1']:.2%}, {m2b_wiki['hits']-m0_wiki['hits']:+d}) | "
        f"ood_prose PPL={m2b_prose['ppl']:.2f} | 5-Orig PPL={m2b_orig['_overall_5orig']['ppl']:.2f} (ΔNLL={f_2b:+.5f})",
        flush=True,
    )

    # =========================================================================
    # ARM 3a: Rule Soft-Distillation ONLY (NO replay! — isolates Rule-Distill effect)
    # =========================================================================
    t3a = time.perf_counter()
    m_rule_only = copy.deepcopy(base_model)
    rule_only_stats = internalize_verified_rules(
        m_rule_only,
        w_fit,
        rule_teacher_logits,
        is_logits=True,
        replay_docs=(),
        adapt_soft_weight=0.65,
        replay_soft_weight=0.0,
        epochs=n_epochs,
        lr=float(args.lr),
        docs_per_step=32,
        max_tokens_per_step=2048,
        use_gpu=True,
        seed=17,
    )
    m3a_wiki = _eval_backbone_docs(m_rule_only, w_te)
    m3a_prose = _eval_backbone_docs(m_rule_only, ood_prose_docs)
    m3a_orig = _eval_5orig_topics(m_rule_only, orig_test_docs)
    f_3a = m3a_orig["_overall_5orig"]["nll"] - m0_orig["_overall_5orig"]["nll"]
    print(
        f"[Arm 3a: Rule Soft-Distill ONLY (NoReplay)] ({time.perf_counter()-t3a:.1f}s) | "
        f"wiki_qa PPL={m3a_wiki['ppl']:.2f} ({m3a_wiki['top1']:.2%}, {m3a_wiki['hits']-m0_wiki['hits']:+d}) | "
        f"ood_prose PPL={m3a_prose['ppl']:.2f} | 5-Orig PPL={m3a_orig['_overall_5orig']['ppl']:.2f} (ΔNLL={f_3a:+.5f})",
        flush=True,
    )

    # =========================================================================
    # ARM 3b: Cycle-1 Internalized FULL (Rule Soft-Distill + KL Replay; PURE backbone)
    # =========================================================================
    t3b = time.perf_counter()
    m_coevo = copy.deepcopy(base_model)
    intern_stats = internalize_verified_rules(
        m_coevo,
        w_fit,
        rule_teacher_logits,
        is_logits=True,
        replay_docs=replay_docs,
        adapt_soft_weight=0.65,
        replay_soft_weight=0.90,
        epochs=n_epochs,
        lr=float(args.lr),
        docs_per_step=32,
        max_tokens_per_step=2048,
        use_gpu=True,
        seed=17,
    )
    m3b_wiki = _eval_backbone_docs(m_coevo, w_te)
    m3b_prose = _eval_backbone_docs(m_coevo, ood_prose_docs)
    m3b_orig = _eval_5orig_topics(m_coevo, orig_test_docs)
    f_3b = m3b_orig["_overall_5orig"]["nll"] - m0_orig["_overall_5orig"]["nll"]
    print(
        f"[Arm 3b: Cycle1 Internalized FULL (RuleDistill+Replay)] ({time.perf_counter()-t3b:.1f}s) | "
        f"wiki_qa PPL={m3b_wiki['ppl']:.2f} ({m3b_wiki['top1']:.2%}, {m3b_wiki['hits']-m0_wiki['hits']:+d}) | "
        f"ood_prose PPL={m3b_prose['ppl']:.2f} | 5-Orig PPL={m3b_orig['_overall_5orig']['ppl']:.2f} (ΔNLL={f_3b:+.5f})",
        flush=True,
    )

    # =========================================================================
    # ARM 4: Cycle-2 Wave-2 External Rules on Internalized Backbone (STRICTLY aligned!)
    # =========================================================================
    t4 = time.perf_counter()
    bridge2 = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=12 if args.smoke else 32,
        n_topic_concepts=8 if args.smoke else 16,
        n_memory_concepts=8 if args.smoke else 16,
        residual_guided_split=True,
        min_split_count=16 if args.smoke else 64,
        seed=41,
    )).fit(m_coevo, w_fit, vocab=vocab, record_examples=False)
    wf_s2, wf_l2, wf_sig2, wf_t2 = bridge2.pack_documents_stream(m_coevo, w_fit, return_targets=True)
    wv1_s2, wv1_l2, wv1_sig2, wv1_t2 = bridge2.pack_documents_stream(m_coevo, w_v1, return_targets=True)
    wv2_s2, wv2_l2, wv2_sig2, wv2_t2 = bridge2.pack_documents_stream(m_coevo, w_v2, return_targets=True)
    prov2 = bridge2.make_live_provider(
        m_coevo, precomputed=[(wf_s2, wf_sig2), (wv1_s2, wv1_sig2), (wv2_s2, wv2_sig2)],
    )
    pcfg2 = FeatureProposalConfig(
        max_offset=6, max_primitive_proposals=6 if args.smoke else 8, max_compositions=2 if args.smoke else 4,
        max_bucket_count=1024, include_zero_offset=True, include_symbol_classes=True,
        include_anchor_features=True, max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
        pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
        external_signals=bridge2.signal_specs(), external_signal_lags=(0, 1),
    )
    res2 = _run_gpu_arm(
        "Cycle2_Wave2_Rules", vocab, boundary_ids,
        wf_s2, wf_l2, wv1_s2, wv1_l2, wv2_s2, wv2_l2,
        prov2, pcfg2, support_shrinkage=4.0, use_entropy_gate=True,
        fit_targets=wf_t2, val1_targets=wv1_t2, val2_targets=wv2_t2,
    )
    m4_wiki = _eval_rule_docs(m_coevo, bridge2, res2["apply_fn"], w_te)
    assert m4_wiki["tokens"] == m0_wiki["tokens"], f"Token count mismatch Arm4 vs Arm0: {m4_wiki['tokens']} vs {m0_wiki['tokens']}"
    print(
        f"[Arm 4: Cycle2 Wave-2 External Rules] ({time.perf_counter()-t4:.1f}s) tok={m4_wiki['tokens']} prom={res2['n_promoted']} gate={res2['gate_params']} | "
        f"wiki_qa PPL={m4_wiki['ppl']:.2f} ({m4_wiki['top1']:.2%}, {m4_wiki['hits']-m0_wiki['hits']:+d} vs Base, {m4_wiki['hits']-m3b_wiki['hits']:+d} vs C1)",
        flush=True,
    )
    for r in res2["promoted_rules"]:
        print(f"      + {r['expression']} (buckets={r['buckets']}, v1={r['v1_gain']:+.5f}, v2={r['v2_gain']:+.5f})", flush=True)

    # Full 2x2 Per-Topic Retention Summary
    print("\n=== 2x2 Ablation Per-Topic Retention & OOD Summary ===", flush=True)
    for key in orig_test_docs:
        print(
            f"  [{key:17s}] Base={m0_orig[key]['ppl']:6.2f} | "
            f"NaiveFT={m2a_orig[key]['ppl']:6.2f} | "
            f"FT+Rep={m2b_orig[key]['ppl']:6.2f} | "
            f"RuleOnly={m3a_orig[key]['ppl']:6.2f} | "
            f"Rule+Rep={m3b_orig[key]['ppl']:6.2f}",
            flush=True,
        )
    print(
        f"  [{'_overall_5orig':17s}] Base={m0_orig['_overall_5orig']['ppl']:6.2f} | "
        f"NaiveFT={m2a_orig['_overall_5orig']['ppl']:6.2f} | "
        f"FT+Rep={m2b_orig['_overall_5orig']['ppl']:6.2f} | "
        f"RuleOnly={m3a_orig['_overall_5orig']['ppl']:6.2f} | "
        f"Rule+Rep={m3b_orig['_overall_5orig']['ppl']:6.2f}",
        flush=True,
    )
    print(
        f"  [{'ood_wiki_prose':17s}] Base={m0_prose['ppl']:6.2f} | "
        f"NaiveFT={m2a_prose['ppl']:6.2f} | "
        f"FT+Rep={m2b_prose['ppl']:6.2f} | "
        f"RuleOnly={m3a_prose['ppl']:6.2f} | "
        f"Rule+Rep={m3b_prose['ppl']:6.2f}",
        flush=True,
    )

    if not args.smoke:
        with OUT_C1_BUNDLE.open("wb") as f:
            pickle.dump({"vocab": vocab, "model": m_coevo, "copy_head": copy_head}, f, protocol=5)
        out = {
            "base_bundle": str(bundle_p),
            "c1_bundle": str(OUT_C1_BUNDLE),
            "lr": float(args.lr),
            "epochs": n_epochs,
            "aligned_wiki_qa_tokens": m0_wiki["tokens"],
            "arm0_frozen": {"wiki_qa": m0_wiki, "ood_prose": m0_prose, "orig_5": m0_orig},
            "arm1_cycle1_ext": {
                "wiki_qa": m1_wiki,
                "n_promoted": res1["n_promoted"],
                "gate_params": res1["gate_params"],
                "promoted_rules": res1["promoted_rules"],
            },
            "arm2a_naive_ft": {
                "wiki_qa": m2a_wiki, "ood_prose": m2a_prose, "orig_5": m2a_orig,
                "forgetting_delta_nll": round(f_2a, 5),
                "loss_hist": [round(x, 4) for x in naive_hist],
            },
            "arm2b_ft_replay_only": {
                "wiki_qa": m2b_wiki, "ood_prose": m2b_prose, "orig_5": m2b_orig,
                "forgetting_delta_nll": round(f_2b, 5),
                "intern_stats": rep_only_stats,
            },
            "arm3a_rule_distill_only": {
                "wiki_qa": m3a_wiki, "ood_prose": m3a_prose, "orig_5": m3a_orig,
                "forgetting_delta_nll": round(f_3a, 5),
                "intern_stats": rule_only_stats,
            },
            "arm3b_coevo_c1_full": {
                "wiki_qa": m3b_wiki, "ood_prose": m3b_prose, "orig_5": m3b_orig,
                "forgetting_delta_nll": round(f_3b, 5),
                "intern_stats": intern_stats,
            },
            "arm4_coevo_c2_wave2": {
                "wiki_qa": m4_wiki,
                "n_promoted": res2["n_promoted"],
                "gate_params": res2["gate_params"],
                "promoted_rules": res2["promoted_rules"],
            },
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved {OUT_C1_BUNDLE} & {OUT_JSON} (total {out['elapsed_sec']}s)", flush=True)
    else:
        print(f"\nSmoke test PASSED cleanly in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
