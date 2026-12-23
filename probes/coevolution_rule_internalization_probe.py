"""2-Cycle Fast-Slow Co-Evolution Probe: Verified Rule Internalization + Wave-2 Discovery.

Closes the FULL bidirectional Fast-Intuition (MemoryTreeQKV) <-> Slow-Rule
(SemanticSignalBridge + FeatureProposalEngine + SparseFeatureFactorHead) loop:

  Cycle 1 (Fast -> Slow): Frozen 1.29M DeepTree extracts causal semantic features
    on unseen ``wiki_zhihu`` (56k fit / 24k 2-fold val / 28k blind test) ->
    discovers & verifies v2 Neuro-Symbolic rules (12 rules, GPU 62x).
  Cycle 1 (Slow -> Fast): ``internalize_verified_rules`` distills the EB-shrunk,
    2-fold-validated rule teacher distributions + original-domain KL replay anchor
    back into ``DeepTree`` fast weights on OpenCL GPU -> tested with ZERO external
    rule tables on BOTH unseen ``wiki_zhihu`` AND all 5 original multi-topic tests!
  Cycle 2 (Fast -> Slow again): Re-runs residual-driven semantic concept splitting
    and rule discovery on top of the Cycle-1 Internalized DeepTree to test whether
    freeing the rule budget uncovers a deeper second wave of rules!

Compares all 5 strictly zero-leakage arms:
  Arm 0: Original Frozen 1.29M DeepTree 9ep
  Arm 1: Frozen DeepTree + Cycle-1 External v2 Rules
  Arm 2: Naive Fine-Tuning on wiki_zhihu (no rules, no replay — forgetting baseline)
  Arm 3: Cycle-1 Internalized DeepTree (PURE backbone, ZERO external rules!)
  Arm 4: Cycle-1 Internalized DeepTree + Cycle-2 Wave-2 Verified Rules
"""
from __future__ import annotations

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
from probes.multitopic_balanced_full_stack_probe import (  # noqa: E402
    _build_balanced_splits,
    _encode_texts,
)
from probes.neuro_symbolic_rule_bridge_probe import _eval_logits  # noqa: E402
from probes.neuro_symbolic_v2_closed_loop_probe import _run_gpu_arm  # noqa: E402

MODEL_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_9ep_model.pkl"
WIKI_PATH = ROOT.parent / "data" / "wiki_zhihu" / "corpus_full.txt"
OUT_JSON = ROOT / "results" / "structured_text" / "coevolution_rule_internalization_probe.json"


def _eval_backbone_docs(model: MemoryTreeQKV, docs: Sequence[Sequence[int]]) -> Dict[str, Any]:
    V = model.vocab_size
    tot_nll = 0.0
    tot_hits = 0
    tot_n = 0
    for d in docs:
        arr = np.asarray(d, dtype=np.int64).reshape(-1)
        if len(arr) < 2:
            continue
        probs, q_pos = model.predict_document_probs(arr)
        if len(q_pos) == 0:
            continue
        y = arr[q_pos + 1]
        rows = np.arange(len(q_pos))
        p_t = np.maximum(probs[rows, y].astype(np.float64), 1e-12)
        tot_nll += float(-np.sum(np.log(p_t)))
        tot_hits += int(np.sum(np.argmax(probs, axis=1) == y))
        tot_n += len(q_pos)
    mean_nll = tot_nll / max(tot_n, 1)
    return {
        "tokens": tot_n,
        "nll": round(mean_nll, 5),
        "ppl": round(float(np.exp(min(mean_nll, 20.0))), 2),
        "top1": round(tot_hits / max(tot_n, 1), 4),
        "hits": tot_hits,
    }


def _eval_5orig_topics(model: MemoryTreeQKV, orig_test_docs: Dict[str, List[np.ndarray]]) -> Dict[str, Any]:
    out = {}
    tot_nll, tot_n, tot_h = 0.0, 0, 0
    for key, docs in orig_test_docs.items():
        m = _eval_backbone_docs(model, docs)
        out[key] = m
        tot_nll += m["nll"] * m["tokens"]
        tot_n += m["tokens"]
        tot_h += m["hits"]
    mean_nll = tot_nll / max(tot_n, 1)
    out["_overall_5orig"] = {
        "tokens": tot_n,
        "nll": round(mean_nll, 5),
        "ppl": round(float(np.exp(min(mean_nll, 20.0))), 2),
        "top1": round(tot_h / max(tot_n, 1), 4),
        "hits": tot_h,
    }
    return out


def _per_doc_rule_logits(
    model: MemoryTreeQKV,
    bridge: SemanticSignalBridge,
    apply_fn,
    docs: Sequence[Sequence[int]],
) -> List[np.ndarray]:
    """Compute strictly per-document rule-teacher logits aligned with each doc's ``0..T-2``."""
    out: List[np.ndarray] = []
    for d in docs:
        arr = np.asarray(d, dtype=np.int64).reshape(-1)
        b_lo, _ = bridge.transform_document(model, arr)
        r_lo = apply_fn(arr, b_lo)
        out.append(r_lo.astype(np.float32, copy=False))
    return out


def main() -> None:
    t_all = time.perf_counter()
    with MODEL_BUNDLE.open("rb") as f:
        bundle = pickle.load(f)
    vocab: List[str] = bundle["vocab"]
    base_model: MemoryTreeQKV = bundle["model"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)
    boundary_ids = tuple(stoi[ch] for ch in ("\n", "。", "！", "？") if ch in stoi)
    gate = FeatureContentGate(min_normalized_entropy=0.15, max_top_bucket_share=0.92)

    # 1. Disjoint unseen wiki_zhihu splits
    raw_text = WIKI_PATH.read_text(encoding="utf-8", errors="ignore")
    wiki_paras = [p.strip() for p in raw_text.split("\n") if 40 <= len(p.strip()) <= 320]

    def _take_chars(paras: List[str], start: int, target: int) -> Tuple[List[str], int]:
        out, tot, i = [], 0, start
        while i < len(paras) and tot < target:
            out.append(paras[i])
            tot += len(paras[i])
            i += 1
        return out, i

    w_fit_txt, cur = _take_chars(wiki_paras, 0, 56000)
    w_v1_txt, cur = _take_chars(wiki_paras, cur, 12000)
    w_v2_txt, cur = _take_chars(wiki_paras, cur, 12000)
    w_te_txt, cur = _take_chars(wiki_paras, cur, 28000)
    w_fit = _encode_texts(w_fit_txt, stoi)
    w_v1 = _encode_texts(w_v1_txt, stoi)
    w_v2 = _encode_texts(w_v2_txt, stoi)
    w_te = _encode_texts(w_te_txt, stoi)

    # 2. Original 5-topic blind tests + balanced replay anchor pool from dev_tr (strictly disjoint from test!)
    splits = _build_balanced_splits()
    dev_tr_docs = _encode_texts(splits["dev_tr"], stoi)
    rng_r = np.random.default_rng(19)
    # Sample ~700 balanced replay docs (~45k chars) from dev_tr
    r_idx = rng_r.choice(len(dev_tr_docs), size=min(700, len(dev_tr_docs)), replace=False)
    replay_docs = [dev_tr_docs[int(i)] for i in r_idx]
    orig_test_docs: Dict[str, List[np.ndarray]] = {}
    for key, _, texts in splits["test_topics"]:
        if key == "wiki_zhihu_prose":
            continue
        # Use up to 120 docs per original test topic for fast, low-variance retention audit
        orig_test_docs[key] = [
            np.array([stoi.get(c, 0) for c in t], dtype=np.int64)
            for t in texts[:120] if len(t) >= 3
        ]

    print(
        f"Co-Evolution Setup: wiki fit={len(w_fit)} ({sum(len(d) for d in w_fit):,}c) | "
        f"replay={len(replay_docs)} ({sum(len(d) for d in replay_docs):,}c) | "
        f"wiki test={len(w_te)} ({sum(len(d) for d in w_te):,}c)",
        flush=True,
    )

    # =========================================================================
    # ARM 0: Original Frozen 1.29M DeepTree 9ep Baseline
    # =========================================================================
    m0_wiki = _eval_backbone_docs(base_model, w_te)
    m0_orig = _eval_5orig_topics(base_model, orig_test_docs)
    print(
        f"\n[Arm 0: Base Frozen DeepTree 9ep] wiki PPL={m0_wiki['ppl']:.2f} (Top-1={m0_wiki['top1']:.2%}) | "
        f"5-Orig avg PPL={m0_orig['_overall_5orig']['ppl']:.2f} (Top-1={m0_orig['_overall_5orig']['top1']:.2%})",
        flush=True,
    )

    # =========================================================================
    # ARM 1: Cycle 1 (Fast -> Slow) Discover Verified Neuro-Symbolic v2 Rules
    # =========================================================================
    t1 = time.perf_counter()
    bridge1 = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=32, n_topic_concepts=16, n_memory_concepts=16,
        residual_guided_split=True, min_split_count=64, seed=13,
    )).fit(base_model, w_fit, vocab=vocab, record_examples=False)
    wf_s1, wf_l1, wf_sig1, wf_t1 = bridge1.pack_documents_stream(base_model, w_fit, return_targets=True)
    wv1_s1, wv1_l1, wv1_sig1, wv1_t1 = bridge1.pack_documents_stream(base_model, w_v1, return_targets=True)
    wv2_s1, wv2_l1, wv2_sig1, wv2_t1 = bridge1.pack_documents_stream(base_model, w_v2, return_targets=True)
    wte_s1, wte_l1, wte_sig1, wte_t1 = bridge1.pack_documents_stream(base_model, w_te, return_targets=True)
    prov1 = bridge1.make_live_provider(
        base_model, precomputed=[(wf_s1, wf_sig1), (wv1_s1, wv1_sig1), (wv2_s1, wv2_sig1), (wte_s1, wte_sig1)],
    )
    pcfg1 = FeatureProposalConfig(
        max_offset=6, max_primitive_proposals=8, max_compositions=4, max_bucket_count=1024,
        include_zero_offset=True, include_symbol_classes=True, include_anchor_features=True,
        max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
        pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
        external_signals=bridge1.signal_specs(), external_signal_lags=(0, 1),
    )
    res1 = _run_gpu_arm(
        "Cycle1_External_Rules", vocab, boundary_ids,
        wf_s1, wf_l1, wv1_s1, wv1_l1, wv2_s1, wv2_l1,
        prov1, pcfg1, support_shrinkage=4.0, use_entropy_gate=True,
        fit_targets=wf_t1, val1_targets=wv1_t1, val2_targets=wv2_t1,
    )
    m1_wiki = _eval_logits(res1["apply_fn"](wte_s1, wte_l1), wte_t1, V)
    print(
        f"[Arm 1: Cycle1 External v2 Rules] ({time.perf_counter()-t1:.1f}s) prom={res1['n_promoted']} | "
        f"wiki PPL={m1_wiki['ppl']:.2f} (Top-1={m1_wiki['top1']:.2%}, +{m1_wiki['hits']-m0_wiki['hits']} hits) | "
        f"5-Orig avg PPL={m0_orig['_overall_5orig']['ppl']:.2f} (frozen)",
        flush=True,
    )

    # =========================================================================
    # ARM 2: Naive Fine-Tuning on 56k wiki_zhihu (NO rules, NO replay anchor!)
    # =========================================================================
    t2 = time.perf_counter()
    m_naive = copy.deepcopy(base_model)
    m_naive.config = replace(m_naive.config, lr=0.0003)
    naive_hist = m_naive.fit_documents(
        w_fit, epochs=3, docs_per_step=32, max_tokens_per_step=2048,
        seed=17, cosine_lr=True, use_gpu=True,
    )
    m2_wiki = _eval_backbone_docs(m_naive, w_te)
    m2_orig = _eval_5orig_topics(m_naive, orig_test_docs)
    forget_naive = m2_orig["_overall_5orig"]["nll"] - m0_orig["_overall_5orig"]["nll"]
    print(
        f"[Arm 2: Naive FT (NoRules/NoReplay)] ({time.perf_counter()-t2:.1f}s) | "
        f"wiki PPL={m2_wiki['ppl']:.2f} (Top-1={m2_wiki['top1']:.2%}) | "
        f"5-Orig avg PPL={m2_orig['_overall_5orig']['ppl']:.2f} (forgetting ΔNLL={forget_naive:+.5f}, "
        f"Top-1={m2_orig['_overall_5orig']['top1']:.2%})",
        flush=True,
    )

    # =========================================================================
    # ARM 3: Cycle 1 (Slow -> Fast) Verified Rule Internalization + KL Replay Anchor!
    # =========================================================================
    t3 = time.perf_counter()
    m_coevo = copy.deepcopy(base_model)
    rule_teacher_logits = _per_doc_rule_logits(base_model, bridge1, res1["apply_fn"], w_fit)
    intern_stats = internalize_verified_rules(
        m_coevo,
        w_fit,
        rule_teacher_logits,
        is_logits=True,
        replay_docs=replay_docs,
        adapt_soft_weight=0.65,
        replay_soft_weight=0.90,
        epochs=3,
        lr=0.0003,
        docs_per_step=32,
        max_tokens_per_step=2048,
        use_gpu=True,
        seed=17,
    )
    m3_wiki = _eval_backbone_docs(m_coevo, w_te)
    m3_orig = _eval_5orig_topics(m_coevo, orig_test_docs)
    forget_coevo = m3_orig["_overall_5orig"]["nll"] - m0_orig["_overall_5orig"]["nll"]
    print(
        f"[Arm 3: Cycle1 Internalized PURE Backbone (0 external rules!)] ({time.perf_counter()-t3:.1f}s) | "
        f"wiki PPL={m3_wiki['ppl']:.2f} (Top-1={m3_wiki['top1']:.2%}, +{m3_wiki['hits']-m0_wiki['hits']} hits) | "
        f"5-Orig avg PPL={m3_orig['_overall_5orig']['ppl']:.2f} (forgetting ΔNLL={forget_coevo:+.5f}, "
        f"Top-1={m3_orig['_overall_5orig']['top1']:.2%})",
        flush=True,
    )

    # =========================================================================
    # ARM 4: Cycle 2 (Fast -> Slow AGAIN!) Discover Wave-2 Rules on Internalized DeepTree!
    # =========================================================================
    t4 = time.perf_counter()
    bridge2 = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=32, n_topic_concepts=16, n_memory_concepts=16,
        residual_guided_split=True, min_split_count=64, seed=41,
    )).fit(m_coevo, w_fit, vocab=vocab, record_examples=False)
    wf_s2, wf_l2, wf_sig2, wf_t2 = bridge2.pack_documents_stream(m_coevo, w_fit, return_targets=True)
    wv1_s2, wv1_l2, wv1_sig2, wv1_t2 = bridge2.pack_documents_stream(m_coevo, w_v1, return_targets=True)
    wv2_s2, wv2_l2, wv2_sig2, wv2_t2 = bridge2.pack_documents_stream(m_coevo, w_v2, return_targets=True)
    wte_s2, wte_l2, wte_sig2, wte_t2 = bridge2.pack_documents_stream(m_coevo, w_te, return_targets=True)
    prov2 = bridge2.make_live_provider(
        m_coevo, precomputed=[(wf_s2, wf_sig2), (wv1_s2, wv1_sig2), (wv2_s2, wv2_sig2), (wte_s2, wte_sig2)],
    )
    pcfg2 = FeatureProposalConfig(
        max_offset=6, max_primitive_proposals=8, max_compositions=4, max_bucket_count=1024,
        include_zero_offset=True, include_symbol_classes=True, include_anchor_features=True,
        max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
        pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
        external_signals=bridge2.signal_specs(), external_signal_lags=(0, 1),
    )
    res2 = _run_gpu_arm(
        "Cycle2_Wave2_Rules", vocab, boundary_ids,
        wf_s2, wf_l2, wv1_s2, wv1_l2, wv2_s2, wv2_l2,
        prov2, pcfg2, support_shrinkage=4.0, use_entropy_gate=True,
        fit_targets=wf_t2, val1_targets=wv1_t2, val2_targets=wv2_t2,
    )
    m4_wiki = _eval_logits(res2["apply_fn"](wte_s2, wte_l2), wte_t2, V)
    print(
        f"[Arm 4: Cycle2 Internalized + Wave-2 Rules] ({time.perf_counter()-t4:.1f}s) prom={res2['n_promoted']} gate={res2['gate_params']} | "
        f"wiki PPL={m4_wiki['ppl']:.2f} (Top-1={m4_wiki['top1']:.2%}, +{m4_wiki['hits']-m0_wiki['hits']} hits)",
        flush=True,
    )
    for r in res2["promoted_rules"]:
        print(f"      + {r['expression']} (buckets={r['buckets']}, v1={r['v1_gain']:+.5f}, v2={r['v2_gain']:+.5f})", flush=True)

    # Print per-topic retention table across all 5 original topics
    print("\n=== Original 5-Topic Retention Comparison (Catastrophic Forgetting Audit) ===", flush=True)
    for key in orig_test_docs:
        p0, p2, p3 = m0_orig[key]["ppl"], m2_orig[key]["ppl"], m3_orig[key]["ppl"]
        t0_1, t2_1, t3_1 = m0_orig[key]["top1"], m2_orig[key]["top1"], m3_orig[key]["top1"]
        print(
            f"  [{key:17s}] Base={p0:6.2f}({t0_1:5.2%}) | NaiveFT={p2:6.2f}({t2_1:5.2%}) | CoEvo_Internalized={p3:6.2f}({t3_1:5.2%})",
            flush=True,
        )

    out = {
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "arm0_base": {"wiki": m0_wiki, "orig5": m0_orig},
        "arm1_cycle1_ext_rules": {
            "wiki": m1_wiki, "n_promoted": res1["n_promoted"],
            "promoted_rules": res1["promoted_rules"], "gate": res1["gate_params"],
        },
        "arm2_naive_ft": {
            "wiki": m2_wiki, "orig5": m2_orig,
            "forgetting_delta_nll": round(forget_naive, 5),
            "loss_hist": [round(float(x), 4) for x in naive_hist],
        },
        "arm3_cycle1_internalized_pure": {
            "wiki": m3_wiki, "orig5": m3_orig,
            "forgetting_delta_nll": round(forget_coevo, 5),
            "internalization_stats": intern_stats,
        },
        "arm4_cycle2_wave2_rules": {
            "wiki": m4_wiki, "n_promoted": res2["n_promoted"],
            "promoted_rules": res2["promoted_rules"], "gate": res2["gate_params"],
        },
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
