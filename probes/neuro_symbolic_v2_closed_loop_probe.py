"""Fast GPU A/B Probe: Neuro-Symbolic v2 Closed-Loop Bridge
(Residual-Driven Concept Growth + Causal Entropy-Gated Rule Intervention).

Uses the 62x OpenCL GPU SparseFeatureFactorHead + Poisson EB shrinkage to run
both Part 1 (unseen wiki_zhihu zero-retrain domain adaptation) and Part 2
(shuffled balanced multi-topic dev -> 6-domain blind test) in ~1-2 minutes.

Strictly compares:
  - Frozen 1.29M DeepTree 9ep Base
  - v1 Blind Spherical K-Means (ungated)
  - v2 Residual-Driven Concept Splitting (ungated)
  - v2 Residual-Driven Concept Splitting + Causal Entropy Gate (tuned strictly on val2)
"""
from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.context_feature_library import (  # noqa: E402
    ContextFeatureLibrary,
    FeatureContentGate,
    FeatureProfiler,
)
from core.arch.feature_factors import (  # noqa: E402
    FeatureFactorConfig,
    SparseFeatureFactorHead,
    apply_gated_factors,
    joint_fit_factors,
    tune_entropy_gate,
)
from core.arch.feature_proposal import (  # noqa: E402
    FeatureProposalConfig,
    FeatureProposalEngine,
    feature_expression,
)
from core.arch.memory_tree_qkv import MemoryTreeQKV  # noqa: E402
from core.arch.semantic_feature_bridge import (  # noqa: E402
    SemanticBridgeConfig,
    SemanticSignalBridge,
)
from probes.multitopic_balanced_full_stack_probe import (  # noqa: E402
    _build_balanced_splits,
    _encode_texts,
)
from probes.neuro_symbolic_rule_bridge_probe import _eval_logits  # noqa: E402

MODEL_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_9ep_model.pkl"
WIKI_PATH = ROOT.parent / "data" / "wiki_zhihu" / "corpus_full.txt"
OUT_JSON = ROOT / "results" / "structured_text" / "neuro_symbolic_v2_closed_loop_probe.json"


def _run_gpu_arm(
    arm_name: str,
    vocab: Sequence[str],
    boundary_ids: Tuple[int, ...],
    fit_stream: np.ndarray,
    fit_logits: np.ndarray,
    val1_stream: np.ndarray,
    val1_logits: np.ndarray,
    val2_stream: np.ndarray,
    val2_logits: np.ndarray,
    signal_provider,
    proposal_cfg: FeatureProposalConfig,
    *,
    support_shrinkage: float = 4.0,
    use_entropy_gate: bool = False,
    fit_targets: Optional[np.ndarray] = None,
    val1_targets: Optional[np.ndarray] = None,
    val2_targets: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    V = len(vocab)
    ft = fit_stream[1:] if fit_targets is None else np.asarray(fit_targets, dtype=np.int64)
    v1t = val1_stream[1:] if val1_targets is None else np.asarray(val1_targets, dtype=np.int64)
    v2t = val2_stream[1:] if val2_targets is None else np.asarray(val2_targets, dtype=np.int64)
    lib = ContextFeatureLibrary(
        vocab_size=V, min_validations=2, promotion_gain=1e-4, promotion_relative_gain=0.0,
    )
    profiler = FeatureProfiler(lib, vocab, boundary_ids=boundary_ids, signal_provider=signal_provider)
    engine = FeatureProposalEngine(lib, profiler, config=proposal_cfg)

    prim_props = engine.propose_primitives(
        fit_stream, val1_stream, base_train_logits=fit_logits, base_val_logits=val1_logits,
        train_targets=fit_targets, val_targets=val1_targets,
    )
    selected_prims = [p for p in prim_props if p.selected and p.node is not None]

    base_v1 = _eval_logits(val1_logits, v1t, V)
    base_v2 = _eval_logits(val2_logits, v2t, V)

    factor_cfg = FeatureFactorConfig(
        lr=0.04, weight_decay=1e-4, epochs=2, batch_size=2048,
        seed=7, support_shrinkage=support_shrinkage, use_gpu=True,
    )

    promoted_details: List[Dict[str, Any]] = []
    for prop in selected_prims:
        node = prop.node
        assert node is not None
        bc = profiler.bucket_count(node)
        head = SparseFeatureFactorHead(V, bc, factor_cfg)
        head.fit(fit_logits, profiler.buckets(fit_stream, node), ft)
        m1 = _eval_logits(head.apply_logits(val1_logits, profiler.buckets(val1_stream, node)), v1t, V)
        m2 = _eval_logits(head.apply_logits(val2_logits, profiler.buckets(val2_stream, node)), v2t, V)
        g1 = lib.record_validation(node.feature_id, base_v1["nll"], m1["nll"], m1["tokens"], version=node.version)
        g2 = lib.record_validation(node.feature_id, base_v2["nll"], m2["nll"], m2["tokens"], version=node.version)
        prop.validation_gains = [g1, g2]
        prop.status = node.status
        if node.status == "active":
            promoted_details.append({
                "feature_id": node.feature_id,
                "expression": feature_expression(lib, node),
                "buckets": bc,
                "v1_gain": round(g1, 5),
                "v2_gain": round(g2, 5),
            })

    active_prims = lib.active_nodes()
    if len(active_prims) >= 2 and proposal_cfg.max_compositions > 0:
        comp_props = engine.propose_compositions(
            active_prims, fit_stream, val1_stream,
            round_index=1, base_train_logits=fit_logits, base_val_logits=val1_logits,
            train_targets=fit_targets, val_targets=val1_targets,
        )
        for prop in [p for p in comp_props if p.selected and p.node is not None]:
            node = prop.node
            assert node is not None
            bc = profiler.bucket_count(node)
            head = SparseFeatureFactorHead(V, bc, factor_cfg)
            head.fit(fit_logits, profiler.buckets(fit_stream, node), ft)
            m1 = _eval_logits(head.apply_logits(val1_logits, profiler.buckets(val1_stream, node)), v1t, V)
            m2 = _eval_logits(head.apply_logits(val2_logits, profiler.buckets(val2_stream, node)), v2t, V)
            g1 = lib.record_validation(node.feature_id, base_v1["nll"], m1["nll"], m1["tokens"], version=node.version)
            g2 = lib.record_validation(node.feature_id, base_v2["nll"], m2["nll"], m2["tokens"], version=node.version)
            prop.validation_gains = [g1, g2]
            prop.status = node.status
            if node.status == "active":
                promoted_details.append({
                    "feature_id": node.feature_id,
                    "expression": feature_expression(lib, node),
                    "buckets": bc,
                    "v1_gain": round(g1, 5),
                    "v2_gain": round(g2, 5),
                })

    active_all = lib.active_nodes()
    heads: List[SparseFeatureFactorHead] = []
    active_kept = []
    if active_all:
        active_sorted = sorted(active_all, key=lambda nd: -nd.evidence.mean_gain)
        heads_cand = [SparseFeatureFactorHead(V, profiler.bucket_count(nd), factor_cfg) for nd in active_sorted]
        b_fits = [profiler.buckets(fit_stream, nd) for nd in active_sorted]
        joint_fit_factors(fit_logits, heads_cand, b_fits, ft, config=factor_cfg)
        heads = heads_cand
        active_kept = active_sorted

    gate_params = {"entropy_threshold": 0.0, "entropy_scale": 0.0, "residual_scale": 1.0}
    if use_entropy_gate and heads:
        val2_bkts = [profiler.buckets(val2_stream, nd) for nd in active_kept]
        gate_params = tune_entropy_gate(val2_logits, v2t, heads, val2_bkts)
    elif heads:
        # Still check ungated joint didn't hurt val2
        v2_lo = apply_gated_factors(val2_logits, heads, [profiler.buckets(val2_stream, nd) for nd in active_kept])
        if _eval_logits(v2_lo, v2t, V)["nll"] >= base_v2["nll"]:
            # Fallback to best single rule
            best_nd = active_kept[0]
            hd0 = SparseFeatureFactorHead(V, profiler.bucket_count(best_nd), factor_cfg)
            hd0.fit(fit_logits, profiler.buckets(fit_stream, best_nd), ft)
            heads = [hd0]
            active_kept = [best_nd]

    def _apply(stream: np.ndarray, base_lo: np.ndarray) -> np.ndarray:
        bkts = [profiler.buckets(stream, nd) for nd in active_kept]
        return apply_gated_factors(
            base_lo, heads, bkts,
            entropy_threshold=gate_params["entropy_threshold"],
            entropy_scale=gate_params["entropy_scale"],
            residual_scale=gate_params["residual_scale"],
        )

    return {
        "arm": arm_name,
        "n_promoted": len(active_all),
        "promoted_rules": promoted_details,
        "gate_params": {k: round(float(v), 4) for k, v in gate_params.items()},
        "apply_fn": _apply,
    }


def main() -> None:
    t_all = time.perf_counter()
    with MODEL_BUNDLE.open("rb") as f:
        bundle = pickle.load(f)
    vocab: List[str] = bundle["vocab"]
    model: MemoryTreeQKV = bundle["model"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)
    boundary_ids = tuple(stoi[ch] for ch in ("\n", "。", "！", "？") if ch in stoi)
    gate = FeatureContentGate(min_normalized_entropy=0.15, max_top_bucket_share=0.92)

    # =========================================================================
    # PART 1: Unseen wiki_zhihu Zero-Retrain Domain Adaptation (v1 vs v2 vs v2+Gate)
    # =========================================================================
    print("=== PART 1: Unseen wiki_zhihu Zero-Retrain Adaptation (GPU 62x) ===", flush=True)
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

    # Fit v1 (blind k-means) and v2 (residual-driven concept splitting) on identical fit_docs
    b_w_v1 = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=32, n_topic_concepts=16, n_memory_concepts=16,
        residual_guided_split=False, seed=13,
    )).fit(model, w_fit, vocab=vocab, record_examples=False)
    b_w_v2 = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=32, n_topic_concepts=16, n_memory_concepts=16,
        residual_guided_split=True, min_split_count=64, seed=13,
    )).fit(model, w_fit, vocab=vocab, record_examples=True)

    print(
        f"  v2 Residual-Driven Concept Splits on wiki_zhihu: "
        f"sem_state={len(b_w_v2.split_trace.get('sem_state', []))} splits "
        f"(8->{b_w_v2.state_centers.shape[0]}), "
        f"sem_topic={len(b_w_v2.split_trace.get('sem_topic', []))} splits, "
        f"sem_mem={len(b_w_v2.split_trace.get('sem_mem', []))} splits",
        flush=True,
    )
    for st in b_w_v2.split_trace.get("sem_state", [])[:4]:
        print(
            f"    split#{st['step']}: parent(n={st['parent_count']}, nll={st['parent_mean_nll']}) -> "
            f"c0(n={st['child0_count']}, nll={st['child0_mean_nll']}) + "
            f"c1(n={st['child1_count']}, nll={st['child1_mean_nll']})",
            flush=True,
        )

    wf_s1, wf_l, wf_sig1, wf_t = b_w_v1.pack_documents_stream(model, w_fit, return_targets=True)
    wv1_s1, wv1_l, wv1_sig1, wv1_t = b_w_v1.pack_documents_stream(model, w_v1, return_targets=True)
    wv2_s1, wv2_l, wv2_sig1, wv2_t = b_w_v1.pack_documents_stream(model, w_v2, return_targets=True)
    wte_s1, wte_l, wte_sig1, wte_t = b_w_v1.pack_documents_stream(model, w_te, return_targets=True)
    prov_w1 = b_w_v1.make_live_provider(model, precomputed=[(wf_s1, wf_sig1), (wv1_s1, wv1_sig1), (wv2_s1, wv2_sig1), (wte_s1, wte_sig1)])

    wf_s2, _, wf_sig2 = b_w_v2.pack_documents_stream(model, w_fit)
    wv1_s2, _, wv1_sig2 = b_w_v2.pack_documents_stream(model, w_v1)
    wv2_s2, _, wv2_sig2 = b_w_v2.pack_documents_stream(model, w_v2)
    wte_s2, _, wte_sig2 = b_w_v2.pack_documents_stream(model, w_te)
    prov_w2 = b_w_v2.make_live_provider(model, precomputed=[(wf_s2, wf_sig2), (wv1_s2, wv1_sig2), (wv2_s2, wv2_sig2), (wte_s2, wte_sig2)])

    w_base = _eval_logits(wte_l, wte_t, V)
    print(f"  [Base Frozen DeepTree] NLL={w_base['nll']:.5f} PPL={w_base['ppl']:.2f} Top-1={w_base['top1']:.2%}", flush=True)

    wiki_arms = [
        ("v1_SemOnly_Blind", prov_w1, FeatureProposalConfig(
            max_offset=4, max_primitive_proposals=6, max_compositions=3, max_bucket_count=1024,
            pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=False,
            external_signals=b_w_v1.signal_specs(), external_signal_lags=(0, 1),
        ), False),
        ("v2_SemOnly_ResSplit", prov_w2, FeatureProposalConfig(
            max_offset=4, max_primitive_proposals=6, max_compositions=3, max_bucket_count=1024,
            pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=False,
            external_signals=b_w_v2.signal_specs(), external_signal_lags=(0, 1),
        ), False),
        ("v1_Combined_Ungated", prov_w1, FeatureProposalConfig(
            max_offset=6, max_primitive_proposals=8, max_compositions=4, max_bucket_count=1024,
            include_zero_offset=True, include_symbol_classes=True, include_anchor_features=True,
            max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
            pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
            external_signals=b_w_v1.signal_specs(), external_signal_lags=(0, 1),
        ), False),
        ("v2_Combined_ResSplit", prov_w2, FeatureProposalConfig(
            max_offset=6, max_primitive_proposals=8, max_compositions=4, max_bucket_count=1024,
            include_zero_offset=True, include_symbol_classes=True, include_anchor_features=True,
            max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
            pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
            external_signals=b_w_v2.signal_specs(), external_signal_lags=(0, 1),
        ), False),
        ("v2_Combined_ResSplit+Gate", prov_w2, FeatureProposalConfig(
            max_offset=6, max_primitive_proposals=8, max_compositions=4, max_bucket_count=1024,
            include_zero_offset=True, include_symbol_classes=True, include_anchor_features=True,
            max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
            pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
            external_signals=b_w_v2.signal_specs(), external_signal_lags=(0, 1),
        ), True),
    ]

    wiki_out: Dict[str, Any] = {"base": w_base, "split_trace_state": b_w_v2.split_trace.get("sem_state", [])[:6], "arms": {}}
    for name, prov, pcfg, use_gate in wiki_arms:
        t_a = time.perf_counter()
        res = _run_gpu_arm(
            name, vocab, boundary_ids, wf_s1, wf_l, wv1_s1, wv1_l, wv2_s1, wv2_l,
            prov, pcfg, support_shrinkage=4.0, use_entropy_gate=use_gate,
            fit_targets=wf_t, val1_targets=wv1_t, val2_targets=wv2_t,
        )
        m_te = _eval_logits(res["apply_fn"](wte_s1, wte_l), wte_t, V)
        dg = w_base["nll"] - m_te["nll"]
        dh = m_te["hits"] - w_base["hits"]
        print(
            f"  [{name:26s}] ({time.perf_counter()-t_a:4.1f}s) prom={res['n_promoted']:2d} | "
            f"NLL={m_te['nll']:.5f} ({dg:+.5f}) PPL={m_te['ppl']:6.2f} "
            f"Top-1={m_te['top1']:.2%} ({dh:+d}) gate={res['gate_params']}",
            flush=True,
        )
        wiki_out["arms"][name] = {
            "n_promoted": res["n_promoted"],
            "gate_params": res["gate_params"],
            "test": m_te,
            "nll_gain": round(dg, 5),
            "net_hits": dh,
        }

    # =========================================================================
    # PART 2: Shuffled Balanced Multi-Topic Dev -> 6-Domain Blind Test (v1 vs v2+Gate)
    # =========================================================================
    print("\n=== PART 2: Shuffled Balanced Multi-Topic Dev -> 6-Domain Blind Test ===", flush=True)
    splits = _build_balanced_splits()
    mt_fit = _encode_texts(splits["dev_tr"], stoi)
    dev_es_all = _encode_texts(splits["dev_es"], stoi)
    # CRITICAL FIX: shuffle dev_es deterministically so val1 and val2 have balanced topics!
    rng_sh = np.random.default_rng(42)
    perm = rng_sh.permutation(len(dev_es_all))
    dev_es_shuf = [dev_es_all[int(i)] for i in perm]
    mid = len(dev_es_shuf) // 2
    mt_v1 = dev_es_shuf[:mid]
    mt_v2 = dev_es_shuf[mid:]

    b_m_v1 = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=32, n_topic_concepts=16, n_memory_concepts=16,
        residual_guided_split=False, seed=29,
    )).fit(model, mt_fit, vocab=vocab, record_examples=False)
    b_m_v2 = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=32, n_topic_concepts=16, n_memory_concepts=16,
        residual_guided_split=True, min_split_count=64, seed=29,
    )).fit(model, mt_fit, vocab=vocab, record_examples=False)

    mf_s, mf_l, mf_sig1, mf_t = b_m_v1.pack_documents_stream(model, mt_fit, return_targets=True)
    mv1_s, mv1_l, mv1_sig1, mv1_t = b_m_v1.pack_documents_stream(model, mt_v1, return_targets=True)
    mv2_s, mv2_l, mv2_sig1, mv2_t = b_m_v1.pack_documents_stream(model, mt_v2, return_targets=True)
    _, _, mf_sig2 = b_m_v2.pack_documents_stream(model, mt_fit)
    _, _, mv1_sig2 = b_m_v2.pack_documents_stream(model, mt_v1)
    _, _, mv2_sig2 = b_m_v2.pack_documents_stream(model, mt_v2)

    pre1 = [(mf_s, mf_sig1), (mv1_s, mv1_sig1), (mv2_s, mv2_sig1)]
    pre2 = [(mf_s, mf_sig2), (mv1_s, mv1_sig2), (mv2_s, mv2_sig2)]
    test_packed = {}
    for key, desc, texts in splits["test_topics"]:
        docs_t = [np.array([stoi.get(c, 0) for c in t], dtype=np.int64) for t in texts if len(t) >= 3]
        ts, tl, tsig1, targets = b_m_v1.pack_documents_stream(model, docs_t, return_targets=True)
        _, _, tsig2 = b_m_v2.pack_documents_stream(model, docs_t)
        test_packed[key] = (desc, ts, tl, targets)
        pre1.append((ts, tsig1))
        pre2.append((ts, tsig2))

    prov_m1 = b_m_v1.make_live_provider(model, precomputed=pre1)
    prov_m2 = b_m_v2.make_live_provider(model, precomputed=pre2)

    mt_arms = [
        ("v1_Combined_Ungated", prov_m1, FeatureProposalConfig(
            max_offset=6, max_primitive_proposals=8, max_compositions=4, max_bucket_count=1024,
            include_zero_offset=True, include_symbol_classes=True, include_anchor_features=True,
            max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
            pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
            external_signals=b_m_v1.signal_specs(), external_signal_lags=(0, 1),
        ), False),
        ("v2_Combined_ResSplit+Gate", prov_m2, FeatureProposalConfig(
            max_offset=6, max_primitive_proposals=8, max_compositions=4, max_bucket_count=1024,
            include_zero_offset=True, include_symbol_classes=True, include_anchor_features=True,
            max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
            pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=True,
            external_signals=b_m_v2.signal_specs(), external_signal_lags=(0, 1),
        ), True),
        ("v2_SemOnly_ResSplit+Gate", prov_m2, FeatureProposalConfig(
            max_offset=4, max_primitive_proposals=6, max_compositions=3, max_bucket_count=1024,
            pre_content_gate=gate, dedup_nmi=0.92, include_surface_primitives=False,
            external_signals=b_m_v2.signal_specs(), external_signal_lags=(0, 1),
        ), True),
    ]

    mt_out: Dict[str, Any] = {"arms": {}}
    for name, prov, pcfg, use_gate in mt_arms:
        t_a = time.perf_counter()
        res = _run_gpu_arm(
            name, vocab, boundary_ids, mf_s, mf_l, mv1_s, mv1_l, mv2_s, mv2_l,
            prov, pcfg, support_shrinkage=6.0, use_entropy_gate=use_gate,
            fit_targets=mf_t, val1_targets=mv1_t, val2_targets=mv2_t,
        )
        print(f"\n  [{name}] ({time.perf_counter()-t_a:.1f}s) prom={res['n_promoted']} gate={res['gate_params']}", flush=True)
        per_t = {}
        tot_g, tot_n, tot_h = 0.0, 0, 0
        for key, (desc, ts, tl, targets) in test_packed.items():
            m0 = _eval_logits(tl, targets, V)
            m1 = _eval_logits(res["apply_fn"](ts, tl), targets, V)
            dg = m0["nll"] - m1["nll"]
            dh = m1["hits"] - m0["hits"]
            per_t[key] = {"base_ppl": round(m0["ppl"], 2), "rule_ppl": round(m1["ppl"], 2), "nll_gain": round(dg, 5), "net_hits": dh}
            tot_g += dg * m0["tokens"]
            tot_n += m0["tokens"]
            tot_h += dh
            print(f"      [{key:17s}] PPL {m0['ppl']:6.2f} -> {m1['ppl']:6.2f} (NLL {dg:+.5f}, hits {dh:+d})", flush=True)
        mt_out["arms"][name] = {
            "n_promoted": res["n_promoted"],
            "gate_params": res["gate_params"],
            "topics": per_t,
            "overall_nll_gain": round(tot_g / max(tot_n, 1), 5),
            "overall_net_hits": tot_h,
        }

    out = {
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "wiki_unseen_adaptation": wiki_out,
        "multitopic_6domain_shuffled_val": mt_out,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
