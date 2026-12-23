"""Controlled A/B Probe: Neuro-Symbolic Feature Bridge (Frozen DeepTree -> Rule Discovery).

Tests the exact hypothesis:
  "Let the frozen neural MemoryTreeQKV backbone extract hard-to-specify continuous
   semantic features (context state, discourse topic, retrieved 3-level tree memory,
   uncertainty, topic shift), quantize them strictly causally without labels, and
   feed them as discrete signal inputs into our non-gradient rule discovery,
   composition, Poisson EB shrinkage, and 2-fold validation promotion engine."

Runs TWO controlled, strictly zero-leakage benchmarks using the frozen 15.5 MB
``1.29M DeepTree 9ep`` backbone (ZERO neural parameter updates):
  Part 1 — Multi-Topic 6-Domain Benchmark (rules discovered on held-out dev/fit
           slices, promoted on 2-fold val, tested blind on all 6 test topics).
  Part 2 — Zero-Retrain Domain Adaptation on Unseen ``wiki_zhihu`` Prose
           (40k fit / 16k val 2-fold / 25k blind test — comparing Surface-Only
            Rules vs Neural-Semantic Rules vs Neuro-Symbolic Cross-Rules).

Also prints human-inspectable unsupervised Semantic Concepts discovered by
DeepTree (top representative Chinese context snippets) and concrete before/after
rule firing examples.
"""
from __future__ import annotations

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

from core.arch.context_feature_library import (  # noqa: E402
    ContextFeatureLibrary,
    FeatureContentGate,
    FeatureProfiler,
)
from core.arch.feature_factors import (  # noqa: E402
    FeatureFactorConfig,
    SparseFeatureFactorHead,
    joint_fit_factors,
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

MODEL_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_9ep_model.pkl"
WIKI_PATH = ROOT.parent / "data" / "wiki_zhihu" / "corpus_full.txt"
OUT_JSON = ROOT / "results" / "structured_text" / "neuro_symbolic_rule_bridge_probe.json"


def _eval_logits(logits: np.ndarray, targets: np.ndarray, vocab_size: int) -> Dict[str, Any]:
    t = np.asarray(targets, dtype=np.int64).reshape(-1)
    valid = (t > 0) & (t < vocab_size)
    idx = np.nonzero(valid)[0]
    if len(idx) == 0:
        return {"tokens": 0, "nll": float("nan"), "ppl": float("nan"), "top1": 0.0, "hits": 0}
    lo = logits[idx].astype(np.float32)
    y = t[idx]
    sh = lo - lo.max(axis=1, keepdims=True)
    ex = np.exp(np.clip(sh, -30.0, 0.0))
    p = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    rows = np.arange(len(idx))
    nll = float(-np.mean(np.log(np.maximum(p[rows, y], 1e-12))))
    preds = np.argmax(lo, axis=1)
    hits = int(np.sum(preds == y))
    return {
        "tokens": int(len(idx)),
        "nll": nll,
        "ppl": float(np.exp(min(nll, 20.0))),
        "top1": float(hits / len(idx)),
        "hits": hits,
    }


def _run_rule_arm(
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
    factor_epochs: int = 3,
    factor_lr: float = 0.04,
    fit_targets: np.ndarray | None = None,
    val1_targets: np.ndarray | None = None,
    val2_targets: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Run full non-gradient rule discovery -> 2-fold validation promotion -> joint fit."""
    V = len(vocab)
    ft = fit_stream[1:] if fit_targets is None else fit_targets
    v1t = val1_stream[1:] if val1_targets is None else val1_targets
    v2t = val2_stream[1:] if val2_targets is None else val2_targets
    lib = ContextFeatureLibrary(
        vocab_size=V,
        min_validations=2,
        promotion_gain=1e-4,
        promotion_relative_gain=0.0,
    )
    profiler = FeatureProfiler(lib, vocab, boundary_ids=boundary_ids, signal_provider=signal_provider)
    engine = FeatureProposalEngine(lib, profiler, config=proposal_cfg)

    # Round 1: Propose atomic primitives (ranked on val1 against frozen neural base logits)
    prim_props = engine.propose_primitives(
        fit_stream, val1_stream,
        base_train_logits=fit_logits, base_val_logits=val1_logits,
        train_targets=fit_targets, val_targets=val1_targets,
    )
    selected_prims = [p for p in prim_props if p.selected and p.node is not None]

    base_v1 = _eval_logits(val1_logits, v1t, V)
    base_v2 = _eval_logits(val2_logits, v2t, V)

    factor_cfg = FeatureFactorConfig(
        lr=factor_lr, weight_decay=1e-4, epochs=2,
        batch_size=2048, seed=7, support_shrinkage=support_shrinkage,
        use_gpu=True,
    )

    promoted_details: List[Dict[str, Any]] = []
    for prop in selected_prims:
        node = prop.node
        assert node is not None
        bc = profiler.bucket_count(node)
        b_fit = profiler.buckets(fit_stream, node)
        b_v1 = profiler.buckets(val1_stream, node)
        b_v2 = profiler.buckets(val2_stream, node)
        head = SparseFeatureFactorHead(V, bc, factor_cfg)
        head.fit(fit_logits, b_fit, ft)
        m1 = _eval_logits(head.apply_logits(val1_logits, b_v1), v1t, V)
        m2 = _eval_logits(head.apply_logits(val2_logits, b_v2), v2t, V)
        g1 = lib.record_validation(node.feature_id, base_v1["nll"], m1["nll"], m1["tokens"], version=node.version)
        g2 = lib.record_validation(node.feature_id, base_v2["nll"], m2["nll"], m2["tokens"], version=node.version)
        prop.validation_gains = [g1, g2]
        prop.status = node.status
        if node.status == "active":
            promoted_details.append({
                "feature_id": node.feature_id,
                "kind": node.kind,
                "expression": feature_expression(lib, node),
                "buckets": bc,
                "disc_score": round(prop.raw_discovery_score, 5),
                "val1_gain": round(g1, 5),
                "val2_gain": round(g2, 5),
            })

    # Round 2: Propose pair compositions among active promoted primitives!
    active_prims = lib.active_nodes()
    if len(active_prims) >= 2 and proposal_cfg.max_compositions > 0:
        comp_props = engine.propose_compositions(
            active_prims, fit_stream, val1_stream,
            round_index=1, base_train_logits=fit_logits, base_val_logits=val1_logits,
            train_targets=fit_targets, val_targets=val1_targets,
        )
        selected_comps = [p for p in comp_props if p.selected and p.node is not None]
        for prop in selected_comps:
            node = prop.node
            assert node is not None
            bc = profiler.bucket_count(node)
            b_fit = profiler.buckets(fit_stream, node)
            b_v1 = profiler.buckets(val1_stream, node)
            b_v2 = profiler.buckets(val2_stream, node)
            head = SparseFeatureFactorHead(V, bc, factor_cfg)
            head.fit(fit_logits, b_fit, ft)
            m1 = _eval_logits(head.apply_logits(val1_logits, b_v1), v1t, V)
            m2 = _eval_logits(head.apply_logits(val2_logits, b_v2), v2t, V)
            g1 = lib.record_validation(node.feature_id, base_v1["nll"], m1["nll"], m1["tokens"], version=node.version)
            g2 = lib.record_validation(node.feature_id, base_v2["nll"], m2["nll"], m2["tokens"], version=node.version)
            prop.validation_gains = [g1, g2]
            prop.status = node.status
            if node.status == "active":
                promoted_details.append({
                    "feature_id": node.feature_id,
                    "kind": node.kind,
                    "expression": feature_expression(lib, node),
                    "buckets": bc,
                    "disc_score": round(prop.raw_discovery_score, 5),
                    "val1_gain": round(g1, 5),
                    "val2_gain": round(g2, 5),
                })

    # Jointly fit all active promoted rules (greedy val-verified retention so adding a rule never hurts!)
    active_all = lib.active_nodes()
    heads: List[SparseFeatureFactorHead] = []
    active_kept = []
    if active_all:
        # Sort by average validation gain descending and jointly fit
        active_sorted = sorted(active_all, key=lambda nd: -nd.evidence.mean_gain)
        heads_cand = [
            SparseFeatureFactorHead(V, profiler.bucket_count(nd), factor_cfg)
            for nd in active_sorted
        ]
        b_fits = [profiler.buckets(fit_stream, nd) for nd in active_sorted]
        joint_fit_factors(fit_logits, heads_cand, b_fits, ft, config=factor_cfg)
        # Verify joint stack strictly improves val2 over base
        v2_joint = val2_logits.copy()
        for hd, nd in zip(heads_cand, active_sorted):
            v2_joint = hd.apply_logits(v2_joint, profiler.buckets(val2_stream, nd))
        m_v2_j = _eval_logits(v2_joint, v2t, V)
        if m_v2_j["nll"] < base_v2["nll"]:
            heads = heads_cand
            active_kept = active_sorted
        else:
            # Fallback: keep single best validated rule if joint overfit
            best_nd = active_sorted[0]
            hd0 = SparseFeatureFactorHead(V, profiler.bucket_count(best_nd), factor_cfg)
            hd0.fit(fit_logits, profiler.buckets(fit_stream, best_nd), ft)
            heads = [hd0]
            active_kept = [best_nd]

    def _apply(stream: np.ndarray, base_lo: np.ndarray) -> np.ndarray:
        out = base_lo.astype(np.float32, copy=True)
        for hd, nd in zip(heads, active_kept):
            out = hd.apply_logits(out, profiler.buckets(stream, nd))
        return out

    return {
        "arm": arm_name,
        "n_candidates": len(prim_props),
        "n_selected_prims": len(selected_prims),
        "n_promoted": len(active_all),
        "promoted_rules": promoted_details,
        "apply_fn": _apply,
        "profiler": profiler,
        "active_nodes": active_kept,
        "heads": heads,
    }


def _collect_concrete_examples(
    vocab: Sequence[str],
    stream: np.ndarray,
    base_logits: np.ndarray,
    new_logits: np.ndarray,
    profiler: FeatureProfiler,
    active_nodes,
    bridge: SemanticSignalBridge,
    *,
    max_wins: int = 5,
    max_losses: int = 3,
    targets: np.ndarray | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    V = len(vocab)
    targets = stream[1:] if targets is None else targets
    valid = (targets > 0) & (targets < V)
    idx = np.nonzero(valid)[0]
    if len(idx) == 0:
        return {"wins": [], "losses": []}
    p_base = np.argmax(base_logits[idx], axis=1)
    p_new = np.argmax(new_logits[idx], axis=1)
    y = targets[idx]
    win_pos = idx[(p_base != y) & (p_new == y)]
    loss_pos = idx[(p_base == y) & (p_new != y)]

    # Rank wins/losses by magnitude of target logit delta
    def _fmt(positions: np.ndarray, limit: int) -> List[Dict[str, Any]]:
        if len(positions) == 0:
            return []
        deltas = (new_logits[positions, targets[positions]] - base_logits[positions, targets[positions]])
        order = np.argsort(-np.abs(deltas))[:limit]
        items = []
        bucket_cache = {nd.feature_id: profiler.buckets(stream, nd) for nd in active_nodes}
        for oi in order:
            pos = int(positions[oi])
            lo = max(0, pos - 14)
            ctx = "".join(vocab[int(t)] for t in stream[lo : pos + 1] if t > 0).replace("\n", "↵")
            fired = {}
            for nd in active_nodes:
                bval = int(bucket_cache[nd.feature_id][pos])
                if nd.kind == "external_signal" and bval > 0:
                    sn = nd.params["signal_name"]
                    ex = bridge.describe_concept(sn, bval - 1)[:2]
                    fired[nd.feature_id] = {"bucket": bval - 1, "concept_examples": ex}
                else:
                    fired[nd.feature_id] = {"bucket": bval}
            items.append({
                "context": ctx,
                "target": vocab[int(targets[pos])].replace("\n", "↵"),
                "base_pred": vocab[int(np.argmax(base_logits[pos]))].replace("\n", "↵"),
                "rule_pred": vocab[int(np.argmax(new_logits[pos]))].replace("\n", "↵"),
                "logit_delta": round(float(deltas[oi]), 3),
                "fired_signals": fired,
            })
        return items

    return {"wins": _fmt(win_pos, max_wins), "losses": _fmt(loss_pos, max_losses)}


def main() -> None:
    t_all = time.perf_counter()
    assert MODEL_BUNDLE.is_file(), f"Missing frozen DeepTree bundle: {MODEL_BUNDLE}"
    with MODEL_BUNDLE.open("rb") as f:
        bundle = pickle.load(f)
    vocab: List[str] = bundle["vocab"]
    model: MemoryTreeQKV = bundle["model"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)
    boundary_ids = tuple(stoi[ch] for ch in ("\n", "。", "！", "？") if ch in stoi)

    print(f"Loaded FROZEN 1.29M DeepTree 9ep ({sum(v.size for v in model.params.values()):,} params, vocab={V})", flush=True)

    # =========================================================================
    # PART 1: Unseen Domain Adaptation on Real Chinese Prose (wiki_zhihu)
    #         ZERO neural retraining! DeepTree extracts causal semantic features
    #         for non-gradient rule discovery + Poisson EB verification.
    # =========================================================================
    print("\n=== PART 1: Zero-Retrain Domain Adaptation on Unseen Real Prose (wiki_zhihu) ===", flush=True)
    assert WIKI_PATH.is_file(), f"Missing {WIKI_PATH}"
    raw_text = WIKI_PATH.read_text(encoding="utf-8", errors="ignore")
    # Split into clean paragraph docs (>= 40 chars, <= 320 chars)
    wiki_paras = [p.strip() for p in raw_text.split("\n") if 40 <= len(p.strip()) <= 320]
    # Take disjoint slices: fit (~55k chars), val1 (~12k), val2 (~12k), blind test (~28k)
    def _take_chars(paras: List[str], start_idx: int, target_chars: int) -> Tuple[List[str], int]:
        out, tot, i = [], 0, start_idx
        while i < len(paras) and tot < target_chars:
            out.append(paras[i])
            tot += len(paras[i])
            i += 1
        return out, i

    w_fit_txt, cur = _take_chars(wiki_paras, 0, 56000)
    w_v1_txt, cur = _take_chars(wiki_paras, cur, 12000)
    w_v2_txt, cur = _take_chars(wiki_paras, cur, 12000)
    w_te_txt, cur = _take_chars(wiki_paras, cur, 28000)

    w_fit_docs = _encode_texts(w_fit_txt, stoi)
    w_v1_docs = _encode_texts(w_v1_txt, stoi)
    w_v2_docs = _encode_texts(w_v2_txt, stoi)
    w_te_docs = _encode_texts(w_te_txt, stoi)
    print(
        f"wiki_zhihu disjoint docs: fit={len(w_fit_docs)} ({sum(len(d) for d in w_fit_docs):,}c) | "
        f"val1={len(w_v1_docs)} ({sum(len(d) for d in w_v1_docs):,}c) | "
        f"val2={len(w_v2_docs)} ({sum(len(d) for d in w_v2_docs):,}c) | "
        f"test={len(w_te_docs)} ({sum(len(d) for d in w_te_docs):,}c)",
        flush=True,
    )

    t0 = time.perf_counter()
    bridge_wiki = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=32, n_topic_concepts=16, n_memory_concepts=16,
        n_scalar_regimes=4, seed=13,
    ))
    bridge_wiki.fit(model, w_fit_docs, vocab=vocab, record_examples=True)
    wf_s, wf_l, wf_sig, wf_t = bridge_wiki.pack_documents_stream(model, w_fit_docs, return_targets=True)
    wv1_s, wv1_l, wv1_sig, wv1_t = bridge_wiki.pack_documents_stream(model, w_v1_docs, return_targets=True)
    wv2_s, wv2_l, wv2_sig, wv2_t = bridge_wiki.pack_documents_stream(model, w_v2_docs, return_targets=True)
    wte_s, wte_l, wte_sig, wte_t = bridge_wiki.pack_documents_stream(model, w_te_docs, return_targets=True)
    print(f"Extracted & quantized causal neural signals in {time.perf_counter() - t0:.1f}s", flush=True)

    # Inspect unsupervised concepts learned by DeepTree on unseen wiki_zhihu!
    print("\n  [Unsupervised Neural Semantic Concepts Extracted by DeepTree (from fit split ONLY)]", flush=True)
    for sig_n in ("sem_state", "sem_topic", "sem_mem"):
        shown = 0
        for cid, exs in sorted(bridge_wiki.concept_examples.get(sig_n, {}).items()):
            if shown >= 4:
                break
            print(f"    {sig_n}={cid:2d}: {' | '.join(exs[:2])}", flush=True)
            shown += 1

    wiki_provider = bridge_wiki.make_live_provider(
        model, precomputed=[(wf_s, wf_sig), (wv1_s, wv1_sig), (wv2_s, wv2_sig), (wte_s, wte_sig)],
    )
    gate = FeatureContentGate(min_normalized_entropy=0.15, max_top_bucket_share=0.92)

    arms_cfg = [
        (
            "Surface_Only",
            FeatureProposalConfig(
                max_offset=6, max_primitive_proposals=6, max_compositions=3,
                max_bucket_count=1024, include_zero_offset=True,
                include_symbol_classes=True, include_anchor_features=True,
                max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
                pre_content_gate=gate, dedup_nmi=0.92,
                include_surface_primitives=True, external_signals=(),
            ),
        ),
        (
            "Neural_Semantic_Only",
            FeatureProposalConfig(
                max_offset=4, max_primitive_proposals=6, max_compositions=3,
                max_bucket_count=1024, pre_content_gate=gate, dedup_nmi=0.92,
                include_surface_primitives=False,
                external_signals=bridge_wiki.signal_specs(),
                external_signal_lags=(0, 1),
            ),
        ),
        (
            "Neuro_Symbolic_Combined",
            FeatureProposalConfig(
                max_offset=6, max_primitive_proposals=8, max_compositions=4,
                max_bucket_count=1024, include_zero_offset=True,
                include_symbol_classes=True, include_anchor_features=True,
                max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
                pre_content_gate=gate, dedup_nmi=0.92,
                include_surface_primitives=True,
                external_signals=bridge_wiki.signal_specs(),
                external_signal_lags=(0, 1),
            ),
        ),
    ]

    w_base_te = _eval_logits(wte_l, wte_t, V)
    print(
        f"\n  [wiki_zhihu Blind Test Base (Frozen 1.29M DeepTree)] "
        f"NLL={w_base_te['nll']:.5f} PPL={w_base_te['ppl']:.2f} Top-1={w_base_te['top1']:.2%} ({w_base_te['hits']}/{w_base_te['tokens']})",
        flush=True,
    )
    wiki_results: Dict[str, Any] = {"base_test": w_base_te, "arms": {}}
    combined_examples_wiki = {}
    for arm_name, pcfg in arms_cfg:
        res = _run_rule_arm(
            arm_name, vocab, boundary_ids,
            wf_s, wf_l, wv1_s, wv1_l, wv2_s, wv2_l,
            wiki_provider, pcfg, support_shrinkage=4.0,
            fit_targets=wf_t, val1_targets=wv1_t, val2_targets=wv2_t,
        )
        te_after_logits = res["apply_fn"](wte_s, wte_l)
        m_te = _eval_logits(te_after_logits, wte_t, V)
        nll_gain = w_base_te["nll"] - m_te["nll"]
        net_hits = m_te["hits"] - w_base_te["hits"]
        print(
            f"  [{arm_name:24s}] promoted={res['n_promoted']:2d} | "
            f"Test NLL={m_te['nll']:.5f} (gain={nll_gain:+.5f}) PPL={m_te['ppl']:6.2f} "
            f"Top-1={m_te['top1']:.2%} (net_hits={net_hits:+d})",
            flush=True,
        )
        for r in res["promoted_rules"]:
            print(f"      + {r['expression']} (buckets={r['buckets']}, v1={r['val1_gain']:+.5f}, v2={r['val2_gain']:+.5f})", flush=True)
        wiki_results["arms"][arm_name] = {
            "n_promoted": res["n_promoted"],
            "promoted_rules": res["promoted_rules"],
            "test": m_te,
            "test_nll_gain": round(nll_gain, 5),
            "test_net_hits": net_hits,
        }
        if arm_name in ("Neural_Semantic_Only", "Neuro_Symbolic_Combined"):
            combined_examples_wiki[arm_name] = _collect_concrete_examples(
                vocab, wte_s, wte_l, te_after_logits,
                res["profiler"], res["active_nodes"], bridge_wiki,
                targets=wte_t,
            )

    # =========================================================================
    # PART 2: Multi-Topic Rule Discovery on Balanced Dev -> Blind 6-Topic Test
    #         Tests if Neuro-Symbolic rules improve an ALREADY-CONVERGED
    #         in-domain multi-topic neural model without hurting OOD!
    # =========================================================================
    print("\n=== PART 2: Multi-Topic Neuro-Symbolic Rules on Converged 1.29M DeepTree (6-Topic Blind Test) ===", flush=True)
    splits = _build_balanced_splits()
    # Use held-out dev_tr as fit (~35k+ chars) + split dev_es into val1 / val2, test on ALL 6 blind test topics!
    mt_fit_docs = _encode_texts(splits["dev_tr"], stoi)
    dev_es_all = _encode_texts(splits["dev_es"], stoi)
    mid = len(dev_es_all) // 2
    mt_v1_docs = dev_es_all[:mid]
    mt_v2_docs = dev_es_all[mid:]

    bridge_mt = SemanticSignalBridge(SemanticBridgeConfig(
        n_state_concepts=32, n_topic_concepts=16, n_memory_concepts=16,
        n_scalar_regimes=4, seed=29,
    ))
    bridge_mt.fit(model, mt_fit_docs, vocab=vocab, record_examples=True)
    mf_s, mf_l, mf_sig, mf_t = bridge_mt.pack_documents_stream(model, mt_fit_docs, return_targets=True)
    mv1_s, mv1_l, mv1_sig, mv1_t = bridge_mt.pack_documents_stream(model, mt_v1_docs, return_targets=True)
    mv2_s, mv2_l, mv2_sig, mv2_t = bridge_mt.pack_documents_stream(model, mt_v2_docs, return_targets=True)

    precomp_mt = [(mf_s, mf_sig), (mv1_s, mv1_sig), (mv2_s, mv2_sig)]
    test_packed = {}
    for key, desc, texts in splits["test_topics"]:
        docs_t = [np.array([stoi.get(c, 0) for c in t], dtype=np.int64) for t in texts if len(t) >= 3]
        ts, tl, tsig, targets = bridge_mt.pack_documents_stream(model, docs_t, return_targets=True)
        test_packed[key] = (desc, ts, tl, targets)
        precomp_mt.append((ts, tsig))
    mt_provider = bridge_mt.make_live_provider(model, precomputed=precomp_mt)

    print("  [Unsupervised Topic Concepts Learned on Multi-Topic Dev (sem_topic)]", flush=True)
    for cid, exs in sorted(bridge_mt.concept_examples.get("sem_topic", {}).items())[:6]:
        print(f"    sem_topic={cid:2d}: {' | '.join(exs[:2])}", flush=True)

    mt_arms_cfg = [
        (
            "Surface_Only",
            FeatureProposalConfig(
                max_offset=6, max_primitive_proposals=6, max_compositions=3,
                max_bucket_count=1024, include_zero_offset=True,
                include_symbol_classes=True, include_anchor_features=True,
                max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
                pre_content_gate=gate, dedup_nmi=0.92,
                include_surface_primitives=True, external_signals=(),
            ),
        ),
        (
            "Neural_Semantic_Only",
            FeatureProposalConfig(
                max_offset=4, max_primitive_proposals=6, max_compositions=3,
                max_bucket_count=1024, pre_content_gate=gate, dedup_nmi=0.92,
                include_surface_primitives=False,
                external_signals=bridge_mt.signal_specs(),
                external_signal_lags=(0, 1),
            ),
        ),
        (
            "Neuro_Symbolic_Combined",
            FeatureProposalConfig(
                max_offset=6, max_primitive_proposals=8, max_compositions=4,
                max_bucket_count=1024, include_zero_offset=True,
                include_symbol_classes=True, include_anchor_features=True,
                max_anchors=3, anchor_occurrences=(1,), anchor_slot_offsets=(-1, 1),
                pre_content_gate=gate, dedup_nmi=0.92,
                include_surface_primitives=True,
                external_signals=bridge_mt.signal_specs(),
                external_signal_lags=(0, 1),
            ),
        ),
    ]

    mt_results: Dict[str, Any] = {"arms": {}}
    for arm_name, pcfg in mt_arms_cfg:
        res = _run_rule_arm(
            arm_name, vocab, boundary_ids,
            mf_s, mf_l, mv1_s, mv1_l, mv2_s, mv2_l,
            mt_provider, pcfg, support_shrinkage=6.0,
            fit_targets=mf_t, val1_targets=mv1_t, val2_targets=mv2_t,
        )
        print(f"\n  [{arm_name}] promoted={res['n_promoted']}", flush=True)
        for r in res["promoted_rules"]:
            print(f"      + {r['expression']} (buckets={r['buckets']}, v1={r['val1_gain']:+.5f}, v2={r['val2_gain']:+.5f})", flush=True)
        per_topic = {}
        tot_gain_weighted = 0.0
        tot_toks = 0
        tot_hits = 0
        for key, (desc, ts, tl, targets) in test_packed.items():
            m0 = _eval_logits(tl, targets, V)
            m1 = _eval_logits(res["apply_fn"](ts, tl), targets, V)
            dg = m0["nll"] - m1["nll"]
            dh = m1["hits"] - m0["hits"]
            per_topic[key] = {
                "base_ppl": round(m0["ppl"], 2), "rule_ppl": round(m1["ppl"], 2),
                "nll_gain": round(dg, 5), "net_hits": dh,
            }
            tot_gain_weighted += dg * m0["tokens"]
            tot_toks += m0["tokens"]
            tot_hits += dh
            print(f"      [{key:17s}] PPL {m0['ppl']:6.2f} -> {m1['ppl']:6.2f} (NLL {dg:+.5f}, hits {dh:+d})", flush=True)
        mt_results["arms"][arm_name] = {
            "n_promoted": res["n_promoted"],
            "promoted_rules": res["promoted_rules"],
            "topics": per_topic,
            "overall_nll_gain": round(tot_gain_weighted / max(tot_toks, 1), 5),
            "overall_net_hits": tot_hits,
        }

    # Print concrete rule firing examples on wiki_zhihu
    print("\n=== Concrete Neuro-Symbolic Rule Firing Examples (Blind wiki_zhihu Test) ===", flush=True)
    for arm_n, ex_dict in combined_examples_wiki.items():
        print(f"  -- {arm_n} (Top Wins) --", flush=True)
        for ex in ex_dict.get("wins", [])[:4]:
            print(f"    ctx='{ex['context']}' | target='{ex['target']}' | base='{ex['base_pred']}' -> rule='{ex['rule_pred']}' (Δlogit={ex['logit_delta']:+.2f})", flush=True)

    out = {
        "model_bundle": str(MODEL_BUNDLE),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "wiki_unseen_adaptation": wiki_results,
        "wiki_examples": combined_examples_wiki,
        "multitopic_6domain": mt_results,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
