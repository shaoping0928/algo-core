"""Compare global and four-scope rule/memory predictors on six Chinese domains.

The two arms share frozen neural perception without the decoder. A supervised
domain classifier routes each observed prefix. Reply-act labels train the
second classifier, but only its predictions are available to the symbol rules.
A separate rollout traces stage handoff after the prompt.

Use --smoke for a smaller run or --output to keep an independent full report.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import SystemConfig, build_search_system, connect_world  # noqa: E402
from core.arch.hierarchical_stage import (  # noqa: E402
    HierarchicalStageController,
    ScopedEpisodeMemory,
)
from core.arch.input_adapter import (  # noqa: E402
    NeuralPerceptualEncoder,
    NeuralTextFeatureAdapter,
    TextAdapterConfig,
)
from core.arch.peer_knowledge import (  # noqa: E402
    EpisodeMemory,
    ModularPeerSystem,
    PeerEvidenceArbiter,
    StandaloneRuleKB,
)
from probes.architecture_independence_diagnostic import MODEL_A_579M, _metrics_from_probs  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import _load_jsonl  # noqa: E402
from probes.multitopic_balanced_full_stack_probe import _build_balanced_splits, _disjoint_pools  # noqa: E402
from probes.unified_text_planning_and_rule_scaling_probe import (  # noqa: E402
    ACT_NAMES,
    FixedWindowTextWorld,
    _extract_crosswoz_dialogue_act_pairs,
)

OUT_JSON = ROOT / "results" / "structured_text" / "hierarchical_stage_text_probe.json"
MACRO_NAMES = ["crosswoz", "c3_daily", "tianji", "stories_simple"]


class PrefixRouter:
    """Cache predictions for identical observed prefixes only, never by document ID."""

    def __init__(self, macro_fn, sub_fn, macro_len, sub_len, newline):
        self.macro = lru_cache(maxsize=16384)(macro_fn)
        self.sub = lru_cache(maxsize=4096)(sub_fn)
        self.macro_len, self.sub_len, self.newline = macro_len, sub_len, newline

    def dialogue_act(self, prefix):
        # Classify a reply from the preceding turn. Never read the reply's label.
        turns = np.flatnonzero(np.asarray(prefix) == self.newline)
        if len(turns) % 2 == 0:
            return len(ACT_NAMES)
        end = int(turns[-1])
        return self.sub(tuple(prefix[max(0, end - self.sub_len):end]))

    def __call__(self, prefix):
        macro, margin = self.macro(tuple(prefix[:self.macro_len]))
        return macro, self.dialogue_act(prefix) if macro == 0 else 0, margin


def _rule_streams(adapter, train, dev, router, vocab_size):
    """Both arms use the same disjoint fit/validation documents."""
    tr = {k: _extract_stream(adapter, docs) for k, docs in train.items()}
    va = {k: _extract_stream(adapter, docs) for k, docs in dev.items()}
    for streams, docs in ((tr, train), (va, dev)):
        streams["flat"] = tuple(
            [v for k in docs for v in streams[k][col]] for col in range(3)
        )
        # Add predicted sub-stages only to the dialogue arm, not the shared inputs.
        feats = [f.copy() for f in streams[0][0]]
        streams[0] = (feats, *streams[0][1:])
        i = 0
        for seq in docs[0]:
            for p in np.flatnonzero(seq[1:] > 0):
                f = feats[i]
                sub = router.dialogue_act(seq[:p + 1])
                f["_sub"] = sub
                f["_sub_t0"] = sub * vocab_size + f["t0"]
                i += 1
        assert i == len(feats)
    return tr, va


def _take_docs(texts: Sequence[str], stoi: Dict[str, int], target_chars: int) -> List[np.ndarray]:
    out, tot = [], 0
    for t in texts:
        out.append(np.array([stoi.get(c, 0) for c in t], dtype=np.int32))
        tot += len(t)
        if tot >= target_chars:
            break
    return out


def _extract_stream(ad: NeuralTextFeatureAdapter, docs: Sequence[np.ndarray]):
    fs, ys, eks = [], [], []
    for d_i, seq in enumerate(docs):
        f_d, y_d, ek_d = ad.extract_document(seq)
        fs.extend(f_d)
        ys.extend(y_d)
        eks.extend([(d_i, ek) for ek in ek_d])
    return fs, ys, eks


def _scored_prefixes(docs):
    """Match extract_document's valid targets, including short docs and OOV gaps."""
    for doc_id, seq in enumerate(docs):
        for pos in np.flatnonzero(seq[1:] > 0):
            yield doc_id, seq[:pos + 1]


def _fresh_memory(memory):
    """Share trained records read-only, with fresh calibration for each test genre."""
    if isinstance(memory, ScopedEpisodeMemory):
        view = ScopedEpisodeMemory(memory.num_classes, alpha=memory.alpha, prior_k=memory.prior_k)
        view._global_long = _fresh_memory(memory._global_long)
        view._scoped_long = {k: _fresh_memory(m) for k, m in memory._scoped_long.items()}
    else:
        view = EpisodeMemory(memory.num_classes, alpha=memory.alpha, prior_k=memory.prior_k)
        view._long_term = memory._long_term
    return view


def _predict_system_action(sys_u, toks: Sequence[int], V: int, ctx_len: int, n_act: int) -> int:
    win = np.zeros(ctx_len, dtype=np.float32)
    arr = np.asarray(toks, dtype=np.int32)[-ctx_len:]
    if len(arr) > 0:
        win[-len(arr):] = arr.astype(np.float32) / float(V)
    obs = np.concatenate([win, np.array([0.0], dtype=np.float32)])
    hist = np.zeros(max(int(sys_u.config.max_history), 1), dtype=float)
    sys_u.encoder.reset()
    st = sys_u._compose(sys_u.encoder.encode(obs, hist).as_array())
    plan = sys_u.planner.plan(st, sys_u.world, sys_u.value, sys_u.objective, tuple(range(n_act)), hist)
    return int(plan.first_action)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast ~20s verification")
    ap.add_argument("--output", type=Path, default=OUT_JSON, help="Full evaluation JSON output path")
    args = ap.parse_args()

    t_all = time.perf_counter()
    with MODEL_A_579M.open("rb") as f:
        bundle = pickle.load(f)
    encoder = bundle["model"]  # Strictly perceptual feature extractor ONLY; W_out NEVER used!
    encoder.params.pop("W_out", None)
    encoder.params.pop("b_out", None)
    vocab: List[str] = bundle["vocab"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)
    splits = _build_balanced_splits()
    by_macro, dev = _disjoint_pools(splits, stoi)

    # =========================================================================
    # 1. Train Level-2 Macro-Regime Classifier on Unified build_search_system (0 NN logits!)
    # =========================================================================
    print("=== [Level 2] Training Unified Macro-Regime Classifier (build_search_system, 0 NN logits) ===", flush=True)
    ctx_l2 = 24
    l2_samples: List[Tuple[np.ndarray, int]] = []
    n_per_m = 30 if args.smoke else 90
    macro_pools = {
        0: by_macro["crosswoz"],
        1: by_macro["c3"],
        2: by_macro["tianji"],
    }
    for m_id, pool in macro_pools.items():
        cnt = 0
        for txt in pool:
            clean = txt
            if len(clean) >= 16:
                arr = np.array([stoi.get(c, 0) for c in clean[:ctx_l2]], dtype=np.int32)
                l2_samples.append((arr, m_id))
                cnt += 1
                if cnt >= n_per_m:
                    break
    # Macro 3 (stories_simple): sample 50/50 from BOTH stories AND simple sentences!
    for sub_pool, need in ((by_macro["stories"], n_per_m // 2), (by_macro["simple"], n_per_m - n_per_m // 2)):
        cnt = 0
        for txt in sub_pool:
            clean = txt
            if len(clean) >= 10:
                arr = np.array([stoi.get(c, 0) for c in clean[:ctx_l2]], dtype=np.int32)
                l2_samples.append((arr, 3))
                cnt += 1
                if cnt >= need:
                    break
    pe_l2 = NeuralPerceptualEncoder(encoder, vocab_size=V, ctx_len=ctx_l2, proj_dim=16, obs_is_normalized=True, append_raw_tail=1, max_window=ctx_l2)
    pe_l2.fit_unsupervised([t for t, _ in l2_samples[:200]])
    cfg_l2 = SystemConfig(rounds=2 if args.smoke else 4, steps_per_round=140 if args.smoke else 360, max_episode_steps=1, horizon=1, gamma=0.0, max_history=1, seed=31)
    sys_l2 = build_search_system(
        lambda sd: connect_world(FixedWindowTextWorld(l2_samples, V, 4, ctx_len=ctx_l2, seed=int(sd)), action_space=(0, 1, 2, 3)),
        cfg_l2, encoder=pe_l2, value_aggregation="path", value_weight=10.0, risk_weight=0.0,
    )
    sys_l2.run()

    # =========================================================================
    # 2. Train Level-1 Within-Stage Sub-Act & Termination Detector on CrossWOZ (0 NN logits!)
    # =========================================================================
    print("=== [Level 1] Training Unified Sub-Stage & Stage-Completion Detector (build_search_system) ===", flush=True)
    ctx_l1 = 28
    tr_cw_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    l1_samples = _extract_crosswoz_dialogue_act_pairs(tr_cw_rows[:1200], stoi, max_per_class=25 if args.smoke else 80)
    pe_l1 = NeuralPerceptualEncoder(encoder, vocab_size=V, ctx_len=ctx_l1, proj_dim=16, obs_is_normalized=True, append_raw_tail=1, max_window=ctx_l1)
    pe_l1.fit_unsupervised([t for t, _ in l1_samples[:200]])
    cfg_l1 = SystemConfig(rounds=2 if args.smoke else 4, steps_per_round=140 if args.smoke else 400, max_episode_steps=1, horizon=1, gamma=0.0, max_history=1, seed=37)
    sys_l1 = build_search_system(
        lambda sd: connect_world(FixedWindowTextWorld(l1_samples, V, 6, ctx_len=ctx_l1, seed=int(sd)), action_space=tuple(range(6))),
        cfg_l1, encoder=pe_l1, value_aggregation="path", value_weight=10.0, risk_weight=0.0,
    )
    sys_l1.run()

    # =========================================================================
    # 3. Build Shared Perceptual Adapter + Flat Global vs Hierarchical Scoped Level-0 Cores!
    # =========================================================================
    print("=== [Level 0] Building Flat Global vs Hierarchical Scoped Non-Neural Cores (0 NN logits!) ===", flush=True)
    chars_per_macro = 6000 if args.smoke else 75000  # Limit per scope, subject to available unique docs.
    docs_by_macro: Dict[int, List[np.ndarray]] = {
        0: _take_docs(by_macro["crosswoz"], stoi, chars_per_macro),
        1: _take_docs(by_macro["c3"], stoi, chars_per_macro),
        2: _take_docs(by_macro["tianji"], stoi, chars_per_macro),
        3: _take_docs(by_macro["stories"], stoi, chars_per_macro // 2)
        + _take_docs(by_macro["simple"], stoi, chars_per_macro - chars_per_macro // 2),
    }
    all_tr_docs = [d for m_id in range(4) for d in docs_by_macro[m_id]]
    validation = {
        i: _take_docs(dev[name], stoi, 1000 if args.smoke else 5000)
        for i, name in enumerate(("crosswoz", "c3", "tianji", "stories", "simple"))
    }
    validation[3].extend(validation.pop(4))

    k_st = 48 if args.smoke else 192
    adapter = NeuralTextFeatureAdapter(
        encoder,
        TextAdapterConfig(k_state=k_st, k_mem=32 if args.smoke else 64, k_prev_seg=16 if args.smoke else 32, max_fit_samples=32000, seed=19, include_surface=True),
    )
    idx = np.random.default_rng(19).permutation(len(all_tr_docs))[:400]
    ad_stats = adapter.fit_unsupervised([all_tr_docs[i] for i in idx])
    print(f"  Perceptual Adapter (0 W_out): {ad_stats}", flush=True)

    wl = ("t0", "bg01", "tg012", "p_state", "p_mem", "p_prev", "p_st_t0", "p_mem_t0", "p_st_bg01")
    wl_cw = wl + ("_sub_t0",)
    router = PrefixRouter(
        lambda x: (_predict_system_action(sys_l2, x, V, ctx_l2, 4), 1.0),
        lambda x: _predict_system_action(sys_l1, x, V, ctx_l1, 6),
        ctx_l2, ctx_l1, stoi.get("\n", -1),
    )
    macro_streams, val_streams = _rule_streams(adapter, docs_by_macro, validation, router, V)
    flat_tr_f, flat_tr_y, flat_tr_eks = macro_streams["flat"]
    va_f_all, va_y_all, _ = val_streams["flat"]

    # --- Arm A: Flat Global Non-Neural (mixed KB + mixed Long-Term Episode Bank) ---
    kb_flat = StandaloneRuleKB(num_classes=V, alpha=2.5, evidence_prior_k=6.0)
    kb_flat.discover_depth1(
        flat_tr_f, flat_tr_y, va_f_all, va_y_all,
        min_train_support=4, min_val_support=2, min_precision=0.20, min_prior_gain=0.12,
        max_rules=800 if args.smoke else 7000, feature_whitelist=wl,
    )
    kb_flat.discover_recursive_compositions(
        flat_tr_f, flat_tr_y, va_f_all, va_y_all,
        source_depth=1, min_train_support=4, min_val_support=2, min_precision=0.45,
        min_parent_prec_gain=0.06, min_parent_nll_gain=0.08,
        max_new_rules=200 if args.smoke else 1600, max_parents=260, min_bic_gain=1.5,
    )
    ep_flat_lt = EpisodeMemory(V, alpha=0.25, prior_k=2.0)
    for y_i, (_, ek_i) in zip(flat_tr_y, flat_tr_eks):
        lk = [k for k in ek_i if k[0] in ("s4", "s3")]
        if lk:
            ep_flat_lt.record(lk, y_i, episodic=False, long_term=True)

    # --- Arm B: Hierarchical Scoped Non-Neural (Per-Regime Scoped KB + Scoped Long-Term Bank!) ---
    scoped_kbs: Dict[int, StandaloneRuleKB] = {}
    scoped_mem = ScopedEpisodeMemory(V, alpha=0.25, prior_k=2.0)
    for m_id in range(4):
        mf, my, meks = macro_streams[m_id]
        vf, vy, _ = val_streams[m_id]
        kb_m = StandaloneRuleKB(num_classes=V, alpha=2.5, evidence_prior_k=6.0)
        kb_m.discover_depth1(
            mf, my, vf, vy,
            min_train_support=3, min_val_support=2, min_precision=0.20, min_prior_gain=0.12,
            max_rules=350 if args.smoke else 2800, feature_whitelist=(wl_cw if m_id == 0 else wl),
        )
        kb_m.discover_recursive_compositions(
            mf, my, vf, vy,
            source_depth=1, min_train_support=3, min_val_support=2, min_precision=0.45,
            min_parent_prec_gain=0.06, min_parent_nll_gain=0.08,
            max_new_rules=120 if args.smoke else 700, max_parents=180, min_bic_gain=1.5,
        )
        scoped_kbs[m_id] = kb_m
        for y_i, (_, ek_i) in zip(my, meks):
            lk = [k for k in ek_i if k[0] in ("s4", "s3")]
            if lk:
                scoped_mem.record_long_term(m_id, lk, y_i, also_global=False)

    # Smooth scoped priors gently with global vocabulary background (prevents sparse tail NLL spikes!)
    _prior_smoother = HierarchicalStageController(V, scoped_kbs=scoped_kbs, fallback_kb=kb_flat, scoped_memory=scoped_mem)
    _prior_smoother.smooth_scoped_priors(global_blend=0.25)

    print(
        f"  Flat KB rules={len(kb_flat.active_rules())}, global_LT={len(ep_flat_lt._long_term):,}\n"
        f"  Scoped KBs={ {MACRO_NAMES[k]: len(v.active_rules()) for k, v in scoped_kbs.items()} }\n"
        f"  Scoped LT keys={ {MACRO_NAMES[k]: v for k, v in scoped_mem.scope_key_counts().items()} }",
        flush=True,
    )

    # =========================================================================
    # 4. Head-to-Head Blind Evaluation Across ALL 6 Real Chinese Genres (0 NN logits!)
    # =========================================================================
    print("\n=== [Blind Eval] Flat Global vs Hierarchical Scoped (Level 2 Predicted Causally From Prefix!) ===", flush=True)
    nl_tok = stoi.get("\n", -1)
    period_tok = stoi.get("。", -1)
    q_tok = stoi.get("？", -1)
    ex_tok = stoi.get("！", -1)

    eval_report: Dict[str, Any] = {}
    tot_flat_h = tot_hier_h = tot_n = 0
    tot_flat_nll = tot_hier_nll = 0.0

    for item in splits["test_topics"]:
        g_name, g_texts = item[0], item[-1]
        g_docs = _take_docs(g_texts, stoi, 2000 if args.smoke else 6000)
        te_f, te_y, te_eks = _extract_stream(adapter, g_docs)

        # Only the last actually scored route per document is used in the histogram.
        doc_pred_macro: Dict[int, int] = {}

        # Arm A: Flat Global
        ep_a = _fresh_memory(ep_flat_lt)
        sys_a = ModularPeerSystem(V, rule_kb=kb_flat, episode_memory=ep_a, arbiter=PeerEvidenceArbiter(ema_decay=0.98))
        p_a: List[np.ndarray] = []
        prev_d = -1
        for feats, y, (d_i, ek) in zip(te_f, te_y, te_eks):
            if d_i != prev_d:
                sys_a.episode_memory.reset_episode()
                prev_d = d_i
            pr, preds, _ = sys_a.predict(feats, neural_probs=None, episode_keys=ek, use_neural=False, use_rules=True, use_episode=True)
            p_a.append(pr)
            sys_a.observe_feedback(feats, y, preds, episode_keys=ek, update_rules=False, update_episode_short=True, update_arbiter=True)
        m_a = _metrics_from_probs(p_a, te_y)
        m_a["ppl"] = round(math.exp(min(m_a["nll"], 20.0)), 2)

        # Arm B: Hierarchical Scoped (routed purely by causal Level-2 + Level-1 prediction!)
        ctrl_b = HierarchicalStageController(
            V,
            scoped_kbs=scoped_kbs,
            fallback_kb=kb_flat,
            scoped_memory=_fresh_memory(scoped_mem),
            terminal_sub_stages={5},
            boundary_tokens={t for t in (nl_tok,) if t > 0},
        )
        p_b: List[np.ndarray] = []
        prev_d = -1
        for feats, y, (d_i, ek), (raw_id, prefix_seq) in zip(
            te_f, te_y, te_eks, _scored_prefixes(g_docs), strict=True
        ):
            assert d_i == raw_id
            if d_i != prev_d:
                ctrl_b.scoped_memory.reset_episode()
                prev_d = d_i
            m_pred, cur_sub, _ = router(prefix_seq)
            doc_pred_macro[d_i] = m_pred
            cur_sub_eval = cur_sub if m_pred == 0 else None
            pr, preds, _ = ctrl_b.predict_next_symbol(
                feats, ek, macro_stage=m_pred, sub_stage=cur_sub_eval, allow_fallback_kb=True, allow_global_ep_fallback=False,
            )
            p_b.append(pr)
            ctrl_b.observe_symbol_feedback(y, preds, ek, macro_stage=m_pred)
        assert len(p_a) == len(p_b) == len(te_y)
        m_b = _metrics_from_probs(p_b, te_y)
        m_b["ppl"] = round(math.exp(min(m_b["nll"], 20.0)), 2)

        # Record how Level 2 routed this blind genre
        route_hist = {MACRO_NAMES[m]: sum(1 for v in doc_pred_macro.values() if v == m) for m in range(4)}
        eval_report[g_name] = {
            "tokens": len(te_y),
            "level2_causal_routing": route_hist,
            "flat_global": m_a,
            "hierarchical_scoped": m_b,
            "delta_hits": m_b["hits"] - m_a["hits"],
            "delta_ppl": round(m_b["ppl"] - m_a["ppl"], 2),
        }
        tot_flat_h += m_a["hits"]
        tot_hier_h += m_b["hits"]
        tot_n += m_a["n"]
        tot_flat_nll += m_a["nll"] * m_a["n"]
        tot_hier_nll += m_b["nll"] * m_b["n"]
        print(
            f"  [{g_name:18s}] Flat={m_a['acc']*100:5.2f}% (PPL {m_a['ppl']:6.1f}) -> "
            f"HierScoped={m_b['acc']*100:5.2f}% (PPL {m_b['ppl']:6.1f}, hits={m_b['hits']-m_a['hits']:+4d}, dPPL={m_b['ppl']-m_a['ppl']:+6.1f}) | "
            f"L2_route={route_hist}",
            flush=True,
        )

    macro_flat_acc = round(tot_flat_h / max(tot_n, 1), 4)
    macro_hier_acc = round(tot_hier_h / max(tot_n, 1), 4)
    macro_flat_ppl = round(math.exp(min(tot_flat_nll / max(tot_n, 1), 20.0)), 2)
    macro_hier_ppl = round(math.exp(min(tot_hier_nll / max(tot_n, 1), 20.0)), 2)
    print(
        f"\n  6-Genre pooled: Flat={macro_flat_acc*100:.2f}% (GeoPPL {macro_flat_ppl:.1f}) -> "
        f"HierScoped={macro_hier_acc*100:.2f}% (GeoPPL {macro_hier_ppl:.1f}, hits={tot_hier_h-tot_flat_h:+d})",
        flush=True,
    )

    # =========================================================================
    # 5. Live Multi-Stage Closed-Loop Continuations with Explicit Stage Handoff (0 NN logits!)
    # =========================================================================
    print("\n=== [Live Multi-Stage Closed-Loop Generation (ZERO W_out logits!)] ===", flush=True)

    def extract_step(seq_toks: Sequence[int]):
        fl, _, ekl = adapter.extract_document(list(seq_toks) + [1])
        return fl[-1], ekl[-1]

    ctrl_gen = HierarchicalStageController(
        V,
        scoped_kbs=scoped_kbs,
        fallback_kb=kb_flat,
        scoped_memory=scoped_mem,
        terminal_sub_stages={5},  # Close_Dialogue: when this stage finishes its span, dialogue completes cleanly!
        boundary_tokens={t for t in (nl_tok,) if t > 0},
        max_stage_len=32,
        min_stage_len=4,
    )
    ctrl_gen_prose = HierarchicalStageController(
        V,
        scoped_kbs=scoped_kbs,
        fallback_kb=kb_flat,
        scoped_memory=scoped_mem,
        terminal_sub_stages=set(),
        boundary_tokens={t for t in (period_tok, q_tok, ex_tok, nl_tok) if t > 0},
        max_stage_len=28,
        min_stage_len=6,
    )

    live_prompts = [
        ("crosswoz_dialogue", "你好，我想找一个评分4.5分以上的景点游玩，给我推荐一个吧。\n推荐您去八达岭长城游玩。\n这个景点的"),
        ("story_cat_fishing", "从前有一只小猫去河边钓鱼，它看见一条大鱼游了过来，"),
        ("tianji_etiquette", "领导给我敬酒时我应该怎么回敬才显得得体？\n"),
    ]
    gen_records = []
    for name, prompt in live_prompts:
        ptoks = [stoi.get(c, 0) for c in prompt]
        init_m, init_s, init_mg = router(ptoks)
        is_dialogue = init_m == 0
        c_use = ctrl_gen if is_dialogue else ctrl_gen_prose
        gen_ids, traces = c_use.generate_multistage(
            ptoks,
            extract_step,
            init_macro_stage=init_m,
            init_sub_stage=init_s,
            macro_confidence=init_mg,
            stage_predictor=router,
            allow_fallback_kb=True,
            max_stages=4,
            max_total_tokens=90,
            temperature=0.35,
            seed=2026,
        )
        gen_txt = "".join(vocab[t] for t in gen_ids)
        trace_summary = [
            {
                "stage": tr.stage_index,
                "macro": MACRO_NAMES[tr.macro_stage],
                "sub": ACT_NAMES[tr.sub_stage] if is_dialogue and 0 <= tr.sub_stage < len(ACT_NAMES) else tr.sub_stage,
                "text": "".join(vocab[t] for t in tr.generated_tokens).replace("\n", " / "),
                "handoff": tr.handoff_reason,
                "next_sub": ACT_NAMES[tr.next_sub_stage] if is_dialogue and 0 <= tr.next_sub_stage < len(ACT_NAMES) else tr.next_sub_stage,
                "sources": tr.source_counts,
            }
            for tr in traces
        ]
        gen_records.append({"name": name, "detected_macro": MACRO_NAMES[init_m], "prompt": prompt, "generated": gen_txt, "stages": trace_summary})
        print(f"\n  [{name}] detected_L2={MACRO_NAMES[init_m]}", flush=True)
        print(f"    PROMPT: {prompt.replace(chr(10), ' / ')}", flush=True)
        print(f"    GEN:    {gen_txt.replace(chr(10), ' / ')}", flush=True)
        for ts in trace_summary:
            print(f"      -> Stage {ts['stage']} [{ts['macro']}/{ts['sub']}] ({ts['handoff']} -> {ts['next_sub']}): {ts['text']} | src={ts['sources']}", flush=True)

    summary = {
        "mode": "smoke" if args.smoke else "full",
        "evaluation": {
            "routing": "observed_prefix_only",
            "route_histogram": "last_scored_prefix_per_document",
            "fit_positions": len(flat_tr_y),
            "validation_positions": len(va_y_all),
            "validation_source": "disjoint_dev_es_by_domain",
            "positions": tot_n,
            "stage_supervision": "source domain and dialogue act labels",
        },
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "macro_summary": {
            "flat_top1": macro_flat_acc,
            "hier_scoped_top1": macro_hier_acc,
            "flat_geomean_ppl": macro_flat_ppl,
            "hier_scoped_geomean_ppl": macro_hier_ppl,
            "delta_hits": tot_hier_h - tot_flat_h,
        },
        "genres": eval_report,
        "live_multistage_generations": gen_records,
    }
    print(f"\n=== COMPLETED IN {summary['elapsed_sec']}s ===", flush=True)
    if not args.smoke:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
