"""Hierarchical Multi-Stage Closed-Loop Chinese Text Probe (Level 2 -> Level 1 -> Level 0).

Connects our unified ``core.arch.build_search_system`` (Level 2 macro-regime detection +
Level 1 within-stage sub-act & completion handoff) directly to our 100%-non-neural
``HierarchicalStageController`` (Level 0 scoped ``StandaloneRuleKB`` + ``ScopedEpisodeMemory``)
— with ZERO neural output head (``W_out`` completely stripped!).

Head-to-head A/B on ALL 6 real Chinese blind test genres:
  - Arm A (Flat Global Non-Neural): single mixed KB + global long-term phrase bank
  - Arm B (Hierarchical Scoped Non-Neural): Level 2 detects macro-regime causally from prefix
    (NO ground-truth genre label leaked!) -> scopes Level 0 KB + long-term memory + Level 1
    stage-completion handoff -> next stage transition!

Also runs live unedited multi-stage generations (ZERO neural logits) testing:
  1. ``Stories`` ("小猫钓鱼") — verifies elimination of CrossWOZ/全聚德 cross-regime hijacking!
  2. ``CrossWOZ`` ("八达岭长城") — shows explicit stage-by-stage handoff trace & clean completion!
  3. ``Tianji`` (敬酒礼仪) — shows clean regime-scoped continuation!

Supports ``--smoke`` for fast ~20s verification before full run.
"""
from __future__ import annotations

import argparse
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
from core.arch.peer_planner import TransitionRuleKB  # noqa: E402
from probes.architecture_independence_diagnostic import MODEL_A_579M, _metrics_from_probs  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import _load_jsonl  # noqa: E402
from probes.multitopic_balanced_full_stack_probe import _build_balanced_splits  # noqa: E402
from probes.unified_text_planning_and_rule_scaling_probe import (  # noqa: E402
    ACT_NAMES,
    FixedWindowTextWorld,
    _classify_sys_reply_act,
    _extract_crosswoz_dialogue_act_pairs,
)

OUT_JSON = ROOT / "results" / "structured_text" / "hierarchical_stage_text_probe.json"
MACRO_NAMES = ["crosswoz", "c3_daily", "tianji", "stories_simple"]


def _split_train_by_macro(splits: Dict[str, Any]) -> Dict[str, List[str]]:
    """Recover the exact per-corpus slices from ``splits['train']`` using ``train_mix_stats``."""
    mix = splits["train_mix_stats"]
    tr = splits["train"]
    c0 = mix["crosswoz"]["docs"]
    c1 = c0 + mix["c3"]["docs"]
    c2 = c1 + mix["tianji"]["docs"]
    c3 = c2 + mix["stories_x3"]["docs"]
    return {
        "crosswoz": list(tr[:c0]),
        "c3": list(tr[c0:c1]),
        "tianji": list(tr[c1:c2]),
        "stories": list(tr[c2:c3]),
        "simple": list(tr[c3:]),
    }


def _annotate_crosswoz_substage(
    docs_text: Sequence[str],
    docs_toks: Sequence[np.ndarray],
    feats_list: List[Dict[str, int]],
    V: int,
) -> None:
    """Attach explicit Level-1 sub-stage (``_sub``, ``_sub_t0``) onto CrossWOZ training turns.

    Every character inside a system turn receives its dialogue-act stage (0..5),
    so Level-0 scoped rules learn stage-conditioned phrasing (e.g. ``Close_Dialogue``
    immediately after ``\\n`` -> ``不客气！祝您生活愉快！``).
    """
    idx = 0
    for txt, seq in zip(docs_text, docs_toks):
        n = len(seq) - 1
        if n <= 0:
            continue
        lines = txt.split("\n")
        char_sub: List[int] = []
        for li, line in enumerate(lines):
            sub_id = _classify_sys_reply_act(line) if (li % 2 == 1) else 6
            # Position predicting the char at p uses the sub-stage of the line being generated!
            char_sub.extend([sub_id] * len(line))
            if li < len(lines) - 1:
                # The '\n' itself ends the current line
                char_sub.append(sub_id)
        for p in range(n):
            if int(seq[p + 1]) <= 0:
                continue
            # feats_list[idx] predicts seq[p + 1] given seq[:p + 1]
            s_tgt = char_sub[p + 1] if (p + 1) < len(char_sub) else 6
            f = feats_list[idx]
            f["_sub"] = int(s_tgt)
            if "t0" in f:
                f["_sub_t0"] = int(s_tgt) * V + int(f["t0"])
            idx += 1
    assert idx == len(feats_list), f"substage alignment mismatch: {idx} vs {len(feats_list)}"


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
    args = ap.parse_args()

    t_all = time.perf_counter()
    with MODEL_A_579M.open("rb") as f:
        bundle = pickle.load(f)
    encoder = bundle["model"]  # Strictly perceptual feature extractor ONLY; W_out NEVER used!
    vocab: List[str] = bundle["vocab"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)
    splits = _build_balanced_splits()
    by_macro = _split_train_by_macro(splits)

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
            clean = txt.replace("\n", " ").strip()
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
            clean = txt.replace("\n", " ").strip()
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
    chars_per_macro = 6000 if args.smoke else 75000  # 4 x 75k = 300k total (exact same budget as Flat!)
    docs_by_macro: Dict[int, List[np.ndarray]] = {
        0: _take_docs(by_macro["crosswoz"], stoi, chars_per_macro),
        1: _take_docs(by_macro["c3"], stoi, chars_per_macro),
        2: _take_docs(by_macro["tianji"], stoi, chars_per_macro),
        3: _take_docs(by_macro["stories"], stoi, chars_per_macro // 2)
        + _take_docs(by_macro["simple"], stoi, chars_per_macro - chars_per_macro // 2),
    }
    cw_tr_texts = by_macro["crosswoz"][: len(docs_by_macro[0])]
    all_tr_docs = [d for m_id in range(4) for d in docs_by_macro[m_id]]
    va_docs = _take_docs(splits["dev_es"], stoi, 5000 if args.smoke else 24000)

    k_st = 48 if args.smoke else 192
    adapter = NeuralTextFeatureAdapter(
        encoder,
        TextAdapterConfig(k_state=k_st, k_mem=32 if args.smoke else 64, k_prev_seg=16 if args.smoke else 32, max_fit_samples=32000, seed=19, include_surface=True),
    )
    ad_stats = adapter.fit_unsupervised(all_tr_docs[:400])
    print(f"  Perceptual Adapter (0 W_out): {ad_stats}", flush=True)

    wl = ("t0", "bg01", "tg012", "p_state", "p_mem", "p_prev", "p_st_t0", "p_mem_t0", "p_st_bg01")
    wl_cw = wl + ("_sub_t0",)
    va_f_all, va_y_all, _ = _extract_stream(adapter, va_docs)

    # Extract per-macro training streams ONCE
    macro_streams = {m_id: _extract_stream(adapter, docs_by_macro[m_id]) for m_id in range(4)}
    # Annotate CrossWOZ stream with Level-1 sub-stages so Level-0 rules learn sub-stage realization!
    _annotate_crosswoz_substage(cw_tr_texts, docs_by_macro[0], macro_streams[0][0], V)
    flat_tr_f = [x for m_id in range(4) for x in macro_streams[m_id][0]]
    flat_tr_y = [x for m_id in range(4) for x in macro_streams[m_id][1]]
    flat_tr_eks = [x for m_id in range(4) for x in macro_streams[m_id][2]]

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
    # Split each macro's own data 80/20 internally for per-regime rule discovery (zero test leakage!)
    scoped_kbs: Dict[int, StandaloneRuleKB] = {}
    scoped_mem = ScopedEpisodeMemory(V, alpha=0.25, prior_k=2.0)
    for m_id in range(4):
        mf, my, meks = macro_streams[m_id]
        cut = max(int(0.80 * len(my)), 10)
        kb_m = StandaloneRuleKB(num_classes=V, alpha=2.5, evidence_prior_k=6.0)
        kb_m.discover_depth1(
            mf[:cut], my[:cut], mf[cut:], my[cut:],
            min_train_support=3, min_val_support=2, min_precision=0.20, min_prior_gain=0.12,
            max_rules=350 if args.smoke else 2800, feature_whitelist=(wl_cw if m_id == 0 else wl),
        )
        kb_m.discover_recursive_compositions(
            mf[:cut], my[:cut], mf[cut:], my[cut:],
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

        # Predict macro_stage CAUSALLY for each doc using ONLY its first 24 chars (NO ground-truth genre label!)
        doc_pred_macro: Dict[int, int] = {}
        for d_i, seq in enumerate(g_docs):
            doc_pred_macro[d_i] = _predict_system_action(sys_l2, seq[:ctx_l2], V, ctx_l2, 4)

        # Arm A: Flat Global
        ep_a = EpisodeMemory(V, alpha=0.25, prior_k=2.0)
        ep_a._long_term = ep_flat_lt._long_term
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
            scoped_memory=scoped_mem,
            terminal_sub_stages={5},
            boundary_tokens={t for t in (nl_tok,) if t > 0},
        )
        p_b: List[np.ndarray] = []
        valid_pos_by_doc = [[p for p in range(len(s) - 1) if int(s[p + 1]) > 0] for s in g_docs]
        prev_d = -1
        cur_sub_eval: int | None = None
        doc_k = 0
        turn_idx = 0
        for feats, y, (d_i, ek) in zip(te_f, te_y, te_eks):
            if d_i != prev_d:
                ctrl_b.scoped_memory.reset_episode()
                prev_d = d_i
                doc_k = 0
                turn_idx = 0
                cur_sub_eval = 6 if doc_pred_macro[d_i] == 0 else None
            m_pred = doc_pred_macro[d_i]
            # On CrossWOZ dialogue, when a turn ends at '\n', Level 1 predicts the NEXT system sub-stage causally!
            if m_pred == 0 and feats.get("t0") == nl_tok:
                turn_idx += 1
                if turn_idx % 2 == 1:
                    raw_p = valid_pos_by_doc[d_i][doc_k]
                    prefix_seq = g_docs[d_i][: raw_p + 1]
                    cur_sub_eval = _predict_system_action(sys_l1, prefix_seq[-ctx_l1:], V, ctx_l1, 6)
                else:
                    cur_sub_eval = 6
            pr, preds, _ = ctrl_b.predict_next_symbol(
                feats, ek, macro_stage=m_pred, sub_stage=cur_sub_eval, allow_fallback_kb=True, allow_global_ep_fallback=False,
            )
            p_b.append(pr)
            ctrl_b.observe_symbol_feedback(y, preds, ek, macro_stage=m_pred)
            doc_k += 1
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
        f"\n  6-Genre Macro: Flat={macro_flat_acc*100:.2f}% (GeoPPL {macro_flat_ppl:.1f}) -> "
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

    def stage_handoff_predictor(seq_toks: Sequence[int]) -> Tuple[int, int]:
        # Re-evaluate Level 2 macro regime + Level 1 sub-stage causally from the generated dialogue!
        m_id = _predict_system_action(sys_l2, seq_toks[:ctx_l2], V, ctx_l2, 4)
        if m_id == 0:  # CrossWOZ multi-turn dialogue: Level 1 predicts next response strategy / Close_Dialogue!
            sub_id = _predict_system_action(sys_l1, seq_toks[-ctx_l1:], V, ctx_l1, 6)
            return m_id, sub_id
        return m_id, 0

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
        ("crosswoz_dialogue", "你好，我想找一个评分4.5分以上的景点游玩，给我推荐一个吧。\n推荐您去八达岭长城游玩。\n这个景点的", True),
        ("story_cat_fishing", "从前有一只小猫去河边钓鱼，它看见一条大鱼游了过来，", False),
        ("tianji_etiquette", "领导给我敬酒时我应该怎么回敬才显得得体？\n", False),
    ]
    gen_records = []
    for name, prompt, is_dialogue in live_prompts:
        ptoks = [stoi.get(c, 0) for c in prompt]
        init_m = _predict_system_action(sys_l2, ptoks[:ctx_l2], V, ctx_l2, 4)
        init_s = _predict_system_action(sys_l1, ptoks[-ctx_l1:], V, ctx_l1, 6) if is_dialogue else 0
        c_use = ctrl_gen if is_dialogue else ctrl_gen_prose
        gen_ids, traces = c_use.generate_multistage(
            ptoks,
            extract_step,
            init_macro_stage=init_m,
            init_sub_stage=init_s,
            stage_predictor=stage_handoff_predictor if is_dialogue else None,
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
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
