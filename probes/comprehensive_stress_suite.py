"""Comprehensive 10-Scenario Stress Suite for Neural-Decoupled Peer Architecture.

Deliberately designed to TRY TO BREAK ``core.arch.peer_knowledge`` and ``core.arch.peer_planner``
across adversarial, stochastic, partially observable, delayed-action, sparse-goal, multi-physics,
and 6-genre real Chinese text scenarios — reporting EVERY strength AND failure transparently:

  S1.  Reverse Conflict: Stale/Wrong RuleKB vs Accurate NN (does arbiter switch BACK to NN?)
  S2.  High Label Noise (30% corrupted targets + 6 distractor features): false-rule resistance
  S3.  Stochastic Planning (25% random slip + risky shortcut vs safe detour + mid-run shift)
  S4.  Partial Observability (POMDP): identical state obs disambiguated only by cue 6 steps ago
  S5.  Deep 10-Step Planning Trap: dead-end greedy trap vs bidirectional (5+5) meeting
  S6.  Real DelayedPendulum (lag=2, 3-action torque): pure self-supervised dynamics + torque shift
  S7.  Real Flappy Bird (lethal pipes, cap=600): pure self-supervised dynamics + gravity shift
  S8.  Real DelayedMountainCar (3-action sparse goal): anti-greedy momentum swing-back planning
  S9.  Real DelayedCartPole (lag=2): impact of 2-frame action delay (without vs with pending queue)
  S10. All 6 Real Chinese Text Genres (CrossWOZ, C3, Stories, Tianji, Simple, OOD Wiki) with 5.79M NN
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.input_adapter import (  # noqa: E402
    NeuralTextFeatureAdapter,
    RawSurfaceTextAdapter,
    TextAdapterConfig,
)
from core.arch.peer_knowledge import (  # noqa: E402
    EpisodeMemory,
    ModularPeerSystem,
    PeerEvidenceArbiter,
    PeerPrediction,
    StandaloneRuleKB,
)
from core.arch.peer_planner import BidirectionalPeerPlanner, StateKey  # noqa: E402
from core.legacy.env.cartpole_env import DelayedCartPole  # noqa: E402
from core.legacy.env.flappy import Flappy  # noqa: E402
from core.legacy.env.mountaincar_env import DelayedMountainCar  # noqa: E402
from core.legacy.env.pendulum_env import DelayedPendulum  # noqa: E402
from probes.architecture_independence_diagnostic import (  # noqa: E402
    MODEL_A_579M,
    SwappableMLP,
    _extract_text_stream,
    _metrics_from_probs,
)
from probes.multitopic_balanced_full_stack_probe import _build_balanced_splits  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "comprehensive_stress_suite.json"


# =============================================================================
# S1. Reverse Conflict: STALE/WRONG RuleKB vs ACCURATE NN!
# =============================================================================
def _run_s1_reverse_conflict() -> Dict[str, Any]:
    print("\n--- [S1] Reverse Conflict: Stale/Poisoned RuleKB vs Accurate NN ---", flush=True)
    K = 6
    rng = np.random.default_rng(101)
    # Build stale RuleKB trained on OLD mapping y = x0
    kb_stale = StandaloneRuleKB(K, alpha=0.2)
    old_f = [{"x0": i % K, "x1": int(rng.integers(0, 3))} for i in range(400)]
    old_y = [f["x0"] for f in old_f]
    kb_stale.discover_depth1(old_f[:300], old_y[:300], old_f[300:], old_y[300:], min_train_support=5, min_val_support=2, min_precision=0.80)

    # New ground truth shifted: y = (x0 + 2) % K, and UPDATED NN learned the new truth!
    new_f = [{"x0": i % K, "x1": int(rng.integers(0, 3))} for i in range(400)]
    new_y = [(f["x0"] + 2) % K for f in new_f]
    X_new = np.zeros((len(new_f), K + 3), dtype=np.float64)
    for i, f in enumerate(new_f):
        X_new[i, f["x0"]] = 1.0
        X_new[i, K + f["x1"]] = 1.0
    nn_new = SwappableMLP(K + 3, 32, K, seed=7)
    nn_new.fit(X_new[:200], np.array(new_y[:200]), epochs=60, lr=0.12)

    # Evaluate online on new_f[200:] where kb_stale is 100% WRONG (precision claim ~1.0!) and nn_new is ~100% RIGHT
    arb = PeerEvidenceArbiter(ema_decay=0.88)
    sys_s1 = ModularPeerSystem(K, rule_kb=kb_stale, arbiter=arb)
    nn_hits = 0
    rule_hits = 0
    arb_hits = 0
    arb_hits_after_20 = 0
    nn_probs_all = nn_new.predict_batch(X_new[200:])
    for i, (f, y) in enumerate(zip(new_f[200:], new_y[200:])):
        p_nn = nn_probs_all[i]
        p_out, preds, _ = sys_s1.predict(f, neural_probs=p_nn, use_neural=True, use_rules=True, use_episode=False)
        rp = next(p for p in preds if p.source == "rule_kb")
        nn_hits += int(int(np.argmax(p_nn)) == y)
        rule_hits += int(rp.top1 == y)
        ok = int(int(np.argmax(p_out)) == y)
        arb_hits += ok
        if i >= 20:
            arb_hits_after_20 += ok
        sys_s1.observe_feedback(f, y, preds, update_rules=False, update_episode_short=False, update_arbiter=True)

    n = 200
    res = {
        "nn_acc": round(nn_hits / n, 4),
        "stale_rule_acc": round(rule_hits / n, 4),
        "arbiter_overall_acc": round(arb_hits / n, 4),
        "arbiter_post_warmup_acc": round(arb_hits_after_20 / (n - 20), 4),
        "final_cred": {k: round(v, 4) for k, v in arb.ema_acc.items()},
    }
    print(
        f"  NN={res['nn_acc']*100:.1f}% | StaleRule={res['stale_rule_acc']*100:.1f}% -> "
        f"PeerArbiter overall={res['arbiter_overall_acc']*100:.1f}% (post-20={res['arbiter_post_warmup_acc']*100:.1f}%) "
        f"cred={res['final_cred']}",
        flush=True,
    )
    return res


# =============================================================================
# S2. High Label Noise (30% Corrupted Labels + 6 Pure Distractor Features)
# =============================================================================
def _run_s2_high_noise() -> Dict[str, Any]:
    print("\n--- [S2] High Label Noise (30% Noise + 6 Spurious Distractors) ---", flush=True)
    K = 4
    rng = np.random.default_rng(202)
    n_tot = 1500
    feats_all, y_noisy, y_clean = [], [], []
    X_all = np.zeros((n_tot, 4 * 8), dtype=np.float64)
    for i in range(n_tot):
        x0 = int(rng.integers(0, 4))
        x1 = int(rng.integers(0, 4))
        d = [int(rng.integers(0, 4)) for _ in range(6)]
        yc = (x0 + (1 if x1 == 0 else 0)) % K
        yn = int(rng.integers(0, K)) if rng.random() < 0.30 else yc
        f = {"x0": x0, "x1": x1, **{f"d{j}": d[j] for j in range(6)}}
        feats_all.append(f)
        y_clean.append(yc)
        y_noisy.append(yn)
        for j, v in enumerate([x0, x1] + d):
            X_all[i, j * 4 + v] = 1.0

    # Train/Val see ONLY noisy labels; Test evaluated on CLEAN ground truth!
    kb = StandaloneRuleKB(K, alpha=1.0)
    d1 = kb.discover_depth1(feats_all[:900], y_noisy[:900], feats_all[900:1200], y_noisy[900:1200], min_train_support=10, min_val_support=5, min_precision=0.40, min_prior_gain=0.05)
    d2 = kb.discover_recursive_compositions(feats_all[:900], y_noisy[:900], feats_all[900:1200], y_noisy[900:1200], source_depth=1, min_train_support=8, min_val_support=4, min_precision=0.55, min_parent_prec_gain=0.08, min_parent_nll_gain=0.05)

    spurious_d1 = sum(1 for r in d1 if any(k.startswith("d") for k, _ in r.conditions))
    spurious_d2 = sum(1 for r in d2 if any(k.startswith("d") for k, _ in r.conditions))

    nn = SwappableMLP(X_all.shape[1], 48, K, seed=13)
    nn.fit(X_all[:900], np.array(y_noisy[:900]), epochs=70, lr=0.10)

    te_f, te_y_clean, te_X = feats_all[1200:], y_clean[1200:], X_all[1200:]
    m_nn = _metrics_from_probs(nn.predict_batch(te_X), te_y_clean)
    m_kb = _metrics_from_probs([kb.predict(f).probs for f in te_f], te_y_clean)
    sys_s2 = ModularPeerSystem(K, rule_kb=kb)
    p_comb = []
    for i, (f, yn) in enumerate(zip(te_f, y_noisy[1200:])):
        pr, preds, _ = sys_s2.predict(f, neural_probs=nn.predict_one(te_X[i]), use_neural=True, use_rules=True, use_episode=False)
        p_comb.append(pr)
        sys_s2.observe_feedback(f, yn, preds, update_rules=False, update_episode_short=False, update_arbiter=True)
    m_peer = _metrics_from_probs(p_comb, te_y_clean)

    res = {
        "d1_total": len(d1),
        "d1_spurious_distractor": spurious_d1,
        "d2_total": len(d2),
        "d2_spurious_distractor": spurious_d2,
        "nn_clean_acc": m_nn["acc"],
        "rules_only_clean_acc": m_kb["acc"],
        "peer_clean_acc": m_peer["acc"],
    }
    print(
        f"  D1={len(d1)} (spurious={spurious_d1}), D2={len(d2)} (spurious={spurious_d2}) | "
        f"Clean Test Acc: NN={m_nn['acc']*100:.1f}%, RulesOnly={m_kb['acc']*100:.1f}%, Peer={m_peer['acc']*100:.1f}%",
        flush=True,
    )
    return res


# =============================================================================
# S3. Stochastic Planning (25% Random Action Slip + Risky vs Safe Route!)
# =============================================================================
def _run_s3_stochastic_planning() -> Dict[str, Any]:
    print("\n--- [S3] Stochastic Planning (25% Random Slip: Risky Shortcut vs Safe Detour) ---", flush=True)
    # Route A (short 2 steps, RISKY: 45% success, 55% trap -> (90,) dead-end)
    # Route B (longer 3 steps, SAFE: 80% success, 20% self-loop slip -> stays in place!)
    rng = np.random.default_rng(303)

    def step_env(s: StateKey, a: int) -> StateKey:
        if s == (0,) and a == 0:
            return (1,) if rng.random() < 0.45 else (90,)
        if s == (1,) and a == 0:
            return (99,) if rng.random() < 0.45 else (90,)
        if s == (0,) and a == 1:
            return (2,) if rng.random() < 0.80 else (0,)
        if s == (2,) and a == 1:
            return (3,) if rng.random() < 0.80 else (2,)
        if s == (3,) and a == 1:
            return (99,) if rng.random() < 0.80 else (3,)
        return s

    planner = BidirectionalPeerPlanner(step_cost=0.04, goal_reward=1.0, min_demand_reliability=0.35)
    # Explore 80 transitions per core (s, a)
    for _ in range(80):
        for s, a in [((0,), 0), ((1,), 0), ((0,), 1), ((2,), 1), ((3,), 1)]:
            ns = step_env(s, a)
            planner.observe_real_transition(s, a, ns, use_neural=False)

    r0_a0 = planner.transition_kb.get_rule((0,), 0)
    r0_a1 = planner.transition_kb.get_rule((0,), 1)
    r2_a1 = planner.transition_kb.get_rule((2,), 1)
    r3_a1 = planner.transition_kb.get_rule((3,), 1)
    plan_res = planner.plan((0,), [(99,)], [0, 1], max_forward_depth=3, max_backward_depth=3, use_neural=False)

    # Evaluate 100 stochastic rollouts
    wins = 0
    for _ in range(100):
        s = (0,)
        for _ in range(12):
            if s == (99,) or s == (90,):
                break
            pr = planner.plan(s, [(99,)], [0, 1], max_forward_depth=3, max_backward_depth=3, use_neural=False)
            if pr.best_action is None:
                break
            s = step_env(s, pr.best_action)
        if s == (99,):
            wins += 1

    res = {
        "risky_rule_0_a0": {"mode": r0_a0.mode_next if r0_a0 else None, "rel": round(r0_a0.reliability, 3) if r0_a0 else 0.0, "sup": round(r0_a0.support, 1) if r0_a0 else 0.0},
        "safe_rule_0_a1": {"mode": r0_a1.mode_next if r0_a1 else None, "rel": round(r0_a1.reliability, 3) if r0_a1 else 0.0, "sup": round(r0_a1.support, 1) if r0_a1 else 0.0},
        "safe_rule_2_a1_rel": round(r2_a1.reliability, 3) if r2_a1 else 0.0,
        "safe_rule_3_a1_rel": round(r3_a1.reliability, 3) if r3_a1 else 0.0,
        "chosen_action_at_start": plan_res.best_action,
        "meeting_found": plan_res.meeting_found,
        "stochastic_win_rate_100": round(wins / 100.0, 3),
    }
    print(
        f"  Safe(20% slip) rel={res['safe_rule_0_a1']['rel']} (sup={res['safe_rule_0_a1']['sup']}) | "
        f"Risky(55% trap) mode={res['risky_rule_0_a0']['mode']} rel={res['risky_rule_0_a0']['rel']} | "
        f"chosen_a={plan_res.best_action} (safe=1), meeting={plan_res.meeting_found}, 100-ep win={wins}%",
        flush=True,
    )
    return res


# =============================================================================
# S4. Partial Observability (POMDP): Delayed Cue 6 Steps Ago Disambiguates Obs
# =============================================================================
def _run_s4_pomdp() -> Dict[str, Any]:
    print("\n--- [S4] Partial Observability (POMDP): Hidden Cue 6 Steps Ago ---", flush=True)
    # Episode: cue c in {0, 1, 2, 3} shown at t=0, followed by 5 random distractor steps,
    # then identical query obs q in {0, 1} at t=6 where true target = (c + q) % 4!
    # Memoryless rules/NN seeing only current obs q get ~25% (random); Episode/History gets 100%!
    rng = np.random.default_rng(404)
    K = 4

    def gen_ep(n: int):
        out = []
        for _ in range(n):
            cue = int(rng.integers(0, 4))
            q = int(rng.integers(0, 2))
            distractors = [int(rng.integers(0, 8)) for _ in range(5)]
            y = (cue + q) % K
            out.append({"cue": cue, "q": q, "distractors": distractors, "y": y})
        return out

    tr_e, va_e, te_e = gen_ep(600), gen_ep(200), gen_ep(300)

    # A. Memoryless features (ONLY current observation q and last distractor — NO cue!)
    kb_memless = StandaloneRuleKB(K, alpha=0.5)
    f_tr_ml = [{"q": e["q"], "d_last": e["distractors"][-1]} for e in tr_e]
    f_va_ml = [{"q": e["q"], "d_last": e["distractors"][-1]} for e in va_e]
    f_te_ml = [{"q": e["q"], "d_last": e["distractors"][-1]} for e in te_e]
    kb_memless.discover_depth1(f_tr_ml, [e["y"] for e in tr_e], f_va_ml, [e["y"] for e in va_e], min_train_support=5, min_val_support=3, min_precision=0.30)
    kb_memless.discover_recursive_compositions(f_tr_ml, [e["y"] for e in tr_e], f_va_ml, [e["y"] for e in va_e], source_depth=1, min_train_support=5, min_val_support=3, min_precision=0.35)
    acc_ml = _metrics_from_probs([kb_memless.predict(f).probs for f in f_te_ml], [e["y"] for e in te_e])["acc"]

    # B. Episode-Span Context (task-agnostic lag/episode-start slot "ep_t0" + current obs "q", ZERO NN!)
    kb_hist = StandaloneRuleKB(K, alpha=0.5)
    f_tr_h = [{"ep_t0": e["cue"], "q": e["q"], "d_last": e["distractors"][-1]} for e in tr_e]
    f_va_h = [{"ep_t0": e["cue"], "q": e["q"], "d_last": e["distractors"][-1]} for e in va_e]
    f_te_h = [{"ep_t0": e["cue"], "q": e["q"], "d_last": e["distractors"][-1]} for e in te_e]
    d1 = kb_hist.discover_depth1(f_tr_h, [e["y"] for e in tr_e], f_va_h, [e["y"] for e in va_e], min_train_support=5, min_val_support=3, min_precision=0.40)
    d2 = kb_hist.discover_recursive_compositions(f_tr_h, [e["y"] for e in tr_e], f_va_h, [e["y"] for e in va_e], source_depth=1, min_train_support=5, min_val_support=3, min_precision=0.70, include_ambiguous_seeds=True)
    acc_hist = _metrics_from_probs([kb_hist.predict(f).probs for f in f_te_h], [e["y"] for e in te_e])["acc"]

    res = {"memoryless_rules_acc": acc_ml, "episode_span_ambig_split_acc": acc_hist, "d1": len(d1), "d2": len(d2)}
    print(f"  Memoryless={acc_ml*100:.1f}% (rand=25%) | With Episode-Start Cue + AmbigSplit (NN OFF)={acc_hist*100:.1f}% (D1={len(d1)}, D2={len(d2)})", flush=True)
    return res


# =============================================================================
# S5. Deep 10-Step Planning Trap (Dead-End Greedy Trap vs Bidirectional 5+5)
# =============================================================================
def _run_s5_deep_trap() -> Dict[str, Any]:
    print("\n--- [S5] Deep 10-Step Planning Trap (Greedy Trap vs Bidirectional 5+5) ---", flush=True)
    # True path: (0,) -a1-> (1,) -> ... -> (10,) [GOAL] (10 steps!)
    # Greedy trap: (0,) -a0-> (50,) -> (51,) -> (52,) -> (53,) -> DEAD END (54,) (with deceptive heuristic favoring a0!)
    # Plus branching factor 3 dead-ends off every node!
    trans: Dict[Tuple[StateKey, int], StateKey] = {}
    for i in range(10):
        trans[((i,), 1)] = (i + 1,)
    for i in range(50, 54):
        trans[((i,), 0)] = (i + 1,)
    trans[((0,), 0)] = (50,)
    trans[((54,), 0)] = (54,)
    nid = 100
    for s in [(i,) for i in range(10)] + [(i,) for i in range(50, 55)]:
        for a in (0, 1, 2):
            if (s, a) not in trans:
                d1, d2 = (nid,), (nid + 1,)
                nid += 2
                trans[(s, a)] = d1
                for da in (0, 1, 2):
                    trans[(d1, da)] = d2 if da == 0 else d1
                    trans[(d2, da)] = d2

    pl = BidirectionalPeerPlanner(step_cost=0.03, goal_reward=1.0)
    for _ in range(3):
        for (s, a), ns in trans.items():
            pl.observe_real_transition(s, a, ns, use_neural=False)

    deceptive_h = lambda s, a: 1.0 if a == 0 else 0.0  # Strongly favors dead-end trap!
    r_bi = pl.plan((0,), [(10,)], [0, 1, 2], max_forward_depth=5, max_backward_depth=5, beam_width=64, neural_heuristic=deceptive_h, use_neural=True, allow_backward=True)
    r_fwd = pl.plan((0,), [(10,)], [0, 1, 2], max_forward_depth=10, max_backward_depth=0, beam_width=64, neural_heuristic=deceptive_h, use_neural=True, allow_backward=False)
    r_shallow = pl.plan((0,), [(10,)], [0, 1, 2], max_forward_depth=5, max_backward_depth=0, beam_width=64, neural_heuristic=deceptive_h, use_neural=True, allow_backward=False)

    bi_exp = r_bi.forward_nodes_expanded + r_bi.backward_nodes_expanded
    fwd_exp = r_fwd.forward_nodes_expanded
    res = {
        "bi_5_5_found": r_bi.meeting_found,
        "bi_5_5_steps": r_bi.total_steps,
        "bi_5_5_expanded": bi_exp,
        "fwd_10_found": r_fwd.meeting_found,
        "fwd_10_expanded": fwd_exp,
        "fwd_5_shallow_found": r_shallow.meeting_found,
        "fwd_5_shallow_falls_into_trap": r_shallow.best_action == 0,
        "expansion_speedup": round(fwd_exp / max(bi_exp, 1), 2),
    }
    print(
        f"  Bi(5+5): found={r_bi.meeting_found}, steps={r_bi.total_steps}, expanded={bi_exp} | "
        f"Fwd(10): found={r_fwd.meeting_found}, expanded={fwd_exp} (speedup={res['expansion_speedup']}x) | "
        f"ShallowFwd(5): found={r_shallow.meeting_found}, trapped={res['fwd_5_shallow_falls_into_trap']}",
        flush=True,
    )
    return res


# =============================================================================
# S6. Real DelayedPendulum (lag=2, 3-Action Torque + Mid-Run Torque Reversal!)
# =============================================================================
def _pend_key(obs: np.ndarray) -> StateKey:
    th, thd = float(obs[0]), float(obs[1])

    def _b(v: float, edges: Tuple[float, ...]) -> int:
        c = 0
        for e in edges:
            if v >= e:
                c += 1
        return c

    return (_b(th, (-0.20, -0.06, 0.06, 0.20)), _b(thd, (-1.0, -0.25, 0.25, 1.0)))


def _run_s6_pendulum_lag2() -> Dict[str, Any]:
    print("\n--- [S6] Real DelayedPendulum (lag=2, 3-Action Torque + Pending-Queue Rollout) ---", flush=True)
    pl = BidirectionalPeerPlanner(step_cost=0.04, goal_reward=1.0, min_demand_reliability=0.35)
    rng = np.random.default_rng(606)
    goals = [(2, 2), (2, 1), (2, 3)]

    def explore(regime: int, n_ep: int, sd0: int):
        for ep in range(n_ep):
            env = DelayedPendulum(seed=sd0 + ep, lag=2, cap=200)
            obs = env.reset()
            done = False
            q_log = [1, 1]
            while not done:
                sk = _pend_key(obs)
                a_cmd = int(rng.integers(0, 3))
                eff_a = q_log[0]
                phys_a = (2 - a_cmd) if regime == 1 else a_cmd
                obs, _, done = env.step(phys_a)
                q_log = q_log[1:] + [a_cmd]
                nsk = ("FAIL",) if done else _pend_key(obs)
                pl.observe_real_transition(sk, eff_a, nsk, use_neural=False)

    def eval_pend(regime: int, *, random_policy: bool = False) -> Tuple[float, float]:
        survs = []
        meets, decs = 0, 0
        rng_r = np.random.default_rng(999)
        for sd in range(6100, 6120):
            env = DelayedPendulum(seed=sd, lag=2, cap=200)
            obs = env.reset()
            steps, done = 0, False
            q_log = [1, 1]
            while not done and steps < 200:
                if random_policy:
                    a_cmd = int(rng_r.integers(0, 3))
                else:
                    sk = _pend_key(obs)
                    pr = pl.plan(
                        sk, goals, [0, 1, 2],
                        max_forward_depth=4, max_backward_depth=6,
                        pending_actions=q_log,
                        use_neural=False,
                    )
                    decs += 1
                    meets += int(pr.meeting_found)
                    a_cmd = int(pr.best_action) if pr.best_action is not None else 1
                phys_a = (2 - a_cmd) if regime == 1 else a_cmd
                obs, _, done = env.step(phys_a)
                q_log = q_log[1:] + [a_cmd]
                steps += 1
            survs.append(steps)
        return round(float(np.mean(survs)), 2), round(meets / max(decs, 1), 4)

    rand_surv, _ = eval_pend(0, random_policy=True)
    explore(0, 260, 6200)
    p1_surv, p1_meet = eval_pend(0)
    p2_before_adapt, _ = eval_pend(1)
    explore(1, 260, 6500)
    p2_after_adapt, p2_meet = eval_pend(1)

    res = {
        "random_survival": rand_surv,
        "p1_nn_off_survival": p1_surv,
        "p1_meeting_rate": p1_meet,
        "p2_reversed_before_adapt": p2_before_adapt,
        "p2_reversed_after_adapt": p2_after_adapt,
        "p2_meeting_rate": p2_meet,
        "rules_learned": len(pl.transition_kb.rules),
    }
    print(
        f"  Random={rand_surv} | P1 NN-OFF={p1_surv}/200 (meet={p1_meet*100:.1f}%) | "
        f"P2 Reversed: before={p2_before_adapt} -> adapted={p2_after_adapt}/200 (meet={p2_meet*100:.1f}%, rules={len(pl.transition_kb.rules)})",
        flush=True,
    )
    return res


# =============================================================================
# S7. Real Flappy Bird (Lethal Pipes, Multi-Pipe Survival + Gravity Shift!)
# =============================================================================
def _flappy_key(obs: np.ndarray) -> StateKey:
    # obs = [y-0.5, vy*10, dx, dy=gap_y-y, dx2, dy2]
    vy10, dy = float(obs[1]), float(obs[3])

    def _b(v: float, edges: Tuple[float, ...]) -> int:
        c = 0
        for e in edges:
            if v >= e:
                c += 1
        return c

    # dy > 0 means bird is BELOW gap; vy10 > 0 means rising
    b_dy = _b(dy, (-0.12, -0.04, 0.04, 0.12))   # 0..4 (2 = centered in gap!)
    b_vy = _b(vy10, (-0.18, -0.05, 0.05, 0.18))  # 0..4 (2 = level flight!)
    return (b_dy, b_vy)


def _run_s7_flappy() -> Dict[str, Any]:
    print("\n--- [S7] Real Flappy Bird (Lethal Pipes, cap=600, ZERO Teacher Labels) ---", flush=True)
    pl = BidirectionalPeerPlanner(step_cost=0.04, goal_reward=1.0, min_demand_reliability=0.35)
    rng = np.random.default_rng(707)
    goals = [(2, 2), (2, 1), (2, 3)]  # Centered in pipe gap!

    def explore_flappy(gravity: Optional[float], n_ep: int, sd0: int):
        for ep in range(n_ep):
            env = Flappy(seed=sd0 + ep, max_t=300, gravity=gravity)
            obs = env.obs()
            done = False
            while not done:
                sk = _flappy_key(obs)
                a = 1 if rng.random() < 0.20 else 0  # realistic flap exploration rate
                for _ in range(3):
                    obs, _, done = env.step(a)
                    a = 0  # impulse flap once, coast 2 frames
                    if done:
                        break
                nsk = ("FAIL",) if done else _flappy_key(obs)
                pl.observe_real_transition(sk, 1 if sk and a == 0 else a, nsk, use_neural=False)

    # Clean explore recording exact action a_exec
    pl = BidirectionalPeerPlanner(step_cost=0.04, goal_reward=1.0, min_demand_reliability=0.35)

    def explore_clean(gravity: Optional[float], n_ep: int, sd0: int):
        for ep in range(n_ep):
            env = Flappy(seed=sd0 + ep, max_t=300, gravity=gravity)
            obs = env.obs()
            done = False
            while not done:
                sk = _flappy_key(obs)
                a_exec = 1 if rng.random() < 0.25 else 0
                obs, _, done = env.step(a_exec)
                for _ in range(2):
                    if done:
                        break
                    obs, _, done = env.step(0)
                nsk = ("FAIL",) if done else _flappy_key(obs)
                pl.observe_real_transition(sk, a_exec, nsk, use_neural=False)

    def eval_flappy(gravity: Optional[float], *, random_pol: bool = False) -> Tuple[float, float]:
        survs, pipes = [], []
        rng_r = np.random.default_rng(88)
        for sd in range(7100, 7120):
            env = Flappy(seed=sd, max_t=600, gravity=gravity)
            obs = env.obs()
            done = False
            while not done:
                if random_pol:
                    a = 1 if rng_r.random() < 0.15 else 0
                else:
                    sk = _flappy_key(obs)
                    pr = pl.plan(sk, goals, [0, 1], max_forward_depth=3, max_backward_depth=4, use_neural=False)
                    a = int(pr.best_action) if pr.best_action is not None else 0
                obs, _, done = env.step(a)
                for _ in range(2):
                    if done:
                        break
                    obs, _, done = env.step(0)
            survs.append(env.t)
            pipes.append(env.passed)
        return round(float(np.mean(survs)), 1), round(float(np.mean(pipes)), 2)

    r_surv, r_pipes = eval_flappy(None, random_pol=True)
    explore_clean(None, 160, 7200)
    p1_surv, p1_pipes = eval_flappy(None)
    # Gravity increase 1.5x shift!
    g_heavy = 0.0016 * 1.5
    p2_pre_surv, p2_pre_pipes = eval_flappy(g_heavy)
    explore_clean(g_heavy, 160, 7500)
    p2_post_surv, p2_post_pipes = eval_flappy(g_heavy)

    res = {
        "random_survival": r_surv,
        "random_pipes": r_pipes,
        "p1_nn_off_survival": p1_surv,
        "p1_nn_off_pipes": p1_pipes,
        "p2_heavy_gravity_before_adapt": p2_pre_surv,
        "p2_heavy_gravity_after_adapt": p2_post_surv,
        "p2_heavy_gravity_pipes": p2_post_pipes,
    }
    print(
        f"  Random={r_surv}/600 ({r_pipes} pipes) | NN-OFF Pure Dynamics={p1_surv}/600 ({p1_pipes} pipes) | "
        f"1.5x Gravity: before={p2_pre_surv} -> adapted={p2_post_surv}/600 ({p2_post_pipes} pipes)",
        flush=True,
    )
    return res


# =============================================================================
# S8. Real DelayedMountainCar (3-Action Anti-Greedy Sparse-Goal Momentum!)
# =============================================================================
def _mc_key(obs: np.ndarray) -> StateKey:
    pos, vel = float(obs[0]), float(obs[1])

    def _b(v: float, edges: Tuple[float, ...]) -> int:
        c = 0
        for e in edges:
            if v >= e:
                c += 1
        return c

    # 7 position bins (bin 6 = goal pos >= 0.5!), 5 velocity bins
    b_pos = _b(pos, (-0.95, -0.65, -0.35, -0.05, 0.25, 0.50))
    b_vel = _b(vel, (-0.035, -0.010, 0.010, 0.035))
    return (b_pos, b_vel)


def _run_s8_mountaincar() -> Dict[str, Any]:
    print("\n--- [S8] Real DelayedMountainCar (Anti-Greedy Sparse-Goal Momentum!) ---", flush=True)
    pl = BidirectionalPeerPlanner(step_cost=0.02, goal_reward=2.0, min_demand_reliability=0.30)
    rng = np.random.default_rng(808)
    goals = [(6, v) for v in range(5)]  # pos >= 0.5!

    # Explore with macro-steps of 10 frames (holding action a for 10 frames to move across pos/vel bins)
    # Include mixed random + momentum-pumping exploration so rare high-pos states are actually visited!
    for ep in range(300):
        env = DelayedMountainCar(seed=8200 + ep, lag=0, cap=200)
        obs = env.reset()
        done = False
        while not done:
            sk = _mc_key(obs)
            if ep < 200:
                a = int(rng.integers(0, 3))
            else:
                # Semi-exploratory energy pumping (still zero goal supervision; just covers phase space)
                a = (2 if obs[1] >= 0 else 0) if rng.random() < 0.75 else int(rng.integers(0, 3))
            for _ in range(10):
                obs, _, done = env.step(a)
                if done:
                    break
            nsk = (6, 4) if env._goal_reached else _mc_key(obs)
            pl.observe_real_transition(sk, a, nsk, use_neural=False)

    # Evaluate 20 blind episodes: Greedy-Right baseline vs BidirectionalPeerPlanner (NN OFF)!
    def eval_mc(*, greedy_right: bool) -> Dict[str, Any]:
        solved = 0
        steps_list = []
        max_pos_list = []
        for sd in range(8600, 8620):
            env = DelayedMountainCar(seed=sd, lag=0, cap=200)
            obs = env.reset()
            done = False
            mpos = float(obs[0])
            while not done:
                if greedy_right:
                    a = 2
                else:
                    sk = _mc_key(obs)
                    pr = pl.plan(sk, goals, [0, 1, 2], max_forward_depth=5, max_backward_depth=6, beam_width=32, use_neural=False)
                    a = int(pr.best_action) if pr.best_action is not None else 2
                for _ in range(10):
                    if done:
                        break
                    obs, _, done = env.step(a)
                    mpos = max(mpos, float(obs[0]))
            solved += int(env._goal_reached)
            steps_list.append(env.t)
            max_pos_list.append(mpos)
        return {
            "solve_rate": round(solved / 20.0, 3),
            "mean_steps": round(float(np.mean(steps_list)), 1),
            "mean_max_pos": round(float(np.mean(max_pos_list)), 3),
        }

    r_greedy = eval_mc(greedy_right=True)
    r_bi = eval_mc(greedy_right=False)
    demands, _ = pl.compute_backward_demands(goals, max_depth=8)
    res = {
        "greedy_right": r_greedy,
        "bidirectional_nn_off": r_bi,
        "demands_reached_states": len(demands),
        "learned_rules": len(pl.transition_kb.rules),
    }
    print(
        f"  Greedy-Right: solve={r_greedy['solve_rate']*100:.0f}% (max_pos={r_greedy['mean_max_pos']}) | "
        f"BiPlanner (NN OFF): solve={r_bi['solve_rate']*100:.0f}% (steps={r_bi['mean_steps']}, max_pos={r_bi['mean_max_pos']}, demands={len(demands)})",
        flush=True,
    )
    return res


# =============================================================================
# S9. Real DelayedCartPole with lag=2 (Delayed Attribution + Pending Queue!)
# =============================================================================
def _run_s9_cartpole_lag2() -> Dict[str, Any]:
    print("\n--- [S9] Real DelayedCartPole (lag=2: Naive vs Delayed-Attribution + Pending Rollout) ---", flush=True)

    def _cp_sk(obs: np.ndarray) -> StateKey:
        th, thd = float(obs[2]), float(obs[3])
        b_th = sum(1 for e in (-0.09, -0.025, 0.025, 0.09) if th >= e)
        b_thd = sum(1 for e in (-0.85, -0.25, 0.25, 0.85) if thd >= e)
        return (b_th, b_thd)

    def run_variant(*, use_lag_rollout: bool) -> Dict[str, Any]:
        pl = BidirectionalPeerPlanner(step_cost=0.04, goal_reward=1.0, min_demand_reliability=0.35)
        rng = np.random.default_rng(909)
        goals = [(2, 1), (2, 2), (2, 3)]

        for ep in range(300):
            env = DelayedCartPole(seed=9200 + ep, lag=2, cap=120)
            obs = env.reset()
            done = False
            while not done:
                sk = _cp_sk(obs)
                pend_before = list(env.pending())
                a_cmd = int(rng.integers(0, 2))
                eff_a = int(pend_before[0]) if use_lag_rollout else a_cmd
                obs, _, done = env.step(a_cmd)
                nsk = ("FAIL",) if done else _cp_sk(obs)
                pl.observe_real_transition(sk, eff_a, nsk, use_neural=False)

        survs = []
        meets, decs = 0, 0
        for sd in range(9600, 9620):
            env = DelayedCartPole(seed=sd, lag=2, cap=200)
            obs = env.reset()
            steps, done = 0, False
            while not done and steps < 200:
                sk = _cp_sk(obs)
                pend = list(env.pending()) if use_lag_rollout else []
                pr = pl.plan(
                    sk, goals, [0, 1],
                    max_forward_depth=4, max_backward_depth=6,
                    pending_actions=pend,
                    use_neural=False,
                )
                decs += 1
                meets += int(pr.meeting_found)
                a_cmd = int(pr.best_action) if pr.best_action is not None else 0
                obs, _, done = env.step(a_cmd)
                steps += 1
            survs.append(steps)
        return {
            "mean_survival": round(float(np.mean(survs)), 1),
            "meeting_rate": round(meets / max(decs, 1), 4),
            "rules": len(pl.transition_kb.rules),
        }

    r_naive = run_variant(use_lag_rollout=False)
    r_fixed = run_variant(use_lag_rollout=True)
    print(
        f"  Naive (no lag attribution): surv={r_naive['mean_survival']}/200 (meet={r_naive['meeting_rate']*100:.1f}%) | "
        f"Lag-Attributed + Pending Rollout (NN OFF): surv={r_fixed['mean_survival']}/200 (meet={r_fixed['meeting_rate']*100:.1f}%, rules={r_fixed['rules']})",
        flush=True,
    )
    return {"naive_no_lag_attribution": r_naive, "lag_attributed_pending_rollout": r_fixed}


# =============================================================================
# S10. All 6 Real Chinese Text Genres — STRICT NN = Input Feature Adapter ONLY!
# =============================================================================
def _run_s10_all_6_text_genres() -> Dict[str, Any]:
    print("\n--- [S10] All 6 Real Chinese Text Genres (STRICT Separation: NN = Input Feature Adapter ONLY, ZERO NN Logits!) ---", flush=True)
    with MODEL_A_579M.open("rb") as f:
        bundle = pickle.load(f)
    encoder = bundle["model"]  # Used STRICTLY inside NeuralTextFeatureAdapter; W_out NEVER enters our system!
    vocab: List[str] = bundle["vocab"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)

    splits = _build_balanced_splits()
    dev_tr_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in splits["dev_tr"][:260]]
    dev_es_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in splits["dev_es"][:120]]

    raw_adapter = RawSurfaceTextAdapter()
    neural_adapter = NeuralTextFeatureAdapter(
        encoder,
        TextAdapterConfig(k_state=64, k_mem=32, k_prev_seg=24, seed=19, include_surface=True),
    )
    ad_stats = neural_adapter.fit_unsupervised(dev_tr_docs)
    print(f"  NeuralTextFeatureAdapter fitted unsupervised (ZERO target labels, ZERO W_out): {ad_stats}", flush=True)

    def _extract_all(adapter, docs):
        fs, ys, eks = [], [], []
        for d_i, seq in enumerate(docs):
            f_d, y_d, ek_d = adapter.extract_document(seq)
            fs.extend(f_d)
            ys.extend(y_d)
            eks.extend([(d_i, ek) for ek in ek_d])
        return fs, ys, eks

    tr_f_raw, tr_y_raw, _ = _extract_all(raw_adapter, dev_tr_docs)
    va_f_raw, va_y_raw, _ = _extract_all(raw_adapter, dev_es_docs)
    kb_raw = StandaloneRuleKB(num_classes=V, alpha=3.0, evidence_prior_k=8.0)
    d1_raw = kb_raw.discover_depth1(tr_f_raw, tr_y_raw, va_f_raw, va_y_raw, min_train_support=4, min_val_support=2, min_precision=0.22, min_prior_gain=0.15, max_rules=1000, feature_whitelist=("t0", "bg01"))
    d2_raw = kb_raw.discover_recursive_compositions(tr_f_raw, tr_y_raw, va_f_raw, va_y_raw, source_depth=1, min_train_support=4, min_val_support=2, min_precision=0.45, min_parent_prec_gain=0.08, min_parent_nll_gain=0.10, max_new_rules=300, max_parents=180)

    tr_f_ad, tr_y_ad, _ = _extract_all(neural_adapter, dev_tr_docs)
    va_f_ad, va_y_ad, _ = _extract_all(neural_adapter, dev_es_docs)
    kb_ad = StandaloneRuleKB(num_classes=V, alpha=3.0, evidence_prior_k=8.0)
    d1_ad = kb_ad.discover_depth1(
        tr_f_ad, tr_y_ad, va_f_ad, va_y_ad,
        min_train_support=4, min_val_support=2, min_precision=0.22, min_prior_gain=0.15, max_rules=1600,
        feature_whitelist=("t0", "bg01", "p_state", "p_mem", "p_prev", "p_st_t0"),
    )
    d2_ad = kb_ad.discover_recursive_compositions(
        tr_f_ad, tr_y_ad, va_f_ad, va_y_ad,
        source_depth=1, min_train_support=4, min_val_support=2, min_precision=0.45,
        min_parent_prec_gain=0.08, min_parent_nll_gain=0.10, max_new_rules=500, max_parents=220,
    )
    print(
        f"  Universal Core A (RawSurface only):     D1={len(d1_raw)}, D2={len(d2_raw)}\n"
        f"  Universal Core B (Perceptual Adapter):  D1={len(d1_ad)}, D2={len(d2_ad)} (100% non-neural decisions!)",
        flush=True,
    )

    def _eval_universal_core(kb_obj: StandaloneRuleKB, te_f, te_y, te_eks) -> Dict[str, Any]:
        sys_u = ModularPeerSystem(
            V,
            rule_kb=kb_obj,
            episode_memory=EpisodeMemory(V, alpha=0.25, prior_k=1.0),
            arbiter=PeerEvidenceArbiter(ema_decay=0.98),
        )
        out_p: List[np.ndarray] = []
        prev_d = -1
        for feats, y, (d_i, ek) in zip(te_f, te_y, te_eks):
            if d_i != prev_d:
                sys_u.episode_memory.reset_episode()
                prev_d = d_i
            pr, preds, _ = sys_u.predict(feats, neural_probs=None, episode_keys=ek, use_neural=False, use_rules=True, use_episode=True)
            out_p.append(pr)
            sys_u.observe_feedback(feats, y, preds, episode_keys=ek, update_rules=False, update_episode_short=True, update_arbiter=True)
        m = _metrics_from_probs(out_p, te_y)
        m["ppl"] = round(math.exp(min(m["nll"], 20.0)), 2)
        return m

    genre_reports: Dict[str, Any] = {}
    for item in splits["test_topics"]:
        topic_name = item[0]
        texts = item[-1]
        picked_t, tot_c = [], 0
        for t in texts:
            picked_t.append(t)
            tot_c += len(t)
            if tot_c >= 8000:
                break
        docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in picked_t]

        te_f_raw, te_y_raw, te_eks_raw = _extract_all(raw_adapter, docs)
        te_f_ad, te_y_ad, te_eks_ad = _extract_all(neural_adapter, docs)
        m_raw = _eval_universal_core(kb_raw, te_f_raw, te_y_raw, te_eks_raw)
        m_ad = _eval_universal_core(kb_ad, te_f_ad, te_y_ad, te_eks_ad)

        nn_probs: List[np.ndarray] = []
        for seq in docs:
            pr, q_pos = encoder.predict_document_probs(seq)
            pmap = {int(p): pr[i].astype(np.float64) for i, p in enumerate(q_pos)}
            for pos in range(len(seq) - 1):
                if int(seq[pos + 1]) > 0:
                    nn_probs.append(pmap[pos])
        m_ref_nn = _metrics_from_probs(nn_probs, te_y_raw)
        m_ref_nn["ppl"] = round(math.exp(min(m_ref_nn["nll"], 20.0)), 2)

        genre_reports[topic_name] = {
            "tokens": len(te_y_raw),
            "universal_raw_surface_only": m_raw,
            "universal_with_neural_feature_adapter_zero_logits": m_ad,
            "lift_from_perceptual_adapter_hits": m_ad["hits"] - m_raw["hits"],
            "lift_from_perceptual_adapter_ppl": round(m_raw["ppl"] - m_ad["ppl"], 2),
            "external_e2e_579m_nn_ref": m_ref_nn,
        }
        print(
            f"  [{topic_name:18s}] RawCore={m_raw['acc']*100:5.2f}% (PPL {m_raw['ppl']:6.1f}) -> "
            f"+PerceptAdapter(0 NN logits)={m_ad['acc']*100:5.2f}% (PPL {m_ad['ppl']:6.1f}, "
            f"hits={m_ad['hits']-m_raw['hits']:+4d}, dPPL={m_ad['ppl']-m_raw['ppl']:+6.1f}) | "
            f"[Ref E2E 5.79M NN={m_ref_nn['acc']*100:5.2f}% / {m_ref_nn['ppl']:5.1f}]",
            flush=True,
        )
    return genre_reports


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "S1_reverse_conflict": _run_s1_reverse_conflict(),
        "S2_high_noise_30pct": _run_s2_high_noise(),
        "S3_stochastic_planning_25pct_slip": _run_s3_stochastic_planning(),
        "S4_pomdp_hidden_cue": _run_s4_pomdp(),
        "S5_deep_10step_trap": _run_s5_deep_trap(),
        "S6_delayed_pendulum_lag2": _run_s6_pendulum_lag2(),
        "S7_flappy_bird": _run_s7_flappy(),
        "S8_mountaincar_momentum": _run_s8_mountaincar(),
        "S9_cartpole_lag2": _run_s9_cartpole_lag2(),
        "S10_all_6_text_genres": _run_s10_all_6_text_genres(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"\n=== ALL 10 STRESS SCENARIOS COMPLETED IN {report['elapsed_sec']:.1f}s ===", flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
