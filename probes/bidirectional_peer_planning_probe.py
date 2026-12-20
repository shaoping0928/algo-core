"""Bidirectional Hierarchical Peer Planning Probe (Goal-Backward Demand + Forward Search).

Tests ``core.arch.peer_planner.BidirectionalPeerPlanner`` across TWO distinct planning realms
using the EXACT SAME neural-independent mechanism (``TransitionRuleKB`` + ``EpisodeMemory`` +
``PeerEvidenceArbiter``):

  1. Multi-Stage Branching Graph World (32 states, depth 6, 3 actions, mid-run bridge break):
     - Bidirectional (fwd=3, bwd=3) vs Forward-Only (fwd=6) search efficiency (nodes expanded)
     - NN Completely OFF (pure explicit TransitionRuleKB + backward demand)
     - Mid-run shift with Frozen Overconfident-Wrong NN (P=0.95 on broken bridge!) -> zero-retrain re-plan
     - JSON export -> reload + Adversarial/Random NN swap -> 100% transfer

  2. Real Continuous Control (``DelayedCartPole`` 4D physics — ZERO Teacher Policy Labels!):
     - Purely self-supervised world-transition learning ``(state_bin, action) -> next_state_bin``
       from exploratory rollouts (NO teacher action supervision!)
     - Goal-Backward Demand propagated from Upright Stable Goal ``(theta_bin=2, theta_dot_bin=2)``
       meets Forward Search to balance the real physics pole!
     - Tests: (a) NN OFF closed-loop survival, (b) Phase-2 Actuator Reversal against an
       Overconfident Stale Phase-1 Neural World Model, (c) JSON KB export -> Fresh Random NN swap.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.peer_planner import BidirectionalPeerPlanner, StateKey  # noqa: E402
from core.legacy.env.cartpole_env import DelayedCartPole  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "bidirectional_peer_planning_probe.json"


# =============================================================================
# REALM 1: 6-Step Branching Graph World with Mid-Run Bridge Break
# =============================================================================
def _build_branching_world(*, broken_bridge: bool = False) -> Tuple[Dict[Tuple[StateKey, int], StateKey], StateKey, StateKey]:
    """Deterministic branching world (branching factor 3, 28 states):
      - Shortest 5-step path: (0,) -0-> (1,) -0-> (2,) -0-> (3,) -0-> (4,) -0-> (99,)
      - Detour 6-step path:   (0,) -1-> (10,) -1-> (11,) -1-> (12,) -1-> (13,) -1-> (14,) -1-> (99,)
      - Distractor dead-end subtrees off every node via actions 1/2 so forward-only BFS fans out!
      - When broken_bridge=True, (2,) -0-> stalls at (2,) instead of advancing to (3,)!
    """
    trans: Dict[Tuple[StateKey, int], StateKey] = {}
    short_chain = [(0,), (1,), (2,), (3,), (4,), (99,)]
    detour_chain = [(0,), (10,), (11,), (12,), (13,), (14,), (99,)]

    for i in range(len(short_chain) - 1):
        s, ns = short_chain[i], short_chain[i + 1]
        if broken_bridge and s == (2,):
            trans[(s, 0)] = (2,)
        else:
            trans[(s, 0)] = ns
    for i in range(len(detour_chain) - 1):
        trans[(detour_chain[i], 1)] = detour_chain[i + 1]

    # Add branching distractor states to make forward-only search realistically wide
    next_id = 20
    all_core = set(short_chain[:-1]) | set(detour_chain[:-1])
    for s in sorted(all_core):
        for a in (0, 1, 2):
            if (s, a) not in trans:
                d1 = (next_id,)
                d2 = (next_id + 1,)
                next_id += 2
                trans[(s, a)] = d1
                for da in (0, 1, 2):
                    trans[(d1, da)] = d2 if da == 0 else d1
                    trans[(d2, da)] = d2
    return trans, (0,), (99,)


def _rollout_graph(
    planner: BidirectionalPeerPlanner,
    trans: Mapping[Tuple[StateKey, int], StateKey],
    start: StateKey,
    goal: StateKey,
    *,
    max_steps: int = 10,
    max_fwd: int = 3,
    max_bwd: int = 3,
    neural_predictor=None,
    neural_heuristic=None,
    use_neural: bool = True,
    allow_backward: bool = True,
) -> Dict[str, Any]:
    s = start
    path = [s]
    tot_fwd_exp = 0
    tot_bwd_exp = 0
    first_res = None
    for step in range(max_steps):
        if s == goal:
            break
        res = planner.plan(
            s, [goal], [0, 1, 2],
            max_forward_depth=max_fwd,
            max_backward_depth=max_bwd,
            beam_width=64,
            neural_predictor=neural_predictor,
            neural_heuristic=neural_heuristic,
            use_neural=use_neural,
            allow_backward=allow_backward,
        )
        if first_res is None:
            first_res = res
        tot_fwd_exp += res.forward_nodes_expanded
        tot_bwd_exp += res.backward_nodes_expanded
        if res.best_action is None:
            break
        s = trans.get((s, res.best_action), s)
        path.append(s)
    return {
        "reached_goal": s == goal,
        "steps": len(path) - 1,
        "first_plan_meeting": bool(first_res.meeting_found) if first_res else False,
        "first_plan_len": int(first_res.total_steps) if first_res else 0,
        "first_fwd_expanded": int(first_res.forward_nodes_expanded) if first_res else 0,
        "first_bwd_expanded": int(first_res.backward_nodes_expanded) if first_res else 0,
        "first_total_expanded": int((first_res.forward_nodes_expanded + first_res.backward_nodes_expanded) if first_res else 0),
        "demands_generated": int(first_res.demands_generated) if first_res else 0,
        "path": [x[0] for x in path],
    }


def _run_realm_graph() -> Dict[str, Any]:
    print("\n================ [Realm 1] Multi-Stage Branching Graph (6-Step + Bridge Break) ================", flush=True)
    trans_p1, start, goal = _build_branching_world(broken_bridge=False)
    trans_p2, _, _ = _build_branching_world(broken_bridge=True)

    planner = BidirectionalPeerPlanner(step_cost=0.05, goal_reward=1.0)
    for _ in range(3):
        for (s, a), ns in trans_p1.items():
            planner.observe_real_transition(s, a, ns, use_neural=False)

    # 1. NN OFF: Bidirectional (fwd=3, bwd=3) vs Forward-Only (fwd=6, bwd=0)
    r_bi_nn_off = _rollout_graph(planner, trans_p1, start, goal, max_fwd=3, max_bwd=3, use_neural=False, allow_backward=True)
    r_fwd_only = _rollout_graph(planner, trans_p1, start, goal, max_fwd=6, max_bwd=0, use_neural=False, allow_backward=False)

    # 2. Frozen Overconfident Stale Phase-1 NN (96% confident in broken bridge!)
    def stale_p1_nn(s, a, n_s, reg_fn):
        p = np.full(n_s, 0.04 / max(n_s - 1, 1), dtype=np.float64)
        ns = trans_p1.get((s, a), s)
        idx = planner.transition_kb._known_states.get(ns, 0)
        p[idx] = 0.96
        return p

    # NN-Only baseline (pure stale NN planner using a fresh planner whose KB is empty!)
    nn_only_planner = BidirectionalPeerPlanner(step_cost=0.05, goal_reward=1.0)
    for (s, a), ns in trans_p1.items():
        nn_only_planner.transition_kb.register_state(s)
        nn_only_planner.transition_kb.register_state(ns)
    r_nn_only_p2 = _rollout_graph(
        nn_only_planner, trans_p2, start, goal,
        max_fwd=6, max_bwd=0,
        neural_predictor=lambda s, a, n_s, reg: _stale_pred_for(nn_only_planner, trans_p1, s, a, n_s),
        use_neural=True, allow_backward=False,
    )

    # 3. Real feedback on broken bridge (2, 0 -> 2) with ZERO NN retraining!
    for _ in range(5):
        planner.observe_real_transition((2,), 0, (2,), neural_predictor=stale_p1_nn, use_neural=True)
        planner.observe_real_transition((0,), 1, (10,), neural_predictor=stale_p1_nn, use_neural=True)
    r_shift_replan = _rollout_graph(
        planner, trans_p2, start, goal,
        max_fwd=3, max_bwd=3,
        neural_predictor=stale_p1_nn,
        use_neural=True, allow_backward=True,
    )

    # 4. Export JSON KB -> Reload -> Swap to Adversarial Neural Heuristic!
    blob = planner.export_knowledge_json()
    reloaded = BidirectionalPeerPlanner.from_knowledge_json(blob)
    r_swap_adv = _rollout_graph(
        reloaded, trans_p2, start, goal,
        max_fwd=3, max_bwd=3,
        neural_heuristic=lambda s, a: 10.0 if a == 0 else -10.0,
        use_neural=True, allow_backward=True,
    )

    speedup = round(r_fwd_only["first_total_expanded"] / max(r_bi_nn_off["first_total_expanded"], 1), 2)
    print(
        f"  [NN OFF Bidirectional (3+3)]  reached={r_bi_nn_off['reached_goal']} steps={r_bi_nn_off['steps']} "
        f"expanded={r_bi_nn_off['first_total_expanded']} (fwd={r_bi_nn_off['first_fwd_expanded']}, bwd={r_bi_nn_off['first_bwd_expanded']})\n"
        f"  [NN OFF Forward-Only  (6+0)]  reached={r_fwd_only['reached_goal']} steps={r_fwd_only['steps']} "
        f"expanded={r_fwd_only['first_total_expanded']} -> Bidirectional speedup={speedup}x\n"
        f"  [P2 Broken Bridge: NN Only]   reached={r_nn_only_p2['reached_goal']} path={r_nn_only_p2['path'][:7]}\n"
        f"  [P2 Broken Bridge: PeerPlan]  reached={r_shift_replan['reached_goal']} steps={r_shift_replan['steps']} path={r_shift_replan['path']}\n"
        f"  [JSON Reload + Adv NN Swap]   reached={r_swap_adv['reached_goal']} steps={r_swap_adv['steps']} path={r_swap_adv['path']}",
        flush=True,
    )
    return {
        "nn_off_bidirectional": r_bi_nn_off,
        "nn_off_forward_only": r_fwd_only,
        "bidirectional_expansion_speedup": speedup,
        "p2_broken_bridge_nn_only": r_nn_only_p2,
        "p2_broken_bridge_peer_replan": r_shift_replan,
        "json_reload_adversarial_nn_swap": r_swap_adv,
    }


def _stale_pred_for(pl: BidirectionalPeerPlanner, trans: Mapping[Tuple[StateKey, int], StateKey], s: StateKey, a: int, n_s: int) -> np.ndarray:
    p = np.full(n_s, 0.04 / max(n_s - 1, 1), dtype=np.float64)
    ns = trans.get((s, a), s)
    idx = pl.transition_kb._known_states.get(ns, 0)
    p[idx] = 0.96
    return p


# =============================================================================
# REALM 2: Real DelayedCartPole (ZERO Teacher Labels — Self-Supervised Dynamics!)
# =============================================================================
def _cp_state_key(obs: np.ndarray) -> StateKey:
    """Task-agnostic 2D angular-phase discretization (theta_bin, theta_dot_bin) for world dynamics."""
    th, thd = float(obs[2]), float(obs[3])

    def _bin(v: float, edges: Tuple[float, ...]) -> int:
        b = 0
        for e in edges:
            if v >= e:
                b += 1
        return b

    b_th = _bin(th, (-0.09, -0.025, 0.025, 0.09))     # 0..4 (2 = upright center!)
    b_thd = _bin(thd, (-0.85, -0.25, 0.25, 0.85))     # 0..4 (2 = low angular velocity!)
    return (b_th, b_thd)


def _explore_cartpole_dynamics(
    planner: BidirectionalPeerPlanner,
    *,
    regime: int = 0,
    n_episodes: int = 120,
    stride: int = 3,
    seed_base: int = 7000,
    neural_predictor=None,
    use_neural: bool = False,
) -> int:
    """Purely self-supervised exploration: observes (s_t, a) -> s_{t+stride} with ZERO teacher labels!"""
    rng = np.random.default_rng(seed_base)
    n_obs = 0
    for ep in range(n_episodes):
        env = DelayedCartPole(seed=seed_base + ep, lag=0, cap=120)
        obs = env.reset()
        done = False
        while not done:
            s_key = _cp_state_key(obs)
            a = int(rng.integers(0, 2))
            phys_a = (1 - a) if regime == 1 else a
            for _ in range(stride):
                obs, _, done = env.step(phys_a)
                if done:
                    break
            ns_key = ("FAIL",) if done else _cp_state_key(obs)
            planner.observe_real_transition(
                s_key, a, ns_key,
                neural_predictor=neural_predictor,
                use_neural=use_neural,
            )
            n_obs += 1
    return n_obs


def _eval_cartpole_planner(
    planner: BidirectionalPeerPlanner,
    *,
    regime: int = 0,
    seeds: Sequence[int] = range(8000, 8020),
    cap: int = 200,
    stride: int = 3,
    neural_predictor=None,
    neural_heuristic=None,
    use_neural: bool = False,
    allow_backward: bool = True,
) -> Dict[str, Any]:
    """Closed-loop CartPole control driven purely by Goal-Backward Demand from Upright Goal (2, 2)!"""
    goals = [(2, 2), (2, 1), (2, 3)]  # Upright center band (zero teacher policy!)
    steps_all: List[int] = []
    meetings = 0
    decisions = 0
    for sd in seeds:
        env = DelayedCartPole(seed=int(sd), lag=0, cap=cap)
        obs = env.reset()
        steps = 0
        done = False
        while not done and steps < cap:
            s_key = _cp_state_key(obs)
            res = planner.plan(
                s_key, goals, [0, 1],
                max_forward_depth=3,
                max_backward_depth=4,
                beam_width=16,
                neural_predictor=neural_predictor,
                neural_heuristic=neural_heuristic,
                use_neural=use_neural,
                allow_backward=allow_backward,
            )
            decisions += 1
            if res.meeting_found:
                meetings += 1
            a = int(res.best_action) if res.best_action is not None else 0
            phys_a = (1 - a) if regime == 1 else a
            for _ in range(stride):
                if steps >= cap or done:
                    break
                obs, _, done = env.step(phys_a)
                steps += 1
        steps_all.append(steps)
    return {
        "mean_survival": round(float(np.mean(steps_all)), 2),
        "min_survival": int(min(steps_all)),
        "max_survival": int(max(steps_all)),
        "meeting_rate": round(meetings / max(decisions, 1), 4),
    }


def _run_realm_cartpole() -> Dict[str, Any]:
    print("\n================ [Realm 2] Real DelayedCartPole (ZERO Teacher Labels, Pure Dynamics + Demand) ================", flush=True)
    planner = BidirectionalPeerPlanner(step_cost=0.04, goal_reward=1.0, min_demand_reliability=0.35)
    n_p1 = _explore_cartpole_dynamics(planner, regime=0, n_episodes=160, stride=2, seed_base=7000)

    # Snapshot Phase-1 transitions to simulate a FROZEN Overconfident Phase-1 Neural World Model!
    p1_mode_map = {
        (r.state_key, r.action): r.mode_next
        for r in planner.transition_kb.rules.values()
        if r.mode_next is not None
    }

    def frozen_p1_nn(s, a, n_s, reg_fn):
        p = np.full(n_s, 0.05 / max(n_s - 1, 1), dtype=np.float64)
        pred_ns = p1_mode_map.get((s, a), s)
        idx = planner.transition_kb._known_states.get(pred_ns, 0)
        p[idx] = 0.95
        return p

    # 1. Phase 1 — NN Completely OFF (pure self-supervised transition rules + backward demand from upright goal!)
    r_p1_nn_off = _eval_cartpole_planner(planner, regime=0, stride=2, use_neural=False, allow_backward=True)

    # 2. Phase 2 (Actuator Reversal!) — Frozen Phase-1 NN World Model Alone (crashes!)
    nn_only_pl = BidirectionalPeerPlanner(step_cost=0.04, goal_reward=1.0, min_demand_reliability=0.35)
    for s in planner.transition_kb._id_to_state:
        nn_only_pl.transition_kb.register_state(s)
    r_p2_nn_only = _eval_cartpole_planner(
        nn_only_pl, regime=1, stride=2,
        neural_predictor=lambda s, a, n_s, reg: _p1_nn_for(nn_only_pl, p1_mode_map, s, a, n_s),
        use_neural=True, allow_backward=False,
    )

    # 3. Phase 2 Adaptation — Observe real reversed transitions (ZERO NN updates!)
    n_p2 = _explore_cartpole_dynamics(
        planner, regime=1, n_episodes=160, stride=2, seed_base=7500,
        neural_predictor=frozen_p1_nn, use_neural=True,
    )
    r_p2_peer_adapted = _eval_cartpole_planner(
        planner, regime=1, stride=2,
        neural_predictor=frozen_p1_nn,
        use_neural=True, allow_backward=True,
    )

    # 4. JSON Export -> Reload -> Swap to Adversarial Random Neural Heuristic on Reversed Physics!
    blob = planner.export_knowledge_json()
    reloaded = BidirectionalPeerPlanner.from_knowledge_json(blob)
    rng_h = np.random.default_rng(123)
    r_p2_swap = _eval_cartpole_planner(
        reloaded, regime=1, stride=2,
        neural_heuristic=lambda s, a: float(rng_h.standard_normal()),
        use_neural=True, allow_backward=True,
    )

    print(
        f"  [P1 Self-Sup Exploration]     transitions={n_p1}, learned_rules={len(planner.transition_kb.rules)}\n"
        f"  [P1 NN OFF (Pure Demand)]     survival={r_p1_nn_off['mean_survival']:.1f} / 200 (meeting={r_p1_nn_off['meeting_rate']*100:.1f}%)\n"
        f"  [P2 Reversed: Stale NN Only]  survival={r_p2_nn_only['mean_survival']:.1f} / 200\n"
        f"  [P2 Reversed: Peer Re-Plan]   survival={r_p2_peer_adapted['mean_survival']:.1f} / 200 (0 NN updates! arb_cred={ {k: round(v,3) for k,v in planner.arbiter.ema_acc.items()} })\n"
        f"  [P2 JSON Reload + Rand NN]    survival={r_p2_swap['mean_survival']:.1f} / 200 (meeting={r_p2_swap['meeting_rate']*100:.1f}%)",
        flush=True,
    )
    return {
        "p1_explore_transitions": n_p1,
        "p2_adapt_transitions": n_p2,
        "learned_transition_rules": len(planner.transition_kb.rules),
        "p1_nn_off_pure_demand": r_p1_nn_off,
        "p2_reversed_stale_nn_only": r_p2_nn_only,
        "p2_reversed_peer_replan": r_p2_peer_adapted,
        "p2_json_reload_random_nn_swap": r_p2_swap,
        "final_arbiter_cred": {k: round(v, 4) for k, v in planner.arbiter.ema_acc.items()},
    }


def _p1_nn_for(pl: BidirectionalPeerPlanner, mode_map: Mapping[Tuple[StateKey, int], StateKey], s: StateKey, a: int, n_s: int) -> np.ndarray:
    p = np.full(n_s, 0.05 / max(n_s - 1, 1), dtype=np.float64)
    pred_ns = mode_map.get((s, a), s)
    idx = pl.transition_kb._known_states.get(pred_ns, 0)
    p[idx] = 0.95
    return p


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "realm1_branching_graph": _run_realm_graph(),
        "realm2_cartpole_self_supervised_dynamics": _run_realm_cartpole(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"\nDone in {report['elapsed_sec']:.1f}s", flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
