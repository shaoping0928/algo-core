"""Paired 5000-step continuous-stream comparison: original online_stream vs 12-19 closed-loop.

Uses the exact `probes/online_stream.py` + `probes/architecture_oscillation_50r.py`
5000-step continuous-world specification:
  - Flappy (`max_t=2000, lag=3`, seeds 0, 1, 2)
  - DelayedCartPole (`cap=500, lag=2`, seeds 0, 1)
  - 5000 continuous steps, `fit_every=500` (10 fits), `replay_size=4000`,
    `failure_replay_fraction=0.25`, `horizon=12, step_stride=2, beam_width=64`,
    `n_trees=24, max_depth=6, ensemble_rounds=3, feature_readout="node"`,
    `fast_value=True`.

Compares:
  - `baseline`: exact original 5000-step continuous stream
  - `closed_loop`: identical 5000-step continuous stream + opt-in 12-19 mechanisms
    (EventScenes, localized EventRiskGuard + multi-hop 4-step dyadic beam +
     clean stage-internal map, bounded proactive inquiry, disjoint two-window
     online control review with conservative treatment-cap completion, and
     read-only StageBridge.dyadic_view with stage_bonus_weight=0.0).

Usage:
    python -B -m probes.online_stream_closed_loop_compare --jobs 10
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from core.arch import SystemConfig, build_search_system
from core.arch.loop import FailurePreservingReplay, _with_terminal_signal
from core.arch.types import Transition, advance_action_history
from probes.architecture_oscillation_50r import CAPS, FACTORIES

OUT = Path("results/feedback_integrity/rule_context/online_stream_closed_loop_compare.json")


def build_stream_system(task: str, seed: int, mode: str, *, review_pairs: int = 8):
    """Exact 5000-step online_stream spec; `closed_loop` adds only 12-19 opt-in flags."""
    cap = CAPS[task]
    is_cl = mode == "closed_loop"
    config = SystemConfig(
        rounds=1,
        steps_per_round=500,
        max_episode_steps=cap,
        horizon=12,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.0,
        max_history=4,
        replay_size=4000,
        seed=int(seed),
        experience_tree=is_cl,
    )
    extra = {}
    if is_cl:
        extra = dict(
            stage_search=True,
            stage_bonus_weight=0.0,  # Keep stage_dyadic_view strictly read-only!
            stage_dyadic_view=True,
            event_rule_shadow=True,
            dyadic_shadow=True,
            event_inquiry_shadow=True,
            event_scene_shadow=True,
            active_inquiry_explore=True,
            active_inquiry_budget=2,
            event_rule_control_review=True,
            event_rule_dyadic_preview=True,
            event_rule_online_review=True,
            event_rule_online_review_pairs=review_pairs,
        )
    return build_search_system(
        FACTORIES[task],
        config,
        beam_width=64,
        step_stride=2,
        ridge=1e-6,
        drop_terminal=True,
        robust_mad=8.0,
        pain_horizon=1,
        pain_gamma=0.99,
        precursor_weight=0.0,
        value_weight=0.01,
        risk_weight=100.0,
        sum_pain_weight=0.5,
        n_trees=24,
        max_depth=6,
        ensemble_rounds=3,
        max_pos_weight=150.0,
        risk_target="horizon",
        td_iters=0,
        td_damping=1.0,
        risk_model="forest",
        risk_combine="gated",
        risk_forest_threshold=0.8,
        value_target="td",
        value_td_truncated="bootstrap",
        value_aggregation="blend",
        value_blend=0.25,
        value_model="forest",
        value_rules_quality_gate=True,
        value_rules_scale=1.0,
        value_rules_confidence=False,
        value_rules_min_streak=0,
        value_td_refit_leaves=False,
        feature_readout="node",
        node_include_edges=True,
        node_include_input_edges=True,
        node_include_circuit=True,
        node_circuit_gpu=False,
        node_select_features=True,
        node_include_rbf=False,
        node_rbf_centers=64,
        node_normalize=False,
        fast_value=True,
        fast_value_lr=1e-3,
        fast_value_scale=0.5,
        fast_value_clip=10.0,
        fast_value_cap_abs=1.0,
        fast_value_cap_frac=0.05,
        fast_value_gate=False,
        fast_risk=False,
        **extra,
    )


def run_job(job) -> dict:
    task, seed, mode, total_steps, fit_every, eval_from, final_worlds, review_pairs, review_workers = job
    t0 = time.perf_counter()
    system = build_stream_system(task, seed, mode, review_pairs=review_pairs)
    cap = CAPS[task]
    feedback = system.value.arrival_feedback()
    replay_size = int(getattr(system.config, "replay_size", 4000))
    fail_replay = FailurePreservingReplay(
        replay_size, failure_fraction=0.25, tail_steps=32, seed=100 + int(seed),
    )

    tree = system.experience_tree
    shadow = getattr(system, "transition_shadow", None)
    bridge = system.stage_bridge
    dyadic_view = getattr(bridge, "dyadic_view", None) if bridge is not None else None
    planner = system._search_planner()
    saved_exploring = bool(getattr(planner, "exploring", False)) if planner is not None else False
    if planner is not None:
        planner.exploring = True

    episode_index = 0
    shadow_ep = 0
    shadow_step = 0
    env = system.env_factory(int(system.config.seed) + episode_index)
    obs = np.asarray(env.reset(), dtype=float)
    system.encoder.reset()
    system.memory.reset()
    system.memory.update(obs)
    system._reset_node_circuit(obs)
    if bridge is not None:
        system._begin_stage_demand(obs)
    history = np.zeros(0, dtype=float)
    step_in_episode = 0
    inquiry_budget = int(getattr(system, "active_inquiry_budget", 0))
    pending: list[Transition] = []
    checkpoint_evals = []
    approved_fits = []
    online_breaks_total = 0

    for step in range(1, total_steps + 1):
        round_index = (step - 1) // fit_every
        system.behavior.epsilon = max(
            system.config.min_epsilon,
            system.config.epsilon * (system.config.epsilon_decay ** round_index),
        )
        state = system.state(obs, history)
        snapshot = system._replay_snapshot()
        if hasattr(system.policy, "last_plan"):
            system.policy.last_plan = None
        action = int(system.behavior.act(state, history=history))

        # Active controlled-variable inquiry (same exact logic as System.collect_round)
        if (getattr(system, "active_inquiry_explore", False)
                and shadow is not None and shadow.scenes is not None
                and shadow.scenes.anchor is not None):
            explored_step = bool(getattr(
                system.behavior, "last_explored",
                getattr(system.policy, "last_plan", None) is None,
            ))
            if explored_step:
                plan_view = system._stage_review_view(planning_only=True)
                probe_plan = plan_view.planner.plan(
                    state, plan_view.world, plan_view.value,
                    plan_view.objective, plan_view.action_space,
                    history=history,
                )
                suggested = shadow.suggest_inquiry_action(
                    system._predicted_observed(state), history, probe_plan,
                )
                if suggested is not None:
                    system._active_inquiry_stats["offered"] += 1
                    if suggested != action:
                        system._active_inquiry_stats["used"] += 1
                    action = suggested
            elif inquiry_budget > 0:
                cur_plan = getattr(system.policy, "last_plan", None)
                if (cur_plan is not None and cur_plan.first_action == action
                        and float(cur_plan.components.get("max_pain", 0.0)) < 0.25):
                    suggested = shadow.suggest_inquiry_action(
                        system._predicted_observed(state), history, cur_plan,
                        require_open_rivals=True,
                    )
                    if suggested is not None and suggested != action:
                        inquiry_budget -= 1
                        system._active_inquiry_stats["offered"] += 1
                        system._active_inquiry_stats["used"] += 1
                        system._active_inquiry_stats["proactive_used"] += 1
                        action = suggested

        last_plan = getattr(system.policy, "last_plan", None)
        prediction = system._feedback_prediction(state, action, history)
        forecast = (system._predicted_observed(prediction).copy()
                    if prediction is not None and getattr(system.world, "weights", True) is not None
                    else None)
        if shadow is not None:
            shadow.issue(
                tree, shadow_ep, shadow_step,
                system._predicted_observed(state), history, action, forecast, last_plan,
            )

        next_obs, signal, done = env.step(action)
        signal, done = _with_terminal_signal(signal, done)
        next_obs = np.asarray(next_obs, dtype=float)
        next_history = advance_action_history(
            history, action, int(system.config.max_history),
        )
        observed_next = system._observed(next_obs, next_history)
        system.memory.update(next_obs, signal)
        system._step_node_circuit(next_obs, predicted=prediction)
        next_circuit = (
            system.node_bank.circuit_snapshot()
            if system.node_bank is not None and hasattr(system.node_bank, "circuit_snapshot")
            else None
        )
        if bridge is not None:
            system._advance_stage_demand(next_obs)
        next_state = system.state(next_obs, next_history)
        tr_info = dict(snapshot, input_values=dict(state.node_values))
        cur_circuit = state.info.get("circuit")
        if cur_circuit is not None:
            tr_info["circuit_values"] = cur_circuit
        if next_circuit is not None:
            tr_info["next_circuit_values"] = next_circuit
        transition = Transition(
            obs=obs.copy(),
            action=action,
            next_obs=next_obs.copy(),
            signal=signal,
            episode=int(episode_index),
            step=int(step_in_episode),
            history=history.copy(),
            info=tr_info,
        )
        if tree is not None:
            committed = tree.append(
                replace(
                    transition,
                    episode=int(shadow_ep),
                    step=int(shadow_step),
                    obs=system._predicted_observed(state),
                    next_obs=observed_next,
                ),
                prediction=forecast,
            )
            if shadow is not None:
                if committed:
                    f_last = tree.frames[-1]
                    shadow.observe(f_last, tree)
                    if dyadic_view is not None:
                        dyadic_view.observe_step(
                            f_last.before, f_last.after, f_last.action, history, f_last.done,
                        )
                else:
                    shadow.cancel()

        system.encoder.observe(transition)
        pending.append(transition)
        if feedback is not None:
            feedback.observe(next_state, signal)
        step_in_episode += 1
        shadow_step += 1
        terminal = bool(done)

        if terminal:
            if shadow is not None:
                shadow.close()
            if tree is not None:
                tree.truncate()
            episode_index += 1
            shadow_ep += 1
            shadow_step = 0
            env = system.env_factory(int(system.config.seed) + episode_index)
            obs = np.asarray(env.reset(), dtype=float)
            system.encoder.reset()
            system.memory.reset()
            system.memory.update(obs)
            system._reset_node_circuit(obs)
            if bridge is not None:
                system._begin_stage_demand(obs)
            history = np.zeros(0, dtype=float)
            step_in_episode = 0
            inquiry_budget = int(getattr(system, "active_inquiry_budget", 0))
        else:
            obs = next_obs
            history = next_history

        if step % fit_every == 0:
            # Close any mid-episode shadow prefix before refitting scenes/dyadic!
            if not terminal:
                if shadow is not None:
                    shadow.close()
                if tree is not None:
                    tree.truncate()
                shadow_ep += 1
                shadow_step = 0
            if dyadic_view is not None:
                online_breaks_total += dyadic_view.report()["online"]["breaks"]
            replay = fail_replay.update(pending)
            live_mem = system.memory
            live_enc = system.encoder
            live_circuit = (copy.deepcopy(system.node_bank.circuit_field)
                            if getattr(system.node_bank, "circuit_field", None) is not None else None)
            system.memory = copy.deepcopy(live_mem)
            system.encoder = copy.deepcopy(live_enc)
            try:
                system.fit(replay)
            finally:
                system.memory = live_mem
                system.encoder = live_enc
                if live_circuit is not None:
                    system.node_bank.circuit_field = live_circuit
            pending = []
            fit_index = step // fit_every

            # Closed-loop formal disjoint two-window review (only when enabled & verified rules exist).
            rev = None
            if (mode == "closed_loop" and fit_index >= 2
                    and getattr(system, "event_guard", None) is not None
                    and system.event_guard.has_verified_rules()):
                rev = system.maybe_review_event_control(
                    pairs_per_window=review_pairs, confidence=2.0,
                    max_episode_steps=cap, allow_horizon_complete=True,
                    max_workers=review_workers,
                )
                if rev and rev["approved"]:
                    approved_fits.append(fit_index)

            if fit_index >= eval_from:
                # Evaluate on an isolated frozen view so the ongoing live episode's
                # memory, encoder, and circuit field are never clobbered mid-stream.
                eval_view = system._stage_review_view()
                if getattr(eval_view, "stage_bridge", None) is not None:
                    eval_view.stage_bridge = copy.deepcopy(eval_view.stage_bridge)
                ev = eval_view.evaluate(worlds=5, seed_base=2_000_000)
                ga = bool(
                    getattr(system, "event_guard", None) is not None
                    and system.event_guard.control_allowed()
                )
                rev_windows = [
                    {
                        "mean_gain": round(float(w["mean_gain"]), 1) if w["mean_gain"] is not None else None,
                        "se": round(float(w["se"]), 1) if w["se"] is not None else None,
                        "lower": round(float(w["lower_bound"]), 1) if w["lower_bound"] is not None else None,
                        "complete": bool(w["complete"]),
                        "ctrl_steps": int(w["controlled_steps"]),
                        "approved": bool(w["approved"]),
                    }
                    for w in (rev.get("windows", ()) if rev else ())
                ]
                checkpoint_evals.append({
                    "fit": int(fit_index),
                    "step": int(step),
                    "mean_steps": round(float(ev["mean_steps"]), 2),
                    "pain_rate": round(float(ev["pain_rate"]), 3),
                    "timeout_rate": round(float(ev["timeout_rate"]), 3),
                    "guard_approved": ga,
                    "review_gains": [w["mean_gain"] for w in rev_windows],
                    "review_windows": rev_windows,
                })
                rw_str = ""
                if rev_windows:
                    rw_str = " rw=" + "/".join(
                        f"{w['mean_gain']:+.0f}(lb={w['lower']:+.0f})" if w["lower"] is not None else "nan"
                        for w in rev_windows
                    )
                print(
                    f"  [{task:13s} s={seed} {mode:11s}] r{fit_index:02d} ({time.perf_counter()-t0:5.1f}s) "
                    f"5w={ev['mean_steps']:6.1f} ga={int(ga)}{rw_str}",
                    flush=True,
                )

    if planner is not None:
        planner.exploring = saved_exploring

    # Final 24-world independent held-out evaluation!
    final_seed = 9_900_000 + int(seed) * 100
    final_ev = system.evaluate(worlds=final_worlds, seed_base=final_seed, details=True)
    ws = final_ev["world_steps"]

    late = [c["mean_steps"] for c in checkpoint_evals if c["fit"] >= 5]
    mech = None
    if mode == "closed_loop":
        scenes = shadow.scenes
        sv = scenes.scope.report().get("versions", [])
        h1 = (
            {
                "cond": sv[0]["condition"],
                "confirmed": sv[0]["counts"].get("confirmed", 0),
                "counterexamples": sv[0]["counts"].get("counterexamples", 0),
                "outside_terminal": sv[0]["counts"].get("outside_terminal", 0),
            }
            if sv else None
        )
        active_h2 = None
        for sc in reversed(scenes.scenes.get(False, ())):
            sel = sc.competition.selected
            if 0 <= sel < len(sc.proposals) and sc.proposals[sel].status() == "supported":
                p = sc.proposals[sel]
                active_h2 = {
                    "version": sc.version,
                    "cond": p.report(sc.relations.names)["condition"],
                    "votes": dict(p.votes),
                }
                break
        dv = dyadic_view.report() if dyadic_view is not None else None
        mech = {
            "approved_fits": approved_fits,
            "final_approved": bool(system.event_guard.control_allowed()),
            "clean_map_active": bool(system.event_guard._clean_model is not None),
            "h1": h1,
            "active_h2": active_h2,
            "active_inquiry": dict(system._active_inquiry_stats),
            "dyadic_view": {
                "admitted": dv["admitted"],
                "train_sep": dv["train_separation"],
                "holdout_sep": dv["holdout_separation"],
                "n_breaks": dv["n_breaks"],
                "online_breaks_total": online_breaks_total,
                "mean_span": dv["mean_reliable_span"],
            } if dv else None,
        }

    return {
        "task": task,
        "seed": int(seed),
        "mode": mode,
        "total_steps": int(total_steps),
        "episodes_trained": int(episode_index),
        "r5_to_r10_mean": round(float(np.mean(late)), 2) if late else None,
        "r5_to_r10_min": round(float(min(late)), 2) if late else None,
        "final_24w_mean": round(float(final_ev["mean_steps"]), 2),
        "final_24w_median": round(float(np.median(ws)), 1),
        "final_24w_max": int(max(ws)),
        "final_24w_cap_rate": round(float(sum(x >= cap for x in ws)) / max(len(ws), 1), 3),
        "checkpoints": checkpoint_evals,
        "mechanisms": mech,
        "sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-steps", type=int, default=5000)
    parser.add_argument("--fit-every", type=int, default=500)
    parser.add_argument("--eval-from", type=int, default=2)
    parser.add_argument("--final-worlds", type=int, default=24)
    parser.add_argument("--review-pairs", type=int, default=12)
    parser.add_argument("--review-workers", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    if args.smoke:
        jobs = [
            ("flappy", 0, "baseline", 200, 100, 1, 2, 2, 1),
            ("flappy", 0, "closed_loop", 200, 100, 1, 2, 2, args.review_workers),
        ]
    else:
        jobs = []
        for seed in (0, 1, 2):
            for mode in ("baseline", "closed_loop"):
                jobs.append(("flappy", seed, mode, args.total_steps, args.fit_every,
                             args.eval_from, args.final_worlds, args.review_pairs,
                             args.review_workers if mode == "closed_loop" else 1))
        for seed in (0, 1):
            for mode in ("baseline", "closed_loop"):
                jobs.append(("cartpole_lag2", seed, mode, args.total_steps, args.fit_every,
                             args.eval_from, args.final_worlds, args.review_pairs,
                             args.review_workers if mode == "closed_loop" else 1))

    results = []
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as pool:
        futs = [pool.submit(run_job, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            m = r["mechanisms"]
            m_str = (f" | appr={m['approved_fits']} final={m['final_approved']} "
                     f"inq={m['active_inquiry']['used']} dv_breaks={m['dyadic_view']['n_breaks']}"
                     if m else "")
            print(f"[{r['task']:13s} s={r['seed']} {r['mode']:11s}] ({r['sec']:5.1f}s) "
                  f"r5-10: mean={r['r5_to_r10_mean']} min={r['r5_to_r10_min']} | "
                  f"final24w: mean={r['final_24w_mean']} med={r['final_24w_median']} "
                  f"cap={r['final_24w_cap_rate']:.1%}{m_str}", flush=True)

    results.sort(key=lambda x: (x["task"], x["seed"], x["mode"]))
    if not args.smoke:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
