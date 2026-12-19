"""Capture concrete runtime instances of every user-described learning mechanism on Flappy Bird.

Records verbatim, timestamped (round, episode, step) evidence of:
  1. Short-horizon physics learning (gravity/flap/delay) & clean vs raw dyadic multi-step error
  2. H1 boundary rule discovery & localized avoidance (0.0 on safe directions)
  3. Non-doubt of H1 across pipe collisions (round-by-round confirmed/counterexamples/outside_terminal)
  4. H2 scene differentiation, rule evolution (rejected rivals vs winning relational rule),
     and A & ~B safe pipe-gap passage verification
  5. Controlled-variable active inquiry events (which exact competing hypotheses were split,
     what action was chosen, and what factual outcome occurred)
  6. Rule lifecycle: EventScenes carried structures + WorldRuleBank QuickScreen parked/wake/expired events
  7. Multi-hop 4-step dyadic beam rescue events (exact distant rescue frames where 6-step fine
     search saw 0 risk while 46-step multi-hop beam prevented a distant trap, with surviving macro path)
  8. Dyadic predictability stage segmentation on a real multi-pipe episode (L* span profile &
     exact dyadic_break timestamps aligned with pipe switches)

Usage:
    python -B -m probes.flappy_mechanism_capture --jobs 2
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.arch.dyadic_stages import DyadicStageObserver
from core.arch.experience_tree import Frame
from probes.stage_guidance_transfer import build_transfer_system

OUT = Path("results/feedback_integrity/rule_context/flappy_mechanism_capture.json")


def _trace_one_surviving_macro(guard, dyadic, state_row, hist_row):
    """Find one concrete surviving 4-step macro sequence for diagnostic storytelling."""
    beam_prims = guard._select_beam_primitives(dyadic)
    if not beam_prims:
        return None
    model = guard._clean_model if guard._clean_model is not None else dyadic._maps[1]
    linear, bias, effects = model.linear, model.bias, model.effects[0]
    dim = dyadic._dim
    cur, prev_act = guard._encode_dyadic_states(
        dyadic, state_row[None], hist_row[None] if hist_row is not None and len(hist_row) else None,
    )
    seqs = [[]]
    for _ in range(guard.macro_hops):
        next_curs, next_prevs, next_seqs = [], [], []
        for idx in range(len(cur)):
            c0 = cur[idx:idx + 1]
            p0 = float(prev_act[idx])
            for prim, wc in beam_prims:
                c = c0
                step_len = len(wc)
                bef = np.empty((step_len, dim), dtype=float)
                aft = np.empty((step_len, dim), dtype=float)
                for t, code in enumerate(wc):
                    bef[t] = c[0, :dim]
                    c = c @ linear + (bias + effects[code])
                    aft[t] = c[0, :dim]
                act_v = np.asarray(prim, dtype=float)
                prev_v = np.empty(step_len, dtype=float)
                prev_v[0] = p0
                if step_len > 1:
                    prev_v[1:] = act_v[:-1]
                risks = guard.score_batch(bef, aft, act_v, prev_v)
                if np.isfinite(aft).all() and np.all(risks < guard.threshold):
                    next_curs.append(c[0])
                    next_prevs.append(float(prim[-1]))
                    next_seqs.append(seqs[idx] + [list(prim)])
        if not next_curs:
            return None
        cur_arr = np.vstack(next_curs)
        prev_arr = np.asarray(next_prevs, dtype=float)
        if len(cur_arr) > 16:
            keep = guard._diverse_prune(cur_arr[:, :dim], 16)
            cur = cur_arr[keep]
            prev_act = prev_arr[keep]
            seqs = [next_seqs[int(i)] for i in keep]
        else:
            cur = cur_arr
            prev_act = prev_arr
            seqs = next_seqs
    return seqs[0] if seqs else None


def run_seed(seed: int) -> dict:
    t0 = perf_counter()
    s = build_transfer_system(
        "Flappy", seed, "review",
        stage_value_mode="validated",
        stage_event_horizons=(6, 16, 32, 64),
        world_rule_quick_screen=True,
        world_rule_opportunity_windows=True,
        event_rule_shadow=True,
        dyadic_shadow=True,
        event_inquiry_shadow=True,
        event_scene_shadow=True,
        active_inquiry_explore=True,
        active_inquiry_budget=2,
        event_rule_control_review=True,
        event_rule_dyadic_preview=True,
        event_rule_online_review=True,
        event_rule_online_review_pairs=10,
        stage_dyadic_view=True,
    )

    # Instrument active controlled-variable inquiries to capture EXACT competing rules split!
    captured_inquiries = []
    orig_suggest = s.transition_shadow.suggest_inquiry_action
    cur_round_box = {"round": 1}

    def watch_suggest(before, history, plan, *, require_open_rivals=False):
        branches = getattr(plan, "shadow_branches", ()) if plan is not None else ()
        found = (s.transition_shadow.scenes.propose_query(before, history, branches)
                 if s.transition_shadow.scenes is not None and branches else None)
        res = orig_suggest(before, history, plan, require_open_rivals=require_open_rivals)
        if res is not None and found is not None and len(captured_inquiries) < 8:
            bank = s.transition_shadow.scenes.scenes.get(found["inside"], ())
            sc = next((x for x in reversed(bank) if x.version == found["version"]), None)
            if sc is not None:
                names = sc.relations.names
                sel_idx = found["selected"]
                sel_cond = sc.proposals[sel_idx].report(names)["condition"] if 0 <= sel_idx < len(sc.proposals) else None
                rival_conds = [
                    {
                        "idx": r_i,
                        "cond": sc.proposals[r_i].report(names)["condition"],
                        "status": sc.proposals[r_i].status(),
                        "votes": dict(sc.proposals[r_i].votes),
                    }
                    for r_i in found.get("open_rivals", found.get("separates", ()))[:3]
                    if 0 <= r_i < len(sc.proposals)
                ]
                captured_inquiries.append({
                    "round": cur_round_box["round"],
                    "episode_hint": int(s._episode_counter) - 1,
                    "proactive": bool(require_open_rivals),
                    "obs": [round(float(v), 4) for v in before],
                    "chosen_plan_prefix": found["chosen"],
                    "alternative_inquiry_prefix": found["alternative"],
                    "horizon": found["horizon"],
                    "scene_version": found["version"],
                    "selected_rule": sel_cond,
                    "split_rivals": rival_conds,
                    "chosen_split_pairs": found["chosen_split"],
                    "alt_split_pairs": found["alternative_split"],
                })
        return res

    rows = []
    round_timeline = []
    online_breaks_total = 0

    with patch.object(s.transition_shadow, "suggest_inquiry_action", watch_suggest):
        for i in range(9):
            cur_round_box["round"] = i + 1
            s.begin_training_round()
            cfg = s.config
            s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay ** i)
            batch = s.collect_round()
            online_breaks_total += s.stage_bridge.dyadic_view.report()["online"]["breaks"]
            rows.extend(batch)
            s.fit(rows)

            rev = None
            if i in (5, 6, 8) and s.event_guard.has_verified_rules():
                rev = s.maybe_review_event_control(
                    pairs_per_window=10, confidence=2.0, max_episode_steps=1200,
                )

            # Snapshot H1 & H2 evolution every round
            scenes = s.transition_shadow.scenes
            sv = scenes.scope.report().get("versions", [])
            h1_snap = (
                {
                    "cond": sv[0]["condition"],
                    "confirmed": sv[0]["counts"].get("confirmed", 0),
                    "counterexamples": sv[0]["counts"].get("counterexamples", 0),
                    "outside_terminal": sv[0]["counts"].get("outside_terminal", 0),
                    "rate": round(float(sv[0]["rate"]), 4) if sv[0].get("rate") is not None else None,
                }
                if sv else None
            )
            h2_bank = scenes.scenes.get(False, ())
            h2_latest = None
            if h2_bank:
                sc = h2_bank[-1]
                rep = sc.report()
                h2_latest = {
                    "version": rep["version"],
                    "carried": rep["discovery"].get("carried", 0),
                    "selected": rep["proposals"][sc.competition.selected]["condition"]
                    if 0 <= sc.competition.selected < len(rep["proposals"]) else None,
                    "proposals_summary": [
                        {
                            "idx": idx,
                            "cond": p["condition"],
                            "status": p["status"],
                            "support": p["votes"].get("support", 0),
                            "counter": p["votes"].get("counter", 0),
                            "carried_from": p.get("historical", {}).get("carried_from"),
                        }
                        for idx, p in enumerate(rep["proposals"][:4])
                    ],
                }
            # Count real pipe vs boundary deaths in this round's batch
            ev_cnt = {"boundary_death": 0, "pipe_death": 0, "pipe_switch": 0}
            for r in batch:
                if r.signal.done:
                    if abs(float(r.next_obs[0])) > 0.5:
                        ev_cnt["boundary_death"] += 1
                    else:
                        ev_cnt["pipe_death"] += 1
                elif abs(float(r.next_obs[4]) - float(r.obs[4])) > 0.4:
                    ev_cnt["pipe_switch"] += 1

            round_timeline.append({
                "round": i + 1,
                "events_in_round": ev_cnt,
                "h1_v0": h1_snap,
                "h2_latest": h2_latest,
                "review_approved": bool(rev and rev["approved"]),
                "review_gains": [
                    round(float(w["mean_gain"]), 1) if w["mean_gain"] is not None else None
                    for w in (rev.get("windows", ()) if rev else ())
                ],
                "active_inquiry_cum": dict(s._active_inquiry_stats),
                "dyadic_view_breaks": s.stage_bridge.dyadic_view.report()["n_breaks"],
                "dyadic_view_admitted": s.stage_bridge.dyadic_view.report()["admitted"],
            })

    # 1) Physics & Clean vs Raw DyadicTransition multi-step accuracy
    dyadic = s.transition_shadow.jumps.model
    raw_m1 = dyadic._maps[1]
    clean_m1 = s.event_guard._clean_model
    physics_capture = {
        "raw_bias": [round(float(v), 6) for v in raw_m1.bias[:6]],
        "clean_bias": [round(float(v), 6) for v in clean_m1.bias[:6]] if clean_m1 is not None else None,
        "action0_effect_obs": [round(float(v), 6) for v in (clean_m1 or raw_m1).effects[0, 0, :6]],
        "action1_effect_obs": [round(float(v), 6) for v in (clean_m1 or raw_m1).effects[0, 1, :6]],
        "learned_4step_primitives": [list(p) for p in s.event_guard.primitives],
    }

    # Capture retained H2 scene pool (showing deprioritized / supported / carried rules!)
    h2_retained_pool = []
    for sc in s.transition_shadow.scenes.scenes.get(False, ()):
        rep = sc.report()
        h2_retained_pool.append({
            "version": rep["version"],
            "carried": rep["discovery"].get("carried", 0),
            "selected_idx": sc.competition.selected,
            "proposals": [
                {
                    "idx": idx,
                    "cond": p["condition"],
                    "status": p["status"],
                    "votes": dict(p["votes"]),
                    "carried_from": p.get("historical", {}).get("carried_from"),
                }
                for idx, p in enumerate(rep["proposals"])
            ],
        })

    # Capture WorldRuleBank QuickScreen lifecycle events (parked / wake / guard_hits / refit_expired)
    rb = getattr(s.world, "rule_bank", None)
    world_rule_events = []
    if rb is not None:
        for coord, learner in enumerate(rb.learners):
            qs = getattr(learner, "quick_screen", None)
            if qs is not None and (qs.stats.get("parked", 0) or qs.stats.get("wake", 0)):
                world_rule_events.append({
                    "coord": coord,
                    "active_rules": learner.active(),
                    "qs_stats": dict(qs.stats),
                    "sample_events": [
                        {"clock": int(ev[0]), "kind": str(ev[1]), "gain": round(float(ev[3]), 6) if len(ev) > 3 and ev[3] is not None else None}
                        for ev in list(qs.events)[:8]
                    ],
                })

    # 2) Frozen rollout capture (with EventRiskGuard + Multi-Hop Dyadic Macro Beam active)
    #    Capture:
    #    - Concrete distant macro-rescue frames (with surviving 4-step macro path!)
    #    - Concrete A & ~B safe pipe-gap passages (obs inside |x2|<=0.065, guard score == 0.0, survived!)
    #    - Concrete multi-pipe episode showing L* reliable span & exact dyadic_break timestamps!
    s.config.max_episode_steps = 1200
    frozen = s._stage_review_view()
    guard = frozen.event_guard
    guard.approved_version = guard.version

    eval_seed = 9_800_000 + seed
    macro_rescues = []
    safe_gap_passages = []
    boundary_avoidances = []
    best_ep_frames = []
    best_ep_switches = []
    best_ep_meta = None
    world_lengths = []
    world_pipes = []

    with frozen.evaluation_mode():
        for w in range(12):
            env = frozen.env_factory(eval_seed + w)
            obs = np.asarray(env.reset(), dtype=float)
            frozen.encoder.reset()
            frozen.memory.reset()
            frozen.memory.update(obs)
            frozen._reset_node_circuit(obs)
            if getattr(frozen.world, "residual_bias", None) is not None:
                frozen.world.residual_bias.reset()
            frozen._begin_stage_demand(obs)
            history = np.zeros(0, dtype=float)
            last_signal = None
            ep_frames = []
            ep_switches = []
            for step in range(1200):
                guard.intervened = False
                state = frozen.state(obs, history, signal=last_signal)
                action = int(frozen.policy.act(state, history=history))
                plan = getattr(frozen.policy, "last_plan", None)

                # If guard intervened, compare against guard-off reference action!
                if guard.intervened and len(macro_rescues) < 5:
                    ref_view = frozen._stage_review_view(planning_only=True)
                    ref_view.event_guard.approved_version = None
                    ref_view.event_guard.trial_version = None
                    ref_plan = ref_view.planner.plan(
                        state, ref_view.world, ref_view.value,
                        ref_view.objective, ref_view.action_space, history.copy(),
                    )
                    ref_act = int(ref_plan.first_action)
                    if ref_act != action:
                        ref_fine_pain = float(ref_plan.components.get("max_pain", 0.0))
                        # Check if this was a distant (>6 step) rescue!
                        if ref_fine_pain < 0.5 and obs[2] > 0.08:
                            # Trace one surviving multi-hop macro path from chosen state!
                            macro_seq = _trace_one_surviving_macro(
                                guard, dyadic, obs, history,
                            )
                            macro_rescues.append({
                                "world": w, "step": step,
                                "obs": {
                                    "y": round(float(obs[0]), 4),
                                    "vy10": round(float(obs[1]), 4),
                                    "pipe_dx": round(float(obs[2]), 4),
                                    "gap_minus_y": round(float(obs[3]), 4),
                                },
                                "guard_off_action": ref_act,
                                "guard_off_6step_max_pain": round(ref_fine_pain, 4),
                                "rescued_action": action,
                                "surviving_macro_plan_sample": macro_seq[:6] if macro_seq else None,
                            })
                        elif abs(obs[0]) > 0.35 and len(boundary_avoidances) < 3:
                            boundary_avoidances.append({
                                "world": w, "step": step,
                                "obs": {"y": round(float(obs[0]), 4), "vy10": round(float(obs[1]), 4)},
                                "guard_off_action": ref_act,
                                "rescued_action": action,
                            })

                next_obs, signal, done = env.step(action)
                next_obs = np.asarray(next_obs, dtype=float)
                prev_a = float(history[0]) if len(history) else 0.0
                g_score = float(guard.score_batch(
                    obs[None], next_obs[None], np.array([float(action)]), np.array([prev_a])
                )[0])
                # Capture real A & ~B safe pipe-gap passage!
                if not done and abs(next_obs[2]) <= 0.06 and abs(obs[2]) > 0.06 and len(safe_gap_passages) < 4:
                    safe_gap_passages.append({
                        "world": w, "step": step,
                        "pipe_dx": round(float(next_obs[2]), 4),
                        "gap_minus_y": round(float(next_obs[3]), 4),
                        "y": round(float(next_obs[0]), 4),
                        "event_guard_risk": round(g_score, 6),
                        "outcome": "survived_pipe_entry",
                    })
                if not done and abs(next_obs[4] - obs[4]) > 0.4:
                    ep_switches.append(step)
                ep_frames.append(Frame(
                    w, step, int(action), obs.tolist(), next_obs.tolist(),
                    float(signal.dopamine), float(signal.pain),
                    None, None, None, None, None, None, bool(done),
                ))
                last_signal = signal
                history = np.concatenate(([float(action)], history))[:frozen.config.max_history]
                obs = next_obs
                if done:
                    break
            world_lengths.append(len(ep_frames))
            world_pipes.append(int(env.world.passed))
            if len(ep_switches) >= len(best_ep_switches) and len(ep_frames) > len(best_ep_frames):
                best_ep_frames = ep_frames
                best_ep_switches = ep_switches
                best_ep_meta = {"world": w, "steps": len(ep_frames), "pipes_passed": int(env.world.passed)}

    # Analyze the richest multi-pipe episode with DyadicStageObserver (using clean 1-step map!)
    stage_obs = DyadicStageObserver()
    # Measure L* and breaks on the captured multi-pipe episode
    ep_stage_rep = stage_obs.analyze(dyadic.frozen(), best_ep_frames) if best_ep_frames else {}
    # Also compute clean 1-step error vs raw 1-step error on that episode
    clean_vs_raw_ep = None
    if best_ep_frames and clean_m1 is not None:
        # Compare 16-step rollout accuracy on a smooth segment [10..26] of best_ep_frames
        if len(best_ep_frames) > 30:
            start_t = 10
            h_vec = np.array([best_ep_frames[start_t - k].action for k in range(1, 6)], dtype=float)
            word16 = tuple(best_ep_frames[start_t + k].action for k in range(16))
            raw_p = dyadic.path(np.array(best_ep_frames[start_t].before), h_vec, word16)
            # Clean rollout
            cur, _ = guard._encode_dyadic_states(
                dyadic, np.array(best_ep_frames[start_t].before)[None], h_vec[None],
            )
            clean_traj = []
            for a in word16:
                c = dyadic._codes[a]
                cur = cur @ clean_m1.linear + (clean_m1.bias + clean_m1.effects[0, c])
                clean_traj.append(cur[0, :6].copy())
            clean_traj = np.array(clean_traj)
            actual16 = np.array([best_ep_frames[start_t + k].after for k in range(16)])
            clean_vs_raw_ep = {
                "raw_16step_max_err": round(float(np.max(np.abs(raw_p - actual16))), 6),
                "clean_16step_max_err": round(float(np.max(np.abs(clean_traj - actual16))), 8),
            }

    return {
        "seed": seed,
        "sec": round(perf_counter() - t0, 1),
        "eval_12w_mean_steps": round(float(np.mean(world_lengths)), 2),
        "eval_12w_max_steps": int(max(world_lengths)),
        "eval_12w_mean_pipes": round(float(np.mean(world_pipes)), 2),
        "physics_capture": physics_capture,
        "clean_vs_raw_16step_check": clean_vs_raw_ep,
        "round_timeline": round_timeline,
        "h2_retained_pool": h2_retained_pool,
        "captured_inquiries": captured_inquiries,
        "world_rule_lifecycle_events": world_rule_events,
        "captured_macro_rescues": macro_rescues,
        "captured_boundary_avoidances": boundary_avoidances,
        "captured_safe_gap_passages": safe_gap_passages,
        "captured_multipipe_episode": {
            "meta": best_ep_meta,
            "actual_pipe_switch_steps": best_ep_switches,
            "dyadic_stage_report": {
                "mean_reliable_span": round(ep_stage_rep.get("mean_reliable_span", 0.0), 2),
                "median_reliable_span": ep_stage_rep.get("median_reliable_span"),
                "frac_span_ge_8": round(ep_stage_rep.get("frac_span_ge_8", 0.0), 4),
                "frac_span_ge_16": round(ep_stage_rep.get("frac_span_ge_16", 0.0), 4),
                "n_breaks": ep_stage_rep.get("n_breaks", 0),
                "breaks": ep_stage_rep.get("breaks", []),
                "n_segments": ep_stage_rep.get("n_segments", 0),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_seed, sd) for sd in (18701, 118701)]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(f"[Flappy seed={r['seed']}] ({r['sec']}s) eval12w={r['eval_12w_mean_steps']} "
                  f"(max={r['eval_12w_max_steps']}, pipes={r['eval_12w_mean_pipes']}) | "
                  f"inquiries={len(r['captured_inquiries'])} rescues={len(r['captured_macro_rescues'])} "
                  f"safe_gaps={len(r['captured_safe_gap_passages'])} "
                  f"ep_breaks={r['captured_multipipe_episode']['dyadic_stage_report']['n_breaks']}/"
                  f"{len(r['captured_multipipe_episode']['actual_pipe_switch_steps'])}")

    results.sort(key=lambda x: x["seed"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
