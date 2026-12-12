"""Read-only audit of the StageBridge functionality on Flappy.

Modes:
  off      -- no StageBridge
  gated    -- StageBridge with support/confidence/action-feasibility gates
  verified -- gated, prefer validated factors with positive source-specific lift
  active   -- gated plus validated-demand persistence, regime default off
  tiebreak -- active plus stage tie-break (margin 0.01)
  veto     -- active plus stage veto

The report separates quantity (how many stages/factors/settlements),
quality (edge/factor/credit statistics), adoption (validated factors,
bonus activation, decision changes) and accuracy (stage-arrival precision,
stage-value error, survival).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import SystemConfig, build_search_system
from probes.architecture_flappy_compare import TRAIN_SEED, play, train_factory

CAP = 2000
FRAMES = 2000
ROUNDS = 4
SEEDS = (200, 201, 202, 203, 204)


def _mean(values):
    return float(np.mean(values)) if values else 0.0


def _train(mode, *, guard_training=False, replay_out=None, seed=0,
           stage_weight=0.05, action_sink=None, world_residual=False, experience_tree=False):
    per_round = max(1, FRAMES // ROUNDS)
    stage_on = mode != "off"
    system = build_search_system(
        train_factory,
        SystemConfig(
            rounds=ROUNDS,
            steps_per_round=per_round,
            max_episode_steps=CAP,
            horizon=8,
            gamma=0.98,
            epsilon=0.25,
            epsilon_decay=0.65,
            min_epsilon=0.05,
            seed=seed,
            replay_size=FRAMES,
            experience_tree=experience_tree,
        ),
        beam_width=64,
        stage_search=stage_on,
        stage_bonus_weight=stage_weight,
        world_residual=world_residual,
        stage_guard_return=guard_training,
        stage_prefer_validated_factor=(mode == "verified"),
        stage_tie_break=(mode == "tiebreak"),
        stage_tie_margin=0.01,
        stage_veto=(mode == "veto"),
    )
    bridge = system.stage_bridge
    if action_sink is not None and bridge is not None:
        # Keep observations paired with the predicate in force at decision
        # time. A refit can change both the threshold and the projection.
        pending = []
        observed = 0

        def capture(row):
            d = bridge.demand
            row.update(index=observed, factor=d.factor_id, source=bridge._current_stage,
                       threshold=d.threshold, above=d.above, confidence=d.confidence,
                       utility=d.utility, actual_hit=None, exit=None, observed_steps=0,
                       passage_hit=None, boundary=None, return_steps=0, net_return=0.,
                       end="truncated")
            pending.append(row)
            action_sink(row)

        def credit(demand):
            factor = bridge.belief.factor_of(demand.stage_id, demand.factor_id)
            return float(factor.credit) if factor else 0.

        observe = bridge.observe_step

        def observe_real(obs, nxt, signal, done, **kwargs):
            nonlocal observed
            active = [row for row in pending if row["boundary"] is None]
            d = bridge.demand
            satisfied = bool(active and bridge.factor_satisfied(nxt[None])[0])
            before = credit(d) if active else None
            cuts = observe(obs, nxt, signal, done, **kwargs)
            observed += 1
            terminal = bool(done or signal.done)
            for row in active:
                age = observed - row["index"]
                if satisfied and row["passage_hit"] is None:
                    row["passage_hit"] = age
                if age <= system.planner.horizon:
                    row["observed_steps"] = age
                    row["actual_hit"] = row["passage_hit"]
                    if cuts:
                        row["exit"] = cuts[0]
                if cuts or terminal:
                    # This update belongs to the whole passage, not every
                    # decision in it. Group by boundary index before summing.
                    row["boundary"] = dict(index=observed - 1, age=age,
                                           signal=cuts[0] if cuts else "terminal",
                                           terminal=terminal, pain=float(signal.pain),
                                           credit_before=before, credit_after=credit(d))
            for row in pending:
                row["return_steps"] += 1
                row["net_return"] += float(signal.dopamine) - float(signal.pain)
                if terminal or row["return_steps"] == 64:
                    row["end"] = "terminal" if terminal else "horizon"
            pending[:] = [row for row in pending if row["end"] == "truncated"]
            return cuts

        system.planner.stage_action_sink = capture
        bridge.observe_step = observe_real
    if bridge is not None and mode in ("active", "tiebreak", "veto"):
        bridge.persist_validated_demand = True
        bridge.use_regime = False
    calls = [0, 0, 0.0]
    if bridge is not None:
        original = bridge.stage_bonus

        def counted(states):
            out = original(states)
            calls[0] += 1
            calls[1] += int(np.any(out > 0.0))
            calls[2] += float(np.sum(out))
            return out

        bridge.stage_bonus = counted
    replay = []
    for round_index in range(ROUNDS):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon * (system.config.epsilon_decay ** round_index),
            )
        if action_sink is not None and bridge is not None:
            pending.clear()
        rows = system.collect_round(per_round)
        replay.extend(rows)
        if len(replay) > FRAMES:
            replay = replay[-FRAMES:]
        system.fit(replay)
    if action_sink is not None and bridge is not None:
        system.planner.stage_action_sink = None
        bridge.observe_step = observe
    if replay_out is not None:
        replay_out.extend(replay)
    return system, bridge, calls, len(replay)


def _summarize_bridge(bridge):
    if bridge is None:
        return None
    report = bridge.diagnostics()
    edges = report.pop("stage_edges", [])
    factors = report.pop("belief_factors", [])
    validated = report.pop("validated_factors", [])
    credits = [float(item["credit"]) for item in factors]
    supports = [int(item["support"]) for item in factors]
    edge_probs = [float(item["success_prob"]) for item in edges]
    edge_supports = [int(item["support"]) for item in edges]
    report["edge_success_mean"] = _mean(edge_probs)
    report["edge_support_mean"] = _mean(edge_supports)
    report["factor_support_mean"] = _mean(supports)
    report["factor_credit_mean"] = _mean(credits)
    report["factor_credit_positive"] = int(sum(value > 0.0 for value in credits))
    report["factor_credit_negative"] = int(sum(value < 0.0 for value in credits))
    report["n_validated_factors"] = len(validated)
    report["stage_edges"] = edges
    report["belief_factors"] = factors
    report["validated_factors"] = validated
    return report


def paired_calibration(steps, seeds, *, guard_training=False):
    """Gather fresh training feedback after the final refit and compare frozen scores."""
    system, bridge, calls, trained = _train("gated", guard_training=guard_training)
    planner = system.planner
    weight = planner.stage_bonus_weight
    initial = bridge.diagnostics()
    planner.stage_bonus_weight = 0.0
    if steps:
        system.collect_round(steps)
    bridge.guard_stage_return = True
    after = bridge.diagnostics()
    belief = bridge.belief
    rows = []
    for seed in seeds:
        for w, guard in ((0.0, True), (weight, False), (weight, True)):
            bridge.guard_stage_return = guard
            planner.stage_bonus_weight = w
            assert planner.score_policy.stage_bonus_weight == w
            before = calls.copy()
            changes = planner.stage_changes
            # train_factory adds the training seed offset to its input.
            result = system.evaluate(
                worlds=1, seed_base=(seed - TRAIN_SEED) * 10000, details=True,
            )
            assert bridge.belief is belief
            events = result["stage_events"]
            rows.append(dict(
                seed=seed * 10000, weight=w, guard=guard, frames=int(result["mean_steps"]),
                replans=sum(bool(e["hits"]) and not e["done"] for e in events),
                bonus_calls=calls[0] - before[0], positive=calls[1] - before[1],
                changes=planner.stage_changes - changes,
                trace=events,
            ))
            print({k: v for k, v in rows[-1].items() if k != "trace"}, flush=True)
    return dict(train_steps=trained, extra=steps, initial=initial, after=after, worlds=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("off", "gated", "verified", "active", "tiebreak", "veto"),
        default="gated",
    )
    parser.add_argument(
        "--paired-calibration", type=int, metavar="STEPS",
        help="compare stage weights 0 and 0.05 after extra training steps without a refit",
    )
    parser.add_argument(
        "--guard-training", action="store_true",
        help="apply the arrival-return gate during data collection as well",
    )
    parser.add_argument("--trace-actions", type=int, metavar="SEED",
                        help="trace first-action branches and committed hits during training")
    parser.add_argument("--trace-weight", type=float, default=0.05)
    parser.add_argument("--world-residual", action="store_true",
                        help="record transient online corrections with --trace-actions")
    parser.add_argument("--experience-tree", action="store_true",
                        help="save the incremental training tree alongside the trace")
    args = parser.parse_args()
    if args.experience_tree and args.trace_actions is None:
        parser.error("--experience-tree requires --trace-actions")
    if args.world_residual and args.trace_actions is None:
        parser.error("--world-residual requires --trace-actions")
    if args.trace_actions is not None:
        if args.mode == "off" or args.paired_calibration is not None:
            parser.error("action traces require stage training without paired calibration")
        paths, replay = [], []
        system, _, _, _ = _train(args.mode, seed=args.trace_actions, stage_weight=args.trace_weight,
               action_sink=paths.append, replay_out=replay, guard_training=args.guard_training,
               world_residual=args.world_residual, experience_tree=args.experience_tree)
        report = dict(paths=paths, actions=[int(row.action) for row in replay])
        suffix = ""
        if args.world_residual:
            suffix = "_residual"
            report["errors"] = [
                dict(index=i, episode=row.episode, step=row.step, done=bool(row.signal.done),
                     raw=row.info["raw_prediction_error"], corrected=row.prediction_error)
                for i, row in enumerate(replay) if "raw_prediction_error" in row.info
            ]
        if args.experience_tree:
            suffix += "_tree"
        out = ROOT / "results" / f"stage_actions_{args.mode}_{args.trace_actions}_{args.trace_weight}{suffix}.json"
        out.parent.mkdir(exist_ok=True)
        if args.experience_tree:
            tree = system.experience_tree
            snapshot = out.with_suffix(".memory.json")
            tree.save(snapshot)
            report["tree"] = dict(path=snapshot.name, frames=len(tree.frames),
                                  passages=len(tree.passages), episodes=len(tree.episodes))
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(out)
        return
    if args.paired_calibration is not None:
        if args.mode != "gated" or args.paired_calibration < 0:
            parser.error("paired calibration requires gated mode and non-negative steps")
        report = paired_calibration(
            args.paired_calibration, SEEDS, guard_training=args.guard_training,
        )
        prefix = "stage_arrival_comparison" if args.guard_training else "stage_frozen_comparison"
        out = ROOT / "results" / ("%s_%d.json" % (prefix, args.paired_calibration))
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    system, bridge, calls, trained = _train(args.mode, guard_training=args.guard_training)
    before = system.planner.diagnostics()
    calls[:] = [0, 0, 0.0]
    evals = [play(system, seed * 10000) for seed in SEEDS]
    frames = [row["frames"] for row in evals]
    passes = [row["passes"] for row in evals]
    bridge_report = _summarize_bridge(bridge)
    planner_report = system.planner.diagnostics()
    for key in ("stage_decisions", "stage_changes", "tie_break_decisions",
                "tie_break_changes", "veto_decisions", "veto_changes"):
        planner_report[key] -= before[key]
    planner_report["stage_change_rate"] = (
        planner_report["stage_changes"] / max(planner_report["stage_decisions"], 1)
    )
    bonus = {
        "calls": int(calls[0]),
        "nonzero_calls": int(calls[1]),
        "nonzero_rate": float(calls[1]) / float(calls[0]) if calls[0] else 0.0,
        "sum": float(calls[2]),
        "mean_when_nonzero": (
            float(calls[2]) / float(calls[1]) if calls[1] else 0.0
        ),
    }
    report = {
        "mode": args.mode,
        "cap": CAP,
        "train_frames": int(trained),
        "eval": {
            "mean_frames": _mean(frames),
            "median_frames": float(np.median(frames)),
            "mean_passes": _mean(passes),
            "capped": int(sum(bool(row["alive"]) for row in evals)),
            "min_frames": int(min(frames)),
            "frames": frames,
            "passes": passes,
        },
        "adoption": {
            "bonus_calls": bonus["calls"],
            "bonus_nonzero_calls": bonus["nonzero_calls"],
            "bonus_nonzero_rate": bonus["nonzero_rate"],
            "stage_decisions": planner_report["stage_decisions"],
            "stage_changes": planner_report["stage_changes"],
            "stage_change_rate": planner_report["stage_change_rate"],
            "tie_break_changes": planner_report["tie_break_changes"],
            "veto_changes": planner_report["veto_changes"],
        },
        "planner": planner_report,
        "bridge": bridge_report,
        "bonus": bonus,
    }
    out = ROOT / "results" / ("stage_audit_%s.json" % args.mode)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {
        "mode": report["mode"],
        "mean_frames": report["eval"]["mean_frames"],
        "capped": report["eval"]["capped"],
        "stage_arrival_precision": (
            None if bridge_report is None
            else bridge_report["stage_arrival_precision"]
        ),
        "value_mae": None if bridge_report is None else bridge_report["value_mae"],
        "n_admitted": None if bridge_report is None else bridge_report["n_admitted"],
        "n_stage_edges": None if bridge_report is None else bridge_report["n_stage_edges"],
        "n_factors": None if bridge_report is None else bridge_report["n_factors"],
        "n_validated_factors": (
            None if bridge_report is None else bridge_report["n_validated_factors"]
        ),
        "settlements": None if bridge_report is None else bridge_report["settlements"],
        "bonus_nonzero_rate": bonus["nonzero_rate"],
        "stage_change_rate": planner_report["stage_change_rate"],
        "report": str(out),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
