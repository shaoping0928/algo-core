"""Read-only audit of the StageBridge functionality on Flappy.

Modes:
  off      -- no StageBridge
  gated    -- StageBridge with support/confidence/action-feasibility gates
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
from probes.architecture_flappy_compare import play, train_factory

CAP = 2000
FRAMES = 2000
ROUNDS = 4
SEEDS = (200, 201, 202, 203, 204)


def _mean(values):
    return float(np.mean(values)) if values else 0.0


def _train(mode):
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
            seed=0,
            replay_size=FRAMES,
        ),
        beam_width=64,
        stage_search=stage_on,
        stage_tie_break=(mode == "tiebreak"),
        stage_tie_margin=0.01,
        stage_veto=(mode == "veto"),
    )
    bridge = system.stage_bridge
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
        rows = system.collect_round(per_round)
        replay.extend(rows)
        if len(replay) > FRAMES:
            replay = replay[-FRAMES:]
        system.fit(replay)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("off", "gated", "active", "tiebreak", "veto"),
        default="gated",
    )
    args = parser.parse_args()

    system, bridge, calls, trained = _train(args.mode)
    evals = [play(system, seed * 10000) for seed in SEEDS]
    frames = [row["frames"] for row in evals]
    passes = [row["passes"] for row in evals]
    bridge_report = _summarize_bridge(bridge)
    planner_report = system.planner.diagnostics()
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
