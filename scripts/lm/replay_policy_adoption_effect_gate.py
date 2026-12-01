"""Re-evaluate a saved paired report with the effect-aware adoption gate."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "planning"))
sys.path.insert(0, str(ROOT / "core" / "memory"))

from policy_adoption import PolicyAdoptionGate


def rows(report, phase, offset, label):
    return np.asarray(report[phase][offset]["blocks"][label], dtype=np.float64)


def aggregate_nll(blocks):
    data = np.asarray(blocks, dtype=np.float64)
    return float(data[:, 1].sum() / data[:, 0].sum())


def aggregate_top8(blocks):
    data = np.asarray(blocks, dtype=np.float64)
    return float(data[:, 2].sum() / data[:, 0].sum())


def finite_or_none(value):
    return value if math.isfinite(value) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-trials", type=int, default=16)
    parser.add_argument("--effect-z", type=float, default=1.96)
    args = parser.parse_args()
    if args.min_trials < 2:
        parser.error("--min-trials must be at least two")
    if args.out.exists():
        parser.error("Choose a fresh output path")

    source = json.loads(args.source.read_text(encoding="utf-8"))
    calibration = source["calibration"]
    thresholds = tuple(float(key) for key in source["decisions"])
    first_offset = str(min(int(key) for key in calibration))
    baseline = rows(source, "calibration", first_offset, "base")
    proposal = rows(source, "calibration", first_offset, "history")
    if len(baseline) < args.min_trials or len(proposal) < args.min_trials:
        parser.error("The first calibration window is shorter than the fixed decision budget")

    gates = {
        threshold: PolicyAdoptionGate(
            meta_lcb=threshold,
            min_trials=args.min_trials,
            utility_lcb_z=args.effect_z,
        )
        for threshold in thresholds
    }
    trace = []
    selected_blocks = {threshold: [] for threshold in thresholds}
    for index, (base_row, proposal_row) in enumerate(zip(baseline, proposal)):
        for threshold, gate in gates.items():
            selected_blocks[threshold].append(proposal_row if gate.adopted else base_row)
            if gate.finalized_after is None:
                base_utility = -base_row[1] / base_row[0]
                proposal_utility = -proposal_row[1] / proposal_row[0]
                gate.observe(base_utility, proposal_utility)
        trace.append({
            "block": index,
            "active_before_feedback": {
                str(threshold): "history" if gate.adopted else "base"
                for threshold, gate in gates.items()
            },
            "evidence": {
                str(threshold): {
                    "win_lcb": gate.lcb,
                    "mean_utility_gain": gate.mean_gain,
                    "mean_utility_gain_lcb": finite_or_none(gate.mean_gain_lcb),
                    "finalized": gate.finalized_after is not None,
                }
                for threshold, gate in gates.items()
            },
        })

    decisions = {}
    for threshold, gate in gates.items():
        decisions[str(threshold)] = {
            "selected": "history" if gate.adopted else "base",
            "decision_after_blocks": gate.finalized_after,
            "wins": gate.wins,
            "trials": gate.trials,
            "win_probability_lcb": gate.lcb,
            "mean_utility_gain": gate.mean_gain,
            "mean_utility_gain_lcb": gate.mean_gain_lcb,
            "calibration_replay_nll": aggregate_nll(selected_blocks[threshold]),
            "calibration_replay_top8": aggregate_top8(selected_blocks[threshold]),
        }

    confirmation = {}
    for offset in source["confirmation"]:
        base = rows(source, "confirmation", offset, "base")
        history = rows(source, "confirmation", offset, "history")
        confirmation[offset] = {
            "base_nll": aggregate_nll(base),
            "history_nll": aggregate_nll(history),
            "base_top8": aggregate_top8(base),
            "history_top8": aggregate_top8(history),
            "selected": {
                threshold: {
                    "policy": choice["selected"],
                    "nll": aggregate_nll(history if choice["selected"] == "history" else base),
                    "top8": aggregate_top8(history if choice["selected"] == "history" else base),
                }
                for threshold, choice in decisions.items()
            },
        }

    result = {
        "source": str(args.source),
        "utility": "negative mean next-token NLL per block",
        "calibration_decision_window": [int(first_offset), int(first_offset) + args.min_trials * source["block_width"]],
        "minimum_trials": args.min_trials,
        "win_probability_lcb_z": source["wilson_z"],
        "mean_utility_lcb_z": args.effect_z,
        "minimum_mean_utility_gain": 0.0,
        "decisions": decisions,
        "confirmation": confirmation,
        "calibration_trace": trace,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".part")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.out)
    print(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    main()
