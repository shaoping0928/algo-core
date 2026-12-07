"""Paired multi-split check for linear vs quadratic value/risk heads."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import return_to_go, terminal_within
from core.arch.outcome_head import risk_report, value_report
from core.arch import OutcomeHead, OutcomeHeadConfig
from core.legacy.env.cartpole_env import DelayedCartPole
from probes.architecture_highlevel_transition import _collect_bridge
from probes.architecture_state_outcome_cross_task import _collect_env

HORIZONS = (1, 5, 10, 20)
N_SPLITS = 10


def _split(episodes, seed):
    unique = sorted({int(item) for item in episodes})
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    train_cut = int(0.6 * len(unique))
    test_cut = int(0.8 * len(unique))
    return set(unique[:train_cut]), set(unique[test_cut:])


def _run(name, states, feedback, terminal, episodes):
    reports = {"linear": [], "quadratic": []}
    for seed in range(N_SPLITS):
        train_eps, test_eps = _split(episodes, seed)
        train = np.isin(episodes, list(train_eps))
        test = np.isin(episodes, list(test_eps))
        for mode in ("linear", "quadratic"):
            head = OutcomeHead(OutcomeHeadConfig(
                gamma=0.99,
                risk_horizons=HORIZONS,
                logistic_steps=30,
                feature_mode=mode,
            )).fit(
                states[train], feedback[train], episodes[train],
                terminal[train],
            )
            value_target = return_to_go(
                feedback[test], episodes[test], gamma=0.99,
            )
            value = value_report(
                head.predict_value(states[test]), value_target,
            )
            risk = {}
            for horizon in HORIZONS:
                labels = terminal_within(
                    terminal[test], episodes[test], horizon,
                )
                if np.sum(labels) == 0:
                    continue
                risk[str(horizon)] = risk_report(
                    head.predict_risk(states[test], horizon), labels,
                )
            reports[mode].append({"value": value, "risk": risk})
    summary = {}
    for mode, rows in reports.items():
        values = np.asarray([row["value"]["nmse"] for row in rows])
        summary[mode] = {
            "value_nmse": float(np.mean(values)),
            "value_std": float(np.std(values)),
            "mean_baseline": float(np.mean([
                row["value"]["mean_baseline_nmse"] for row in rows
            ])),
            "risk": {},
        }
        for horizon in HORIZONS:
            key = str(horizon)
            aucs = [
                row["risk"][key]["auc"] for row in rows
                if key in row["risk"] and row["risk"][key]["auc"] is not None
            ]
            briers = [
                row["risk"][key]["brier"] for row in rows
                if key in row["risk"] and row["risk"][key]["brier"] is not None
            ]
            if not aucs:
                continue
            summary[mode]["risk"][key] = {
                "auc": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs)),
                "brier": float(np.mean(briers)) if briers else None,
            }
    print(
        "%s value lin=%.4f±%.4f quad=%.4f±%.4f mean=%.4f"
        % (
            name,
            summary["linear"]["value_nmse"], summary["linear"]["value_std"],
            summary["quadratic"]["value_nmse"],
            summary["quadratic"]["value_std"],
            summary["linear"]["mean_baseline"],
        ),
        flush=True,
    )
    for horizon in HORIZONS:
        key = str(horizon)
        if key not in summary["quadratic"]["risk"]:
            continue
        print(
            "  risk h=%s lin=%.3f±%.3f quad=%.3f±%.3f"
            % (
                horizon,
                summary["linear"]["risk"][key]["auc"],
                summary["linear"]["risk"][key]["auc_std"],
                summary["quadratic"]["risk"][key]["auc"],
                summary["quadratic"]["risk"][key]["auc_std"],
            ),
            flush=True,
        )
    return summary


def main():
    _bridge, replay = _collect_bridge(min_cut_gap=2)
    flappy_states = np.vstack([np.asarray(row.obs, dtype=float) for row in replay])
    flappy_feedback = np.asarray([float(row.signal.dopamine) for row in replay])
    flappy_terminal = np.asarray([
        1.0 if (bool(row.signal.done) or float(row.signal.pain) > 0.5) else 0.0
        for row in replay
    ])
    flappy_episodes = np.asarray([int(row.episode) for row in replay])

    cartpole = _collect_env(DelayedCartPole, 2, episodes=240, cap=80, lag=0)
    delayed = _collect_env(DelayedCartPole, 2, episodes=240, cap=80, lag=2)
    partial = _collect_env(
        DelayedCartPole, 2, episodes=240, cap=80, lag=0, partial=True,
    )

    report = {
        "flappy": _run(
            "flappy", flappy_states, flappy_feedback, flappy_terminal,
            flappy_episodes,
        ),
        "cartpole": _run(
            "cartpole", cartpole[0], cartpole[2], cartpole[3], cartpole[4],
        ),
        "delayed_cartpole": _run(
            "delayed_cartpole", delayed[0], delayed[2], delayed[3], delayed[4],
        ),
        "partial_cartpole": _run(
            "partial_cartpole", partial[0], partial[2], partial[3], partial[4],
        ),
    }
    out = ROOT / "results" / "outcome_multisplit.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
