"""Compare forced stage factors selected by different learning criteria.

The base system is trained once with stage_bonus_weight=0 (learning only).
Then the same planner is evaluated with a fixed demand for:

  none     -- no active demand
  joint    -- max(survival_lift * action_gap) among positive-lift channels
  action   -- max action_gap
  learner  -- the factor the StageBridge actually selected

This tests whether the learning target is the problem, before changing the
core selector.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import SystemConfig, build_search_system
from core.arch.stage_bridge import ActiveStageDemand
from core.arch.stage_demand import (
    Composition,
    ScopedNode,
    StageLedger,
    StageLink,
)
from core.arch.stage_feedback import (
    FactorBelief,
    StageBelief,
    WiringBelief,
)
from core.arch.types import Signal
from probes.architecture_flappy_compare import play, train_factory
from probes.architecture_factor_causal_audit import _action_gap, _survival_lift

CAP = 2000
FRAMES = 2000
ROUNDS = 4
SEEDS = (200, 201, 202, 203, 204)


def _train_learner():
    per_round = max(1, FRAMES // ROUNDS)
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
        stage_search=True,
        stage_bonus_weight=0.0,
    )
    bridge = system.stage_bridge
    bridge.use_regime = False
    bridge.persist_validated_demand = False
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
    return system, bridge, replay


def _candidate_stats(bridge, rows, factor_id):
    lift, threshold, episodes = _survival_lift(bridge, rows, factor_id)
    gap, lag = _action_gap(bridge, rows, factor_id)
    shuffled, shuffled_lag = _action_gap(bridge, rows, factor_id, seed=12345)
    return {
        "factor_id": int(factor_id),
        "survival_lift": float(lift),
        "threshold": float(threshold),
        "episodes": int(episodes),
        "action_gap": float(gap),
        "action_lag": int(lag),
        "shuffled_gap": float(shuffled),
        "shuffled_lag": int(shuffled_lag),
        "joint_score": float(max(0.0, lift) * max(0.0, gap)),
    }


def _make_demand(bridge, stats, stage_value=2.0):
    factor_id = int(stats["factor_id"])
    stage_id = 10_000 + factor_id
    src_id = stage_id + 1
    nodes = tuple(
        ScopedNode(
            col, "ext_%d" % col, "instant",
            state_start=col, state_stop=col + 1,
        )
        for col in range(int(bridge._ext_dim))
    ) + (
        ScopedNode(stage_id, "chosen", "stage", key_signal="pass"),
        ScopedNode(src_id, "chosen_src", "stage", key_signal="cruise"),
    )
    ledger = StageLedger(
        nodes=nodes,
        compositions=(Composition(stage_id, (factor_id,), 10, 1.0),),
        links=(StageLink(src_id, stage_id, (factor_id,), 10, 1.0, 0.0),),
    )
    return ActiveStageDemand(
        stage_id=stage_id,
        stage_signal="regime_enter",
        factor_id=factor_id,
        threshold=float(stats["threshold"]),
        above=True,
        stage_value=float(stage_value),
        confidence=1.0,
        ledger=ledger,
    )


def _install(bridge, stats, stage_value=2.0):
    demand = _make_demand(bridge, stats, stage_value=stage_value)
    bridge.demand = demand
    bridge._default_demand = demand
    bridge._validated_demand = demand
    bridge.persist_validated_demand = True
    bridge.belief = WiringBelief(
        (StageBelief(demand.stage_id, float(stage_value), 3),),
        (FactorBelief(
            demand.stage_id, demand.factor_id, 3, 3, 3, 1.0,
        ),),
    )
    return demand


def _clear(bridge):
    bridge.demand = None
    bridge._default_demand = None
    bridge._validated_demand = None
    bridge.persist_validated_demand = False


def _evaluate(system, bridge, stats):
    _clear(bridge)
    if stats is not None:
        _install(bridge, stats)
    # Fixed-factor comparison: keep the injected belief/demand stable during
    # evaluation instead of letting online settlements re-select a factor.
    bridge.observe_step = lambda *args, **kwargs: None
    system.planner.stage_bonus_weight = 0.0 if stats is None else 0.05
    calls = [0, 0, 0.0]
    original_bonus = bridge.stage_bonus

    def counted(states):
        out = original_bonus(states)
        calls[0] += 1
        calls[1] += int(np.any(out > 0.0))
        calls[2] += float(np.sum(out))
        return out

    bridge.stage_bonus = counted
    decisions0 = system.planner.stage_decisions
    changes0 = system.planner.stage_changes
    evals = [play(system, seed * 10000) for seed in SEEDS]
    decisions = system.planner.stage_decisions - decisions0
    changes = system.planner.stage_changes - changes0
    bridge.stage_bonus = original_bonus
    return {
        "factor_id": None if stats is None else int(stats["factor_id"]),
        "mean_frames": float(np.mean([row["frames"] for row in evals])),
        "median_frames": float(np.median([row["frames"] for row in evals])),
        "mean_passes": float(np.mean([row["passes"] for row in evals])),
        "capped": int(sum(row["alive"] for row in evals)),
        "frames": [int(row["frames"]) for row in evals],
        "bonus_calls": int(calls[0]),
        "bonus_nonzero_calls": int(calls[1]),
        "bonus_nonzero_rate": (
            float(calls[1]) / float(calls[0]) if calls[0] else 0.0
        ),
        "bonus_sum": float(calls[2]),
        "stage_decisions": int(decisions),
        "stage_changes": int(changes),
        "stage_change_rate": (
            float(changes) / float(decisions) if decisions else 0.0
        ),
        "stats": stats,
    }


def main():
    system, bridge, replay = _train_learner()
    width = int(bridge._obs_dim)
    candidates = [
        _candidate_stats(bridge, replay, col) for col in range(width)
    ]
    learner_factor = (
        None if bridge.demand is None else int(bridge.demand.factor_id)
    )
    learner_stats = (
        None if learner_factor is None
        else _candidate_stats(bridge, replay, learner_factor)
    )
    positive = [item for item in candidates if item["survival_lift"] > 0.0]
    joint = max(positive, key=lambda item: item["joint_score"]) if positive else None
    action = max(candidates, key=lambda item: item["action_gap"])

    variants = {
        "none": None,
        "joint": joint,
        "action": action,
        "learner": learner_stats,
    }
    results = {}
    for name, stats in variants.items():
        results[name] = _evaluate(system, bridge, stats)
        print(
            "%s factor=%s mean=%.1f capped=%d frames=%s"
            % (
                name,
                results[name]["factor_id"],
                results[name]["mean_frames"],
                results[name]["capped"],
                results[name]["frames"],
            ),
            flush=True,
        )

    report = {
        "learner_factor": learner_factor,
        "candidates": candidates,
        "joint_choice": None if joint is None else joint["factor_id"],
        "action_choice": action["factor_id"],
        "results": results,
    }
    out = ROOT / "results" / "factor_choice_experiment.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
