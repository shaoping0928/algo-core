"""Actual task training smoke test with and without the self-interface layer.

This probe trains the normal V2 closed-loop search stack on real control tasks
(DelayedCartPole / Flappy / Pendulum).  The ``self_interface`` arm enables the
component protocol, passive attributes, unified self model, program triggers,
shadow internal control, graph edits and replay logging; the ``baseline`` arm
keeps all of those disabled.  Both arms use the same held-out evaluation seeds.

Usage:
    python -B -m probes.self_interface_task_training_probe --tasks cartpole
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from core.arch import (
    SystemConfig,
    build_search_system,
    connect_world,
    make_flappy_env,
)
from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.pendulum_env import DelayedPendulum
from core.self_interface import (
    InternalControlConfig,
    PassiveAttributeConfig,
    SelfInterfaceConfig,
    UnifiedSelfConfig,
)
from core.self_interface.isa import (
    Effect,
    Instruction,
    OperandRef,
    ProgramSpec,
    ValueType,
)
from core.self_interface.programs import self_monitor_program
from core.self_interface.session import ProgramTrigger

ROOT = Path(__file__).resolve().parents[1]

RECIPES = {
    "cartpole": {
        "cap": 500,
        "value_target": "td",
        "value_aggregation": "terminal",
        "decision_noise": 0.3,
        "curiosity_weight": 0.0,
    },
    "flappy": {
        "cap": 2000,
        "value_target": "td",
        "value_aggregation": "terminal",
        "decision_noise": 0.0,
        "curiosity_weight": 0.0,
    },
    "pendulum": {
        "cap": 400,
        "value_target": "td",
        "value_aggregation": "blend",
        "decision_noise": 0.0,
        "curiosity_weight": 0.0,
    },
}


def _env_factory(task, cap):
    if task == "cartpole":
        return lambda seed: connect_world(
            DelayedCartPole(seed=int(seed), lag=0, cap=cap),
            action_space=(0, 1), lag=0,
        )
    if task == "flappy":
        return make_flappy_env(max_t=cap, lag=3)
    if task == "pendulum":
        return lambda seed: connect_world(
            DelayedPendulum(seed=int(seed), lag=0, cap=cap),
            action_space=(0, 1, 2), lag=0,
        )
    raise ValueError(f"unknown task: {task!r}")


def _prediction_program():
    return ProgramSpec(
        "predict_core0_persistence",
        inputs=(("value", ValueType("scalar")),),
        outputs=(("out", ValueType("scalar")),),
        instructions=(
            Instruction(
                "copy",
                (OperandRef.input("value"),),
                ("forecast",),
            ),
            Instruction(
                "emit_prediction",
                (OperandRef.temp("forecast"),),
                ("emitted",),
                {"target": "core:0", "source": "passive", "horizon": 1},
            ),
            Instruction(
                "copy",
                (OperandRef.temp("forecast"),),
                ("out",),
            ),
        ),
        output_map={"out": OperandRef.temp("out")},
        max_effect=Effect.EMIT,
        max_fuel=8,
    )


def _proposal_program():
    return ProgramSpec(
        "propose_world_reset_bias",
        inputs=(("score", ValueType("scalar")),),
        outputs=(("ok", ValueType("scalar")),),
        instructions=(
            Instruction(
                "propose_operation",
                (OperandRef.input("score"),),
                ("ok",),
                {"component": "world", "operation": "reset_bias", "params": {}},
            ),
        ),
        output_map={"ok": OperandRef.temp("ok")},
        max_effect=Effect.PROPOSE,
        max_fuel=4,
    )


def _bind_program():
    return ProgramSpec(
        "bind_probe_association",
        inputs=(("weight", ValueType("scalar")),),
        outputs=(("ok", ValueType("scalar")),),
        instructions=(
            Instruction(
                "bind_edge",
                (
                    OperandRef.key("0"),
                    OperandRef.key("1"),
                    OperandRef.key("association"),
                    OperandRef.input("weight"),
                ),
                ("ok",),
            ),
        ),
        output_map={"ok": OperandRef.temp("ok")},
        max_effect=Effect.PROPOSE,
        max_fuel=4,
    )


def _self_interface_config(seed, unified_epochs):
    return SelfInterfaceConfig(
        unified=UnifiedSelfConfig(
            hidden_dims=(32, 16), epochs=int(unified_epochs),
            batch_size=64, seed=int(seed), control_mode="off",
            control_warmup=64, control_margin=0.005,
        ),
        passive=PassiveAttributeConfig(),
        components=True,
        audit_capacity=128,
        attribute_capacity=64,
        residual_capacity=64,
        max_pending_predictions=32,
        internal_control=InternalControlConfig(
            mode="shadow",
            max_candidates=8,
            max_executions_per_step=1,
            max_step_cost=1.0,
            history_capacity=64,
        ),
        program_triggers=(
            ProgramTrigger("monitor"),
            ProgramTrigger("predict", input_refs={"value": "core:0"}),
            ProgramTrigger("propose", inputs={"score": 1.0}),
            ProgramTrigger("binder", inputs={"weight": 0.25}),
        ),
        edge_capacity=64,
        edge_receipt_capacity=64,
        max_graph_edits_per_step=2,
        replay_capacity=1024,
    )


def _register_programs(system):
    capabilities = system.self_interface.capabilities
    capabilities.register_program(
        self_monitor_program(
            "self:world.state_dim", name="monitor",
            attribute_key="world_state_dim", confidence=0.8,
        ),
        capability_id="monitor",
        authority="none",
    )
    capabilities.register_program(
        _prediction_program(), capability_id="predict", authority="none",
    )
    capabilities.register_program(
        _proposal_program(), capability_id="propose",
        authority="propose_only",
    )
    capabilities.register_program(
        _bind_program(), capability_id="binder",
        authority="propose_only",
    )


def _build_system(task, seed, *, with_self_interface, rounds, frames,
                  unified_epochs, replay_size=0):
    recipe = RECIPES[task]
    cap = int(recipe["cap"])
    replay_capacity = (
        int(replay_size) if int(replay_size) > 0
        else max(2000, int(rounds) * int(frames))
    )
    config = SystemConfig(
        rounds=int(rounds),
        steps_per_round=max(1, int(frames) // max(int(rounds), 1)),
        max_episode_steps=cap,
        horizon=12,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        max_history=4,
        replay_size=replay_capacity,
        seed=int(seed),
        curiosity_weight=float(recipe["curiosity_weight"]),
        decision_noise=float(recipe["decision_noise"]),
    )
    kwargs = dict(
        beam_width=64, step_stride=2, ridge=1e-6,
        drop_terminal=True, robust_mad=8.0,
        pain_horizon=1, pain_gamma=0.99, precursor_weight=0.0,
        value_weight=0.01, risk_weight=100.0, sum_pain_weight=0.5,
        n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150.0,
        risk_target="horizon", td_iters=0, td_damping=1.0,
        risk_model="forest", risk_combine="gated",
        risk_forest_threshold=0.8,
        value_target=recipe["value_target"],
        value_td_truncated="bootstrap",
        value_aggregation=recipe["value_aggregation"],
        value_blend=0.25,
    )
    if with_self_interface:
        kwargs["self_interface"] = _self_interface_config(
            seed, unified_epochs,
        )
    system = build_search_system(
        _env_factory(task, cap), config, **kwargs,
    )
    if with_self_interface:
        _register_programs(system)
    return system


def _metrics(report):
    return {
        "mean_steps": float(report["mean_steps"]),
        "pain_rate": float(report["pain_rate"]),
        "timeout_rate": float(report["timeout_rate"]),
        "success_rate": float(report["success_rate"]),
        "mean_return": float(report["mean_return"]),
        "mean_net_return": float(report["mean_net_return"]),
    }


def _data_summary(rows):
    actions = Counter(int(row.action) for row in rows)
    return {
        "frames": len(rows),
        "episodes": len({int(row.episode) for row in rows}),
        "actions": {str(key): int(value) for key, value in sorted(actions.items())},
        "dopamine_sum": float(sum(float(row.signal.dopamine) for row in rows)),
        "pain_frames": int(sum(float(row.signal.pain) > 0.5 for row in rows)),
        "terminal_frames": int(sum(bool(row.signal.done) for row in rows)),
    }


def _row_summary(rows):
    totals = Counter()
    frames_with_summary = 0
    for row in rows:
        summary = row.info.get("self_interface")
        if summary is None:
            continue
        frames_with_summary += 1
        for name in (
            "triggered", "failed", "issued_predictions",
            "committed_attributes", "control_receipts", "control_selected",
            "graph_receipts", "graph_applied",
        ):
            totals[name] += int(summary.get(name, 0) or 0)
        # Predictions issued at begin_step settle in finish_step and are
        # reported separately on the transition info.
        totals["settled"] += int(summary.get("settled", 0) or 0)
        totals["settled"] += len(row.info.get("self_interface_settled") or ())
    return {"frames_with_summary": frames_with_summary, **dict(totals)}


def _self_interface_status(system):
    interface = system.self_interface
    reports = interface.residuals.reports
    statuses = Counter(report.status for report in reports)
    errors = [
        float(report.error) for report in reports
        if report.status == "settled" and report.error is not None
    ]
    gains = [
        float(report.gain) for report in reports
        if report.status == "settled" and report.gain is not None
    ]
    control_statuses = Counter(
        receipt.status for receipt in interface.control.receipts
    )
    graph_statuses = Counter(
        receipt.status for receipt in interface.edges.receipts
    )
    unified = getattr(system, "unified_self", None)
    unified_summary = None
    if unified is not None:
        evaluation = unified.evaluate()
        unified_summary = {
            "ready": bool(unified.ready()),
            "samples": len(unified.replay),
            "count": int(evaluation.get("count", 0)),
            "fitted": bool(evaluation.get("fitted", False)),
            "state_mae": float(evaluation.get("state_mae", 0.0)),
            "state_baseline_mae": float(
                evaluation.get("state_baseline_mae", 0.0)
            ),
            "input_mae": float(evaluation.get("input_mae", 0.0)),
            "input_baseline_mae": float(
                evaluation.get("input_baseline_mae", 0.0)
            ),
        }
    return {
        "clock": int(interface.clock),
        "triggers": len(interface.triggers),
        "components": (
            list(system.component_registry.components)
            if system.component_registry is not None else []
        ),
        "audit_entries": len(interface.audit),
        "attributes": len(interface.attributes),
        "residual_reports": len(reports),
        "residual_statuses": dict(statuses),
        "valid_predictions": len(errors),
        "mean_residual_error": (
            float(np.mean(errors)) if errors else 0.0
        ),
        "mean_residual_gain": (
            float(np.mean(gains)) if gains else 0.0
        ),
        "control_receipts": len(interface.control.receipts),
        "control_statuses": dict(control_statuses),
        "graph_receipts": len(interface.edges.receipts),
        "graph_statuses": dict(graph_statuses),
        "graph_overlay_edges": len(interface.edges),
        "replay_entries": len(interface.replay),
        "replay_capacity": interface.replay.capacity,
        "unified": unified_summary,
    }


def run_arm(task, seed, *, with_self_interface, args):
    started = time.perf_counter()
    system = _build_system(
        task, seed, with_self_interface=with_self_interface,
        rounds=args.rounds, frames=args.frames_per_round,
        unified_epochs=args.unified_epochs,
        replay_size=args.replay_size,
    )
    eval_seed_base = 2_000_000 + int(seed) * 1000
    initial = system.evaluate(
        worlds=args.worlds, seed_base=eval_seed_base,
    )
    replay = []
    history = []
    all_rows = []
    for round_index in range(int(args.rounds)):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon
                * (system.config.epsilon_decay ** round_index),
            )
        system.begin_training_round()
        rows = system.collect_round(int(args.frames_per_round))
        all_rows.extend(rows)
        replay.extend(rows)
        replay = replay[-system.config.replay_size:]
        system.fit(replay)
        validation = system.evaluate(
            worlds=args.worlds, seed_base=eval_seed_base,
        )
        entry = {
            "round": round_index + 1,
            "collected": len(rows),
            "value_residual": (
                float(system._value_residual(replay))
                if replay else 0.0
            ),
            **_metrics(validation),
        }
        if with_self_interface:
            entry["row_summary"] = _row_summary(rows)
        history.append(entry)
        print(
            "  %s seed=%d arm=%s round=%d steps=%.1f pain=%.2f"
            % (
                task, seed,
                "self_interface" if with_self_interface else "baseline",
                round_index + 1, validation["mean_steps"],
                validation["pain_rate"],
            ),
            flush=True,
        )
    final_details = system.evaluate(
        worlds=args.worlds, seed_base=eval_seed_base,
        details=bool(with_self_interface),
    )
    result = {
        "task": task,
        "seed": int(seed),
        "arm": "self_interface" if with_self_interface else "baseline",
        "initial": _metrics(initial),
        "training_data": _data_summary(all_rows),
        "rounds": history,
        "final": _metrics(final_details),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    if with_self_interface:
        result["row_summary"] = _row_summary(all_rows)
        result["self_interface"] = _self_interface_status(system)
        result["final_shadow_diagnostics"] = final_details.get(
            "self_interface",
        )
    return result


def run_task(task, seed, args):
    arms = {}
    for arm in args.arms:
        with_self_interface = arm == "self_interface"
        arms[arm] = run_arm(
            task, seed, with_self_interface=with_self_interface, args=args,
        )
    summary = {}
    for arm, result in arms.items():
        initial = result["initial"]
        final = result["final"]
        summary[arm] = {
            "initial_mean_steps": initial["mean_steps"],
            "final_mean_steps": final["mean_steps"],
            "gain_steps": final["mean_steps"] - initial["mean_steps"],
            "final_pain_rate": final["pain_rate"],
            "final_success_rate": final["success_rate"],
            "final_mean_net_return": final["mean_net_return"],
            "final_timeout_rate": final["timeout_rate"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
    return {
        "task": task,
        "seed": int(seed),
        "arms": arms,
        "summary": summary,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="cartpole")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--arms", default="baseline,self_interface")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--frames-per-round", type=int, default=500)
    parser.add_argument("--replay-size", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--unified-epochs", type=int, default=8)
    parser.add_argument(
        "--out",
        default="results/self_interface/task_training.json",
    )
    args = parser.parse_args(argv)
    args.arms = [
        item.strip() for item in args.arms.split(",") if item.strip()
    ]
    for arm in args.arms:
        if arm not in ("baseline", "self_interface"):
            raise ValueError(f"unknown arm: {arm!r}")
    tasks = [
        item.strip() for item in args.tasks.split(",") if item.strip()
    ]
    seeds = [
        int(item) for item in args.seeds.split(",") if item.strip()
    ]
    results = [
        run_task(task, seed, args) for task in tasks for seed in seeds
    ]
    report = {
        "config": {
            "tasks": tasks,
            "seeds": seeds,
            "arms": args.arms,
            "rounds": int(args.rounds),
            "frames_per_round": int(args.frames_per_round),
            "worlds": int(args.worlds),
            "unified_epochs": int(args.unified_epochs),
        },
        "results": results,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "summary": [
            {
                "task": item["task"],
                "seed": item["seed"],
                "arms": item["summary"],
            }
            for item in results
        ],
        "report": str(path),
    }, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
