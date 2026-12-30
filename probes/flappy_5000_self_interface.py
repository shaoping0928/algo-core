"""Flappy 5000-frame real-feedback test with the latest self-interface layer.

Uses the current `core.self_interface` implementation as the live layer on the
V2 host (`build_search_system` -> ``collect_round`` / ``fit``).  The 5000
training frames are all real Flappy environment steps whose actions are chosen
by the host policy/exploration and whose pain/dopamine labels are real
environment feedback.

The self-interface layer is active in ``live`` mode for internal control and
graph edits, runs ISA program triggers for passive prediction/attribute
outputs, fits the unified self model on the real stream, and records replay.

Run:
    python -B -m probes.flappy_5000_self_interface
"""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import time

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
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
import probes.architecture_flappy_compare as cmp

ROOT = Path(__file__).resolve().parents[1]
CAP = 2000
FRAMES = 5000
ROUNDS = 10
WORLDS = 5
EVAL_SEEDS = tuple(range(200, 200 + WORLDS))


def _prediction_program():
    return ProgramSpec(
        "predict_core0_persistence",
        inputs=(("value", ValueType("scalar")),),
        outputs=(("out", ValueType("scalar")),),
        instructions=(
            Instruction(
                "copy", (OperandRef.input("value"),), ("forecast",),
            ),
            Instruction(
                "emit_prediction",
                (OperandRef.temp("forecast"),),
                ("emitted",),
                {"target": "core:0", "source": "passive", "horizon": 1},
            ),
            Instruction(
                "copy", (OperandRef.temp("forecast"),), ("out",),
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


def _build_system():
    config = SystemConfig(
        rounds=ROUNDS,
        steps_per_round=FRAMES // ROUNDS,
        max_episode_steps=CAP,
        horizon=8,
        gamma=0.98,
        epsilon=0.25,
        epsilon_decay=0.65,
        min_epsilon=0.05,
        seed=0,
        replay_size=FRAMES,
    )
    system = build_search_system(
        cmp.train_factory,
        config,
        beam_width=64,
        self_interface=SelfInterfaceConfig(
            unified=UnifiedSelfConfig(
                hidden_dims=(32, 16), epochs=8, batch_size=64,
                seed=0, control_mode="live", control_warmup=64,
                control_margin=0.005,
            ),
            passive=PassiveAttributeConfig(),
            components=True,
            audit_capacity=256,
            attribute_capacity=128,
            residual_capacity=128,
            max_pending_predictions=64,
            internal_control=InternalControlConfig(
                mode="live",
                max_candidates=8,
                max_executions_per_step=1,
                max_step_cost=1.0,
                history_capacity=256,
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
            replay_capacity=512,
        ),
    )
    caps = system.self_interface.capabilities
    caps.register_program(
        self_monitor_program(
            "self:world.state_dim", name="monitor",
            attribute_key="world_state_dim", confidence=0.8,
        ),
        capability_id="monitor", authority="none",
    )
    caps.register_program(
        _prediction_program(), capability_id="predict", authority="none",
    )
    caps.register_program(
        _proposal_program(), capability_id="propose",
        authority="propose_only",
    )
    caps.register_program(
        _bind_program(), capability_id="binder",
        authority="propose_only",
    )
    return system


def _row_summary(rows):
    totals = Counter()
    frames = 0
    for row in rows:
        summary = row.info.get("self_interface")
        if summary is None:
            continue
        frames += 1
        for name in (
            "triggered", "failed", "issued_predictions",
            "committed_attributes", "control_receipts", "control_selected",
            "graph_receipts", "graph_applied",
        ):
            totals[name] += int(summary.get(name, 0) or 0)
        totals["settled"] += int(summary.get("settled", 0) or 0)
        totals["settled"] += len(row.info.get("self_interface_settled") or ())
    return {"frames_with_summary": frames, **dict(totals)}


def _status(system):
    interface = system.self_interface
    reports = interface.residuals.reports
    statuses = Counter(report.status for report in reports)
    errors = [
        float(report.error) for report in reports
        if report.status == "settled" and report.error is not None
    ]
    control_statuses = Counter(
        receipt.status for receipt in interface.control.receipts
    )
    graph_statuses = Counter(
        receipt.status for receipt in interface.edges.receipts
    )
    unified = getattr(system, "unified_self", None)
    unified_eval = unified.evaluate() if unified is not None else None
    return {
        "clock": int(interface.clock),
        "triggers": len(interface.triggers),
        "components": list(system.component_registry.components),
        "audit_entries": len(interface.audit),
        "attributes": len(interface.attributes),
        "residual_reports": len(reports),
        "residual_statuses": dict(statuses),
        "valid_predictions": len(errors),
        "mean_residual_error": (
            float(np.mean(errors)) if errors else 0.0
        ),
        "control_receipts": len(interface.control.receipts),
        "control_statuses": dict(control_statuses),
        "graph_receipts": len(interface.edges.receipts),
        "graph_statuses": dict(graph_statuses),
        "graph_overlay_edges": len(interface.edges),
        "host_edge_bank_edges": len(system.edge_bank.edges),
        "host_edge_bank_blocked": int(system.edge_bank.summary()["blocked"]),
        "replay_entries": len(interface.replay),
        "replay_capacity": interface.replay.capacity,
        "unified": None if unified_eval is None else {
            "ready": bool(unified.ready()),
            "samples": len(unified.replay),
            "count": int(unified_eval.get("count", 0)),
            "state_mae": float(unified_eval.get("state_mae", 0.0)),
            "state_baseline_mae": float(
                unified_eval.get("state_baseline_mae", 0.0)
            ),
            "input_mae": float(unified_eval.get("input_mae", 0.0)),
            "input_baseline_mae": float(
                unified_eval.get("input_baseline_mae", 0.0)
            ),
        },
    }


def play_eval(system, seed):
    return cmp.play(system, seed * 10000)


def main():
    started = time.perf_counter()
    system = _build_system()
    replay = []
    rows_all = []
    round_reports = []
    for round_index in range(ROUNDS):
        if round_index > 0:
            system.behavior.epsilon = max(
                system.config.min_epsilon,
                system.config.epsilon
                * (system.config.epsilon_decay ** round_index),
            )
        rows = system.collect_round(FRAMES // ROUNDS)
        rows_all.extend(rows)
        replay.extend(rows)
        if len(replay) > FRAMES:
            replay = replay[-FRAMES:]
        system.fit(replay)
        round_reports.append({
            "round": round_index + 1,
            "frames": len(rows),
            "row_summary": _row_summary(rows),
            "value_residual": float(system._value_residual(replay)),
            "elapsed": round(time.perf_counter() - started, 2),
        })
        print(
            "round=%d frames=%d elapsed=%.1f" % (
                round_index + 1, len(rows), round_reports[-1]["elapsed"],
            ),
            flush=True,
        )

    evals = [play_eval(system, seed) for seed in EVAL_SEEDS]
    frames = [int(row["frames"]) for row in evals]
    passes = [int(row["passes"]) for row in evals]
    # Also run the latest evaluation shadow diagnostics on held-out seeds.
    system.env_factory = lambda seed: connect_world(cmp.LegacyWorld(int(seed)))
    shadow_metrics = system.evaluate(
        worlds=3, seed_base=3_000_000, details=True,
    )
    report = {
        "source": "core.self_interface live layer on core.arch host",
        "protocol": {
            "task": "Flappy",
            "lag": 3,
            "cap": CAP,
            "train_frames": int(sum(len(r) for r in [rows_all])),
            "rounds": ROUNDS,
            "frames_per_round": FRAMES // ROUNDS,
            "training_seed": 0,
            "eval_seeds": list(EVAL_SEEDS),
            "self_interface": {
                "unified_control_mode": "live",
                "internal_control_mode": "live",
                "components": True,
                "passive_attributes": True,
                "program_triggers": [
                    "monitor", "predict", "propose", "binder",
                ],
                "replay_capacity": 512,
            },
        },
        "rounds": round_reports,
        "training_row_summary": _row_summary(rows_all),
        "status": _status(system),
        "eval": [
            {
                "env_seed": int(row["env_seed"]),
                "frames": int(row["frames"]),
                "passes": int(row["passes"]),
                "flap_rate": float(row["flap_rate"]),
                "alive": bool(row["alive"]),
            }
            for row in evals
        ],
        "eval_summary": {
            "worlds": WORLDS,
            "mean_frames": float(np.mean(frames)),
            "median_frames": float(np.median(frames)),
            "mean_passes": float(np.mean(passes)),
            "capped": int(sum(value >= CAP for value in frames)),
            "deaths": int(sum(value < CAP for value in frames)),
        },
        "shadow_eval_details": {
            "worlds": 3,
            "seed_base": 3_000_000,
            "mean_steps": float(shadow_metrics["mean_steps"]),
            "mean_net_return": float(shadow_metrics["mean_net_return"]),
            "pain_rate": float(shadow_metrics["pain_rate"]),
            "self_interface": shadow_metrics.get("self_interface"),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    path = Path("results/self_interface/flappy_5000_live.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "eval_summary": report["eval_summary"],
        "training_row_summary": report["training_row_summary"],
        "status": report["status"],
        "shadow_eval_details": report["shadow_eval_details"],
        "report": str(path),
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
