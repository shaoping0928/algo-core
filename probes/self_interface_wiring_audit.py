"""Trace internal interventions and factual feedback on both self-interface hosts.

Run with python -m probes.self_interface_wiring_audit --workers 6.
All variants train fresh instances. No persisted model or evaluation state is reused.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from core.self_interface.intrinsics import SnapshotView
from core.self_interface.isa import MISSING
from core.self_interface.programs import passive_prediction_program
from core.self_interface.session import ProgramTrigger
from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from probes.flappy_5000_self_interface import _build_system
from probes.multitask_standalone_self_interface import EVAL_SEEDS, TASKS, TRAIN_FRAMES


def _diff(left, right):
    indices = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
    if len(left) != len(right):
        indices.extend(range(min(len(left), len(right)), max(len(left), len(right))))
    return {"count": len(indices), "first_index": indices[0] if indices else None}


def _standalone(job):
    seed, variant = job
    spec = TASKS["flappy"]
    runtime = SelfInterfaceRuntime(control_mode="off" if variant == "control_off" else "live")
    if variant == "no_triggers":
        runtime.interface.clear_triggers()
    controller = OnlineSelfController(
        obs_dim=spec["obs_dim"], action_space=spec["actions"], seed=seed, update_mode="online",
    )
    actions = []
    choose = controller.choose_action

    def trace(*args, **kwargs):
        action = choose(*args, **kwargs)
        actions.append(action)
        return action

    controller.choose_action = trace
    controller.train(spec["factory"](seed), runtime=runtime, seed=seed,
                     total_frames=TRAIN_FRAMES, max_episode_steps=spec["cap"])
    training = list(actions)
    actions.clear()
    ev = controller.evaluate(spec["factory"], seeds=EVAL_SEEDS, max_steps=spec["cap"])
    summary = runtime.summary()
    return {
        "seed": seed, "variant": variant, "train": training, "eval": actions,
        "worlds": ev["rows"], "mean_steps": ev["mean_steps"],
        **{key: summary[key] for key in ("triggered", "failures", "policy_ticks", "graph_overlay_edges")},
    }


def _standalone_audit(workers):
    jobs = [(seed, variant) for seed in range(3)
            for variant in ("live", "control_off", "no_triggers")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_standalone, jobs))
    baselines = {r["seed"]: r for r in rows if r["variant"] == "live"}
    for row in rows:
        for key in ("train", "eval", "worlds"):
            values = row[key]
            row[key + "_n"] = len(values)
            row[key + "_diff"] = _diff(baselines[row["seed"]][key], values)
    return [{k: v for k, v in r.items() if k not in ("train", "eval", "worlds")} for r in rows]


def _add_predictor_trigger(interface, name, action, source="passive", target="core:0"):
    program = passive_prediction_program(target, name=name, source=source, attribute_key=name)
    interface.capabilities.register_program(program, capability_id=name, authority="none")
    interface.register_trigger(ProgramTrigger(name, inputs={"action": action}))


def _host_audit():
    reference = None
    out = {}
    for remove in (None, "propose", "binder"):
        system = _build_system()
        interface = system.self_interface
        triggers = tuple(interface.triggers)
        interface.clear_triggers()
        for trigger in triggers:
            if trigger.capability_id != remove:
                interface.register_trigger(trigger)
        rows = system.collect_round(128)
        system.fit(rows)
        rows.extend(system.collect_round(64))
        actions = [int(row.action) for row in rows]
        if reference is None:
            reference = rows
        diff = _diff([int(r.action) for r in reference], actions)
        i = diff["first_index"]
        if i is not None and i < min(len(reference), len(rows)):
            diff.update(
                live_action=int(reference[i].action), other_action=actions[i],
                same_observation=np.array_equal(reference[i].obs, rows[i].obs),
                changed_inputs=sum(value != rows[i].info["input_values"].get(k)
                                   for k, value in reference[i].info["input_values"].items()),
            )
        record = {
            "action_diff": diff,
            "model_action_space": list(system.unified_self.internal_actions),
            "control_receipts": dict(Counter((r.qualified_action + "/" + r.status)
                                              for r in interface.control.receipts)),
            "has_bias": getattr(system.world, "residual_bias", None) is not None,
            "internal_labels": dict(Counter(r.internal_action for r in system.unified_self.replay)),
            "graph_edges": len(interface.edges),
            "recent_gains": dict(Counter(str(r.gain) for r in interface.residuals.reports)),
        }
        if remove is None:
            # Replace the persistence copy with an actual ISA 'predict' call after fitting.
            interface.clear_triggers()
            _add_predictor_trigger(interface, "forecast", MISSING)
            extra = system.collect_round(3)
            record["predict_service"] = {
                "fitted": bool(system.unified_self.fitted),
                "failures": sum(r.info["self_interface"]["failed"] for r in extra),
                "last_error": interface.audit.entries[-1].error,
            }
        out["without_" + remove if remove else "live"] = record
    return out


def _boundary_audit():
    interface = SelfInterfaceRuntime().interface
    interface.clear_triggers()
    _add_predictor_trigger(interface, "vector", MISSING)
    interface.begin_step(SnapshotView(core={"0": [0., 0.]}),
                         predictor=lambda *_a, **_k: {"core:0": [1., 2.]}, raise_errors=True)
    try:
        interface.residuals.pending[0].predicted[:] = [11., 12.]
    except (TypeError, ValueError):
        pass
    result, = interface.finish_step(SnapshotView(clock=1, version=1, core={"0": [11., 12.]}))
    interface = SelfInterfaceRuntime().interface
    interface.clear_triggers()
    error = None
    try:
        _add_predictor_trigger(interface, "valid", MISSING)
        _add_predictor_trigger(interface, "bad", MISSING, target="badref")
        interface.begin_step(SnapshotView(core={"0": 0.}),
                             predictor=lambda *_a, **_k: {"core:0": 1., "badref": 2.})
    except ValueError as exc:
        error = str(exc)
    return {
        "expected_frozen_error": 10., "actual_error": result.error,
        "invalid_reference_error": error, "attributes": len(interface.attributes),
        "pending": len(interface.residuals.pending),
    }


def _prediction_audit(order, actual_clock=1):
    interface = SelfInterfaceRuntime().interface
    interface.clear_triggers()
    for action in order:
        _add_predictor_trigger(interface, f"forecast{action}", action,
                               "formal" if action == 0 else "candidate")

    def predict(snapshot, action, **kwargs):
        return {"core:0": float(action)}

    issued = interface.begin_step(SnapshotView(core={"0": 0.5}), predictor=predict,
                                  raise_errors=True)
    # Only action 0 was executed. Its deterministic observation is 0.
    reports = interface.finish_step(SnapshotView(clock=actual_clock, version=actual_clock,
                                                 core={"0": 0.0}))
    return {
        "issued": issued.issued_predictions, "actual_action": 0,
        "reports": [dict(source=r.source, status=r.status, due=r.due_clock,
                         settled=r.settled_clock, gain=r.gain) for r in reports],
        "ema": interface.residuals.error_ema("core:0"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/self_interface/wiring_audit.json"))
    args = parser.parse_args()
    report = {
        "formal_only": _prediction_audit([0]),
        "formal_first": _prediction_audit([0, 1]),
        "candidate_first": _prediction_audit([1, 0]),
        "missed_clock": _prediction_audit([0], actual_clock=3),
        "boundaries": _boundary_audit(),
        "v2": _host_audit(),
        "standalone": _standalone_audit(args.workers),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(args.out)


if __name__ == "__main__":
    main()
