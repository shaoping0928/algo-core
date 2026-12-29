"""Paired off / shadow / live comparison for unified self-操作选择.

All three arms start from the same pickled host snapshot after a shared warmup.
The task-result metric is the StageRecall audit on the stream (correct next
observation prediction); internal cost is the number of committed internal
decisions/controls.  No task id or task-specific branch is passed to the model.

Usage:
    python -B -m probes.unified_self_control_probe
    python -B -m probes.unified_self_control_probe --warmup 300 --steps 600
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import sys

from core.arch import UnifiedSelfConfig
from probes.internal_state_transition_probe import build_host, warm_source


def _summarize(rows, arm):
    actions = Counter()
    controls = Counter()
    audit_correct = audit_baseline = audit_count = 0
    audit_loss = 0.0
    for row in rows:
        record = row.info.get("internal_decision")
        if record is not None:
            actions[record["action"]] += 1
            control = record.get("unified_control")
            if control is not None:
                controls[control["selected"]] += 1
        audit = row.info.get("stage_recall_audit")
        if not audit or audit.get("skipped"):
            continue
        audit_count += 1
        audit_correct += int(bool(audit.get("correct")))
        audit_baseline += int(bool(audit.get("baseline_hit")))
        audit_loss += float(audit.get("prediction_loss") or 0.0)
    rules = arm.planner.stage_recall.rules
    verified = sum(bool(rules.verified(path, rules.evidence)) for path in rules.evidence)
    return {
        "rows": len(rows),
        "internal_actions": dict(actions),
        "internal_decisions": int(sum(actions.values())),
        "unified_controls": dict(controls),
        "unified_controls_count": int(sum(controls.values())),
        "stage_recall_audits": int(audit_count),
        "stage_recall_correct": int(audit_correct),
        "stage_recall_baseline_hit": int(audit_baseline),
        "stage_recall_correct_rate": (
            audit_correct / audit_count if audit_count else 0.0
        ),
        "stage_recall_loss_sum": float(audit_loss),
        "evidence": int(len(rules.evidence)),
        "verified": int(verified),
    }


def run(warmup: int = 300, steps: int = 600, epochs: int = 80,
        rollback_steps: int = 120, seed: int = 0) -> dict:
    config = UnifiedSelfConfig(
        hidden_dims=(48, 24), epochs=int(epochs), batch_size=64, seed=int(seed),
        control_mode="off", control_warmup=min(100, max(1, int(warmup))),
        control_margin=0.005,
    )
    source = warm_source()
    host = build_host(source, mode="live", unified_self=config)
    host.collect_round(int(warmup))
    host.unified_self.fit()
    if not host.unified_self.ready():
        raise RuntimeError("unified model is not ready after warmup")
    snapshot = pickle.dumps(host)
    arms = {}
    for mode in ("off", "shadow", "live"):
        arm = pickle.loads(snapshot)
        arm.unified_self.set_control_mode(mode)
        rows = arm.collect_round(int(steps))
        summary = _summarize(rows, arm)
        if mode == "live":
            # Roll back authority on the same continuing host: later decisions
            # must not receive unified_control metadata or override authority.
            count_before = arm.unified_self.count
            arm.unified_self.set_control_mode("off")
            after = arm.collect_round(int(rollback_steps))
            rollback = _summarize(after, arm)
            summary["rollback"] = {
                "steps": int(rollback_steps),
                "unified_controls_count": rollback["unified_controls_count"],
                "internal_decisions": rollback["internal_decisions"],
                "model_observations_before": int(count_before),
                "mode": arm.unified_self.config.control_mode,
            }
        arms[mode] = summary
    return {
        "config": asdict(config),
        "warmup_steps": int(warmup),
        "test_steps": int(steps),
        "test_episode_steps": 3,
        "arms": arms,
        "delta_live_vs_off": {
            "correct_rate": (
                arms["live"]["stage_recall_correct_rate"]
                - arms["off"]["stage_recall_correct_rate"]
            ),
            "loss_sum": (
                arms["live"]["stage_recall_loss_sum"]
                - arms["off"]["stage_recall_loss_sum"]
            ),
            "internal_decisions": (
                arms["live"]["internal_decisions"]
                - arms["off"]["internal_decisions"]
            ),
        },
    }


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    def option(name, default):
        if name in args:
            return int(args[args.index(name) + 1])
        return default
    report = run(
        warmup=option("--warmup", 300),
        steps=option("--steps", 600),
        epochs=option("--epochs", 80),
        rollback_steps=option("--rollback-steps", 120),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    output = Path("results/unified_self/control_probe.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
