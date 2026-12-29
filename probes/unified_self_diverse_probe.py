"""Compare unified self-control on a small diverse task family.

Each task is a bounded observation stream with its own temporal structure.  The
same host, retention configuration, warm-start policy and unified model are
used everywhere; only the environment's observation dynamics differ.  Tasks
with predictable temporal structure should produce verified pointer rules;
random, monotone and action-driven streams exercise abstention / rejection.

Usage:
    python -B -m probes.unified_self_diverse_probe
    python -B -m probes.unified_self_diverse_probe --warmup 140 --steps 900
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from core.arch import (
    DiscoveryConfig,
    InternalControlConfig,
    PointerSearchConfig,
    RetentionConfig,
    SearchMonitorConfig,
    Signal,
    StageRecallConfig,
    SystemConfig,
    UnifiedSelfConfig,
    build_search_system,
)
from probes.internal_state_transition_probe import warm_source
from tests.test_arch_action_contrast import make_bridge


def _fixed_demand(target, current_stage, *, observation=None):
    return target


class _Task:
    obs_dim = 1
    action_space = (0, 1)
    episode_steps = 6

    def __init__(self, seed):
        self.seed = int(seed)
        self.reset()

    def observe(self):
        return np.asarray([self.value()], dtype=float)

    def step(self, action):
        self.t += 1
        done = self.t >= self.episode_steps
        return self.observe(), Signal(), done


class Alternating(_Task):
    def reset(self):
        self.t = 0
        return self.observe()

    def value(self):
        return float(self.t % 2)


class Period3(_Task):
    def reset(self):
        self.t = 0
        return self.observe()

    def value(self):
        return float(self.t % 3)


class Period4(_Task):
    def reset(self):
        self.t = 0
        return self.observe()

    def value(self):
        return float(self.t % 4)


class TwoChannel(_Task):
    obs_dim = 2

    def reset(self):
        self.t = 0
        return self.observe()

    def observe(self):
        previous = (self.t - 1) % 3 if self.t else 0
        return np.asarray([float(self.t % 3), float(previous)], dtype=float)


class RandomBits(_Task):
    def reset(self):
        self.t = 0
        self.rng = np.random.RandomState(self.seed)
        self.current = float(self.rng.randint(2))
        return self.observe()

    def value(self):
        return self.current

    def step(self, action):
        self.t += 1
        self.current = float(self.rng.randint(2))
        done = self.t >= self.episode_steps
        return self.observe(), Signal(), done


class Ramp(_Task):
    def reset(self):
        self.t = 0
        return self.observe()

    def value(self):
        return float(self.t) / 3.0


class DelayedBit(_Task):
    """A two-frame block square wave, inviting multi-hop pointer chains."""

    def reset(self):
        self.t = 0
        return self.observe()

    def value(self):
        return float((self.t // 2) % 2)


TASKS = {
    "alternating": Alternating,
    "period3": Period3,
    "period4": Period4,
    "two_channel": TwoChannel,
    "delayed_bit": DelayedBit,
    "random_bits": RandomBits,
    "ramp": Ramp,
}


def _build(task_factory, unified_config, source, *, min_confirmations=180,
           rules_capacity=4):
    config = SystemConfig(
        max_episode_steps=6, horizon=1, stage_search=True,
        epsilon=0.0, monitor_operations=True,
    )
    search = PointerSearchConfig(
        min_confirmations=int(min_confirmations),
        discovery=DiscoveryConfig(
            control=InternalControlConfig(),
            retention=RetentionConfig(mode="live", horizon=8, defer=True),
        ),
    )
    system = build_search_system(
        task_factory, config,
        stage_recall=StageRecallConfig(rules=int(rules_capacity), search=search),
        search_monitor=SearchMonitorConfig(reflection=True),
        node_circuit_gpu=False, n_trees=3, ensemble_rounds=1,
        unified_self=unified_config,
    )
    system.planner.stage_recall.rules.reuse_retention_policy(source)
    system.fit(system.collect_round(24))
    system.world.weights.fill(0.0)
    system.stage_bridge.plan_stage = partial(_fixed_demand, make_bridge().demand)
    return system


def _rule_summary(path, stats, rules):
    formula = path.formula
    return {
        "path": repr(path),
        "query_offset": int(path.query_offset),
        "offsets": [int(value) for value in path.offsets],
        "guards": [list(guard) for guard in path.guards],
        "formula": repr(formula) if formula is not None else None,
        "hits": int(stats.hits),
        "misses": int(stats.misses),
        "improvement": float(stats.improvement),
        "bits": float(stats.bits),
        "verified": bool(rules.verified(path)),
    }


def _summarize(rows, arm):
    actions = Counter()
    proposals = Counter()
    controls = []
    control_counts = Counter()
    audit_correct = audit_baseline = audit_count = 0
    audit_loss = 0.0
    record_actions = []
    for row in rows:
        record = row.info.get("internal_decision")
        if record is not None:
            actions[record["action"]] += 1
            proposals[record["proposal"]] += 1
            record_actions.append((int(row.action), record["action"], record["proposal"]))
            control = record.get("unified_control")
            if control is not None:
                control_counts[control["selected"]] += 1
                if len(controls) < 8:
                    controls.append({
                        "episode": int(row.episode),
                        "step": int(row.step),
                        "baseline_kind": control.get("baseline_kind"),
                        "baseline_preferred": control.get("baseline_preferred"),
                        "selected": control.get("selected"),
                        "scores": {
                            str(name): round(float(value), 6)
                            for name, value in control.get("scores", {}).items()
                        },
                    })
        audit = row.info.get("stage_recall_audit")
        if not audit or audit.get("skipped"):
            continue
        audit_count += 1
        audit_correct += int(bool(audit.get("correct")))
        audit_baseline += int(bool(audit.get("baseline_hit")))
        audit_loss += float(audit.get("prediction_loss") or 0.0)
    rules = arm.planner.stage_recall.rules
    evidence = [
        _rule_summary(path, stats, rules)
        for path, stats in rules.evidence.items()
    ]
    return {
        "rows": len(rows),
        "record_actions": record_actions,
        "internal_actions": dict(actions),
        "internal_proposals": dict(proposals),
        "internal_decisions": int(sum(actions.values())),
        "unified_controls": dict(control_counts),
        "unified_controls_count": int(sum(control_counts.values())),
        "unified_control_examples": controls,
        "stage_recall_audits": int(audit_count),
        "stage_recall_correct": int(audit_correct),
        "stage_recall_baseline_hit": int(audit_baseline),
        "stage_recall_correct_rate": (
            audit_correct / audit_count if audit_count else 0.0
        ),
        "stage_recall_loss_sum": float(audit_loss),
        "evidence_count": len(evidence),
        "verified_count": int(sum(rule["verified"] for rule in evidence)),
        "waiting_count": int(len(rules.discovery_state.waiting)),
        "evidence": evidence,
    }


def run_task(name, task_factory, source, *, warmup=140, steps=900,
             epochs=60, control_warmup=80, min_confirmations=180, seed=0):
    config = UnifiedSelfConfig(
        hidden_dims=(32, 16), epochs=int(epochs), batch_size=64, seed=int(seed),
        control_mode="off", control_warmup=int(control_warmup),
        control_margin=0.005,
    )
    host = _build(
        task_factory, config, source,
        min_confirmations=min_confirmations,
    )
    host.collect_round(int(warmup))
    host.unified_self.fit()
    if not host.unified_self.ready():
        raise RuntimeError(f"unified model not ready for {name}")
    snapshot = pickle.dumps(host)
    arms = {}
    for mode in ("off", "shadow", "live"):
        arm = pickle.loads(snapshot)
        arm.unified_self.set_control_mode(mode)
        rows = arm.collect_round(int(steps))
        summary = _summarize(rows, arm)
        arms[mode] = summary
    shadow_match = (
        arms["shadow"]["record_actions"] == arms["off"]["record_actions"]
    )
    for summary in arms.values():
        summary.pop("record_actions", None)
    live = arms["live"]
    off = arms["off"]
    return {
        "task": name,
        "obs_dim": int(task_factory(0).obs_dim),
        "warmup_steps": int(warmup),
        "test_steps": int(steps),
        "shadow_matches_off": bool(shadow_match),
        "arms": arms,
        "delta_live_vs_off": {
            "correct_rate": live["stage_recall_correct_rate"]
            - off["stage_recall_correct_rate"],
            "loss_sum": live["stage_recall_loss_sum"]
            - off["stage_recall_loss_sum"],
            "internal_decisions": live["internal_decisions"]
            - off["internal_decisions"],
            "verified_rules": live["verified_count"] - off["verified_count"],
        },
    }


def run(tasks=None, *, warmup=140, steps=900, epochs=60, control_warmup=80,
        min_confirmations=180, seed=0):
    source = warm_source()
    names = list(TASKS) if tasks is None else list(tasks)
    reports = []
    for name in names:
        report = run_task(
            name, TASKS[name], source, warmup=warmup, steps=steps,
            epochs=epochs, control_warmup=control_warmup,
            min_confirmations=min_confirmations, seed=seed,
        )
        reports.append(report)
        print(
            f"{name}: off={report['arms']['off']['stage_recall_correct_rate']:.3f} "
            f"shadow={report['arms']['shadow']['stage_recall_correct_rate']:.3f} "
            f"live={report['arms']['live']['stage_recall_correct_rate']:.3f} "
            f"rules={report['arms']['live']['evidence_count']} "
            f"verified={report['arms']['live']['verified_count']} "
            f"ctrl={report['arms']['live']['unified_controls']} "
            f"match={report['shadow_matches_off']}",
            flush=True,
        )
    return {
        "config": asdict(UnifiedSelfConfig(
            hidden_dims=(32, 16), epochs=int(epochs), seed=int(seed),
            control_mode="off", control_warmup=int(control_warmup),
            control_margin=0.005,
        )),
        "warmup_steps": int(warmup),
        "test_steps": int(steps),
        "tasks": reports,
    }


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    def option(name, default):
        return int(args[args.index(name) + 1]) if name in args else default
    tasks = None
    if "--tasks" in args:
        tasks = args[args.index("--tasks") + 1].split(",")
    report = run(
        tasks=tasks,
        warmup=option("--warmup", 140),
        steps=option("--steps", 900),
        epochs=option("--epochs", 60),
        control_warmup=option("--control-warmup", 80),
        min_confirmations=option("--min-confirmations", 180),
        seed=option("--seed", 0),
    )
    output = Path("results/unified_self/diverse_probe.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "tasks": {
            row["task"]: {
                "arms": {
                    mode: {
                        key: row["arms"][mode][key]
                        for key in (
                            "stage_recall_correct_rate", "internal_decisions",
                            "unified_controls", "verified_count",
                            "evidence_count", "waiting_count",
                        )
                    }
                    for mode in ("off", "shadow", "live")
                },
                "shadow_matches_off": row["shadow_matches_off"],
                "delta_live_vs_off": row["delta_live_vs_off"],
            }
            for row in report["tasks"]
        },
        "rules": {
            row["task"]: row["arms"]["live"]["evidence"]
            for row in report["tasks"]
        },
    }, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
