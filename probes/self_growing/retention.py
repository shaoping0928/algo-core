"""Transfer the V3 retention and revision decisions to fresh runtimes."""
from collections import Counter
from copy import copy
import json
from pathlib import Path

import numpy as np

from core.self_growing import GrowthConfig, KernelConfig, RetentionPolicy, SelfGrowingRuntime
from probes.self_growing_revision_trace import NAMES, SEEDS, targets


def run(task, seed, policy=None, *, train=False):
    names = NAMES[:4] if train else NAMES
    x = np.random.default_rng(seed).uniform(-2., 2., (112 if train else 160, len(names)))
    if task in ("reverse", "return"):
        y = x[:, 0] * x[:, 1]
        stop = len(x) if task == "reverse" else 115
        y[70:stop] *= -1
    else:
        y = np.r_[targets(x[:70], task, seed, pre=True), targets(x[70:], task, seed)]

    cfg = GrowthConfig(enable_local_revision=True, enable_conditional_gating=True,
                       enable_internal_operands=False, history_window=56)
    rt = SelfGrowingRuntime(names, growth_config=cfg, retention=policy,
                            stream=f"{task}_{seed}", kernel_config=KernelConfig(
                                max_search_trials=200, min_shadow_trials=4))
    errors, decisions, feedback, trace, lifecycle = [], [], [], [], []
    anchors, anchor_feedback = [], []
    for i, (obs, actual) in enumerate(zip(x, y, strict=True)):
        receipt = rt.predict(obs)
        report = rt.settle(receipt, float(actual))
        if i == 69:
            old = receipt.chosen_expr_id
            start_cost = rt.kernel.total_cost_spent
        if i >= 70:
            errors.append(report["formal_err"])
        if "retention" in report:
            decisions.append(dict(frame=i, **report["retention"]))
        if "retention_feedback" in report:
            feedback.append(report["retention_feedback"])
        if "anchor_decision" in report:
            anchors.append(dict(frame=i, **report["anchor_decision"]))
        if "anchor_feedback" in report:
            anchor_feedback.append(report["anchor_feedback"])
        op = report["processor"]
        if not train and (report["demoted"] or report["promoted"] or op.get("installed")
                          or op.get("woken") or "retention" in report):
            lifecycle.append(dict(frame=i, source=receipt.chosen_source, prediction=receipt.formal_pred,
                                  actual=float(actual), promoted=report["promoted"],
                                  demoted=report["demoted"], operation=op))
        trace.append((receipt.chosen_source, receipt.formal_pred, report["demoted"],
                      report["promoted"], report["processor"]))
    row = dict(task=task, seed=seed, mae=float(np.mean(errors)), first12=float(np.mean(errors[:12])),
               last45=float(np.mean(errors[-45:])), cost=rt.kernel.total_cost_spent - start_cost,
               old=old, retained=bool(old and old in rt.store.active_exprs()),
               decisions=decisions, feedback=feedback, lifecycle=lifecycle,
               anchors=anchors, anchor_feedback=anchor_feedback,
               shadow_work=rt.retention.shadow_cost if rt.retention else 0.,
               incomplete=bool(rt.retention and rt.retention.pending))
    return row, rt.retention, trace


def summarize(rows, baseline):
    changes = [d for row in rows for d in row["decisions"] if d["executed"] != d["initial"]]
    switches = sum(d["executed"] for row in rows for d in row["anchors"])
    delta = np.array([r["mae"] - b["mae"] for r, b in zip(rows, baseline, strict=True)])
    return dict(**{k: float(np.mean([r[k] for r in rows])) for k in
                   ("mae", "first12", "last45", "cost", "shadow_work")},
                old_active=sum(row["retained"] for row in rows),
                switches=switches, anchor_pairs=sum(len(r["anchor_feedback"]) for r in rows),
                keep=sum(d["executed"] for d in changes),
                archive=sum(not d["executed"] for d in changes),
                better=int((delta < -1e-10).sum()), worse=int((delta > 1e-10).sum()))


def main(*, output="results/self_growing/retention.json"):
    policy = RetentionPolicy(mode="shadow", horizon=12, window=8)
    training, evaluation, summary = [], {}, {}
    for seed in range(100, 164):
        for task in ("independent", "reverse"):
            row, learned, _ = run(task, seed, policy, train=True)
            training.append(row)
            policy = learned.fork()
    gate = policy.gate
    fitted = dict(pairs=gate.count, events=Counter(e["action"] for e in gate.events),
                  active=gate.active.expression if gate.active else None,
                  anchor_pairs=policy.anchor_gate.count,
                  anchor_rule=policy.anchor_gate.active.expression if policy.anchor_gate.active else None,
                  incomplete=sum(row["incomplete"] for row in training))
    print("training", fitted, flush=True)
    policies = {"frozen": policy.fork(mode="frozen"), "active": policy.fork(mode="active")}
    for name, disabled in (("retention_only", "anchor_gate"), ("anchor_only", "gate")):
        isolated = policy.fork(mode="frozen")
        judge = copy(getattr(isolated, disabled))
        judge.active = None
        setattr(isolated, disabled, judge)
        policies[name] = isolated
    for task in ("independent", "reverse", "return", "extend", "conditional", "unchanged"):
        rows = {m: [] for m in ("baseline", *policies)}
        for seed in SEEDS:
            baseline, _, reference = run(task, seed)
            rows["baseline"].append(baseline)
            if seed == SEEDS[0]:
                shadow, _, trace = run(task, seed, policy)
                assert reference == trace and baseline["cost"] == shadow["cost"]
            for mode, checkpoint in policies.items():
                row, learned, _ = run(task, seed, checkpoint)
                row["updates"] = learned.gate.count - gate.count
                row["anchor_updates"] = learned.anchor_gate.count - policy.anchor_gate.count
                row["events"] = [ev for ev in learned.gate.events if ev["step"] > gate.count]
                row["anchor_events"] = [ev for ev in learned.anchor_gate.events
                                        if ev["step"] > policy.anchor_gate.count]
                rows[mode].append(row)
        evaluation[task] = rows
        summary[task] = {m: summarize(group, rows["baseline"]) for m, group in rows.items()}
        print(task, {m: round(s["mae"], 5) for m, s in summary[task].items()}, flush=True)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(training=training, fitted=fitted, events=gate.events,
                                   anchor_events=policy.anchor_gate.events,
                                   summary=summary, evaluation=evaluation),
                              allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
