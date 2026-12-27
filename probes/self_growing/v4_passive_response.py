"""Paired passive response probe with editing disabled and real feedback.

Learn (a*b)^2 + c from final labels. Fork the same learned graph for every
regime and switch. The diagnostic readout uses only previously settled gains,
falls back to the formal prediction and never feeds its choice to the agent.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing.v4 import ActivityConfig, LearningCore, PassiveConfig, UnifiedSelfGrowingAgent

TRAIN, TEST = 96, 64
TASKS = ("unchanged", "component", "recombine", "keys", "noise")


def _train(seed, continuous):
    agent = UnifiedSelfGrowingAgent(
        ("a", "b", "c"), seed=seed, activity_config=ActivityConfig(independent_growth=True),
        passive_config=PassiveConfig() if continuous else None,
    )
    rng = np.random.default_rng(9000 + seed)
    for a, b, c in rng.uniform(-1.5, 1.5, (TRAIN, 3)):
        agent.settle(agent.predict((a, b, c)), float((a * b) ** 2 + c))
    return agent


def _samples(task, seed):
    # Matched held-out inputs across algebraic tasks and independent noise.
    rng = np.random.default_rng(19000 + seed)
    x = rng.uniform(-1.5, 1.5, (TEST, 3))
    a, b, c = x.T
    component = (a * b) ** 2
    if task == "keys":
        # A recurring arbitrary lookup table, with two changing distractors.
        index = rng.integers(0, 8, TEST)
        a[:] = np.linspace(-1.5, 1.5, 8)[index]
        return zip(x, rng.uniform(-2, 2, 8)[index])
    return zip(x, {"unchanged": component + c, "component": component,
                   "recombine": component - c, "noise": rng.normal(size=TEST)}[task])


def _pick(agent, trials):
    """Choose before seeing y. No best-of-many scoring on the current label."""
    sites = agent.passive.sites.get("y", {})
    choice, best_gain = None, 0.0
    for trial in trials:
        site = sites.get(trial.expr.canonical_key())
        if site and site.trials >= 3 and site.credit > 0 and site.gain > best_gain:
            choice, best_gain = trial, site.gain
    return choice, best_gain


def _pair(trained, task, seed, trace):
    off, on = copy.deepcopy(trained), copy.deepcopy(trained)
    off.enable_passive(None)
    if on.passive is None:
        on.enable_passive(PassiveConfig())
    previous_verified = on.passive.counters["verified"]
    baseline, formal, diagnostic = [], [], []
    origins, choices, selected_origins = Counter(), Counter(), Counter()
    cost, attempts = 0.0, 0
    for t, (x, y) in enumerate(_samples(task, seed)):
        control, frozen = off.predict(x), on.predict(x)
        response = frozen.passive
        assert control.passive is None and response is not None
        assert control.formal_preds == frozen.formal_preds and control.chosen_nodes == frozen.chosen_nodes
        assert control.chosen_memory_hits == frozen.chosen_memory_hits
        assert control.active_preds == frozen.active_preds and control.shadow_preds == frozen.shadow_preds
        choice, gain = _pick(on, response.trials)
        pred = frozen.formal_preds["y"] if choice is None else choice.prediction
        if choice is not None:
            choices[choice.expr.format()] += 1
            selected_origins[choice.origin] += 1
        origins.update(trial.origin for trial in response.trials)
        attempts += response.attempts
        cost += response.cost

        y = float(y)
        for agent, step in ((off, control), (on, frozen)):
            result = agent.settle(step, y, allow_edits=False)
            assert not result["edits"]
        baseline.append(abs(y - control.baseline_preds["y"]))
        formal.append(abs(y - control.formal_preds["y"]))
        diagnostic.append(abs(y - pred))
        if trace is not None and (task == "recombine" or t < 5 or t == TEST - 1):
            trace.append(dict(
                task=task, step=frozen.step, test_step=t + 1, x=x.tolist(), formal=frozen.formal_preds["y"],
                diagnostic=pred,
                selected=choice.expr.format() if choice else None, prior_gain=gain, actual=y,
                attempts=response.attempts, cost=response.cost,
                trials=[dict(origin=r.origin, expr=r.expr.format(), prediction=r.prediction,
                             excitation=r.excitation) for r in response.trials],
            ))
    off_cost = off.kernel.total_cost_spent - trained.kernel.total_cost_spent
    on_cost = on.kernel.total_cost_spent - trained.kernel.total_cost_spent
    assert off.edit_history == on.edit_history == trained.edit_history
    assert isclose(on_cost - off_cost, cost, abs_tol=1e-9)
    assert on.passive.counters["verified"] - previous_verified == sum(origins.values())
    return dict(
        baseline_mae=mean(baseline), formal_mae=mean(formal), diagnostic_mae=mean(diagnostic),
        selected=sum(choices.values()), attempts=attempts, origins=dict(origins),
        top_choices=choices.most_common(3), selected_origins=dict(selected_origins),
        verified=sum(origins.values()),
        off_cost=off_cost, on_cost=on_cost, extra_cost=cost,
    )


def run(seed, *, record_trace=False, continuous=True):
    agent = _train(seed, continuous)
    trace = [] if record_trace else None
    return dict(
        seed=seed, learned={k: n.display() for k, n in agent.graph.active_nodes().items()},
        tasks={task: _pair(agent, task, seed, trace) for task in TASKS}, trace=trace,
    )


def meta_idle(seed):
    """Repeat the original 180-step activity audit without forcing the scheduler to rest."""
    off = UnifiedSelfGrowingAgent(
        ("a", "b", "c", "d"), seed=seed, enable_self_meta=True, learning_core=LearningCore(),
        activity_config=ActivityConfig(independent_growth=True, adaptive_history=True),
    )
    on = copy.deepcopy(off)
    on.enable_passive(PassiveConfig())
    rows = []
    for i, x in enumerate(np.random.default_rng(seed).uniform(-1.5, 1.5, (180, 4))):
        y = float((x[0] * x[1]) ** 2 + x[3 if i < 120 else 2])
        baseline, trial = off.predict(x), on.predict(x)
        assert baseline.formal_preds == trial.formal_preds and baseline.chosen_nodes == trial.chosen_nodes
        n = on.passive.counters["verified"]
        searches = on.activity.searches
        a, b = off.settle(baseline, y), on.settle(trial, y)
        assert a["edits"] == b["edits"]
        if b["edits"].get("y") == "meta_idle":
            rows.append(dict(step=i + 1, verified=on.passive.counters["verified"] - n,
                             expansions=on.activity.searches - searches,
                             expressions=[t.expr.format() for t in trial.passive.trials]))
    assert off.edit_history == on.edit_history
    return dict(seed=seed, idle=len(rows), verified=sum(r["verified"] for r in rows),
                expansions=sum(r["expansions"] for r in rows), trace=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold", action="store_true", help="Enable responses only after the training prefix.")
    parser.add_argument("--idle", action="store_true", help="Also repeat the natural meta-idle audit.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/v4_passive_response.json")
    args = parser.parse_args()
    rows = [run(seed, record_trace=i == 0, continuous=not args.cold) for i, seed in enumerate(args.seeds)]
    metrics = ("baseline_mae", "formal_mae", "diagnostic_mae", "selected", "attempts", "verified",
               "off_cost", "extra_cost")
    summary = {}
    for task in TASKS:
        group = [row["tasks"][task] for row in rows]
        stats = {k: mean(r[k] for r in group) for k in metrics}
        stats["memory_selected"] = mean(r["selected_origins"].get("memory", 0) for r in group)
        stats["memory_trials"] = mean(r["origins"].get("memory", 0) for r in group)
        stats["improved_seeds"] = sum(r["diagnostic_mae"] < r["formal_mae"] for r in group)
        summary[task] = stats
        print(task, json.dumps(stats, allow_nan=False))
    report = dict(train=TRAIN, test=TEST, continuous=not args.cold, seeds=args.seeds, summary=summary, rows=rows)
    if args.idle:
        with ProcessPoolExecutor(max_workers=3) as workers:
            report["meta_idle"] = list(workers.map(meta_idle, (51, 52, 53)))
        for idle in report["meta_idle"]:
            print("meta_idle", {k: v for k, v in idle.items() if k != "trace"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
