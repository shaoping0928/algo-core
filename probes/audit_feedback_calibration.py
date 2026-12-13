"""Score the same mature targets under several frozen, causal readouts.

python -m probes.audit_feedback_calibration --collect
python -m probes.audit_feedback_calibration
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from math import isclose
import os
from pathlib import Path
from statistics import mean

from core.arch.experience_tree import ExperienceTree
from core.arch.passage_feedback import _key


ROOT = Path("results/learning_calibration")
TASKS = ("flappy", "cartpole_lag2", "pendulum")
SEEDS = (10001, 20001, 30001)


def collect(job):
    from probes.architecture_learning_trace import run
    task, seed = job
    os.environ["LEARNING_TRACE_DIR"] = str(ROOT / str(seed))
    return run((task, seed, 0))


def evaluate(file):
    tree = ExperienceTree.load(file)
    # Independently replay maturity order. A past segment can still be
    # waiting for future observations when a new cut is issued.
    history = defaultdict(lambda: defaultdict(list))
    pending = []
    rows = []
    for index, p in enumerate(tree.passages):
        if not p.feedback or p.tail_end not in ("terminal", "horizon"):
            continue
        while pending and pending[0][0] <= p.stop:
            _, old, keys = pending.pop(0)
            for key in keys:
                history[key][old.episode].append((old.tail_net, old.tail_net - old.expected_tail))
        estimates = dict(base=p.expected_tail, legacy=p.expected_tail,
                         normalized=p.expected_tail, earlier=p.expected_tail,
                         conditional=p.expected_tail, calibrated=p.expected_tail)
        keys = []
        for link in p.feedback:
            i = link["passage"]
            key = _key(tree.passages[i], p, index-i, link["frame"])
            keys.append(key)
            previous = history[key]
            errors = [e for group in previous.values() for _, e in group]
            assert len(errors) == link["support"]
            estimates["legacy"] += link["prior"]
            if errors:
                estimates["normalized"] += link["weight"] * mean(errors)
            if i != index:
                estimates["earlier"] += link["prior"]
            votes = [mean(y for y, _ in group) for ep, group in previous.items() if ep < p.episode]
            n = len(votes)
            increment = 0.
            if n and (i != index or link["frame"] is not None):
                increment = link["weight"] * (mean(votes) - p.expected_tail)
            estimates["conditional"] += increment
            delta = increment * n / (n+2)
            if "calibrated" in link:
                assert link["episodes"] == n and isclose(link["calibrated"], delta, abs_tol=1e-10)
            estimates["calibrated"] += delta
        pending.append((p.stop + p.tail_steps, p, keys))
        rows.append(dict(end=p.stop-1, episode=p.episode, actual=p.tail_net, **estimates))
    return rows


def summary(rows):
    if not rows:
        return dict(targets=0)
    scores = {k:mean(abs(r[k]-r["actual"]) for r in rows)
              for k in ("base", "legacy", "normalized", "earlier", "conditional", "calibrated")}
    changed = [r for r in rows if not isclose(r["base"], r["calibrated"], abs_tol=1e-10)]
    return dict(targets=len(rows), changed=len(changed),
                changed_episodes=len({(r["seed"], r["episode"]) for r in changed}),
                improved=sum(abs(r["base"]-r["actual"]) > abs(r["calibrated"]-r["actual"])
                             for r in changed), mae=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        with ProcessPoolExecutor(max_workers=9) as pool:
            for result in pool.map(collect, [(t, s) for s in SEEDS for t in TASKS]):
                print(result, flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    report = {}
    for task in TASKS:
        dev = [dict(seed=0, **r) for r in evaluate(Path("results/learning_trace_feedback") / task / "memory.json")]
        test = []
        for seed in SEEDS:
            test.extend(dict(seed=seed, **r) for r in evaluate(ROOT / str(seed) / task / "memory.json"))
        report[task] = dict(development=summary(dev), pooled=summary(test),
                            streams={s:summary([r for r in test if r["seed"] == s]) for s in SEEDS},
                            development_rows=dev, rows=test)
        print(task, report[task]["pooled"])
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
