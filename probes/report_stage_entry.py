"""Paired task outcomes and the first actual action divergence in each training stream."""
from collections import Counter
from pathlib import Path
from statistics import mean
import argparse
import json
import math

from probes.architecture_cross_task_regression import CAPS, _factory
from probes.benchmark_stage_entry import JOBS, REPLICATION


def replay(run):
    """Play back only actions the learner really took. No counterfactuals or writes."""
    task, seed = run["task"], run["seed"]
    factory = _factory(task, CAPS[task])
    episodes = []
    offset = 0
    for block in run["rounds"]:
        failures, reward = 0, 0.
        done = True
        for action in block["actions"]:
            if done or offset - episodes[-1]["start"] >= CAPS[task]:
                episode = seed + len(episodes)
                env = factory(episode)
                env.reset()
                episodes.append(dict(seed=episode, start=offset, reward=0.))
            _, signal, done = env.step(action)
            failures += int(signal.pain > .5)
            reward += signal.dopamine
            episodes[-1]["reward"] += signal.dopamine
            offset += 1
            episodes[-1].update(stop=offset, ended=bool(done))
        assert failures == block["failures"] and math.isclose(reward, block["reward"])
    return episodes


def first_fork(base, run):
    left, right = ([a for b in data["rounds"] for a in b["actions"]] for data in (base, run))
    changes = [c for b in run["rounds"] for c in b.get("changes", [])]
    actual = [c for c in changes if right[c["index"]] == c["after"]]
    result = dict(changes=len(changes), executed=len(actual))
    i = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
    if i is None:
        return result
    pair = [next(e for e in replay(data) if e["start"] <= i < e["stop"]) for data in (base, run)]
    assert pair[0]["seed"] == pair[1]["seed"] and pair[0]["start"] == pair[1]["start"]
    event = next((c for c in actual if c["index"] == i and c["before"] == left[i]), None)
    result.update(index=i, actions=[left[i], right[i]], event=event, episodes=pair)
    return result


def load(root, mode, task, seed):
    data = json.loads((root / mode / str(seed) / "report.json").read_bytes())
    assert (task, seed, mode) == (data["task"], data["seed"], data["mode"])
    return data


def compare(base, run):
    result = first_fork(base, run)
    result["seed"] = run["seed"]
    result["training"] = [dict(reward=sum(r["reward"] for r in data["rounds"]),
                               failures=sum(r["failures"] for r in data["rounds"]))
                          for data in (base, run)]
    result["usage"] = sum((Counter(r.get("stats")) for r in run["rounds"]), Counter())
    assert len(base["rounds"]) == len(run["rounds"]) == 12
    assert base["world"] == run["world"]
    previous, current = base["evaluation"], run["evaluation"]
    assert len(previous["world_returns"]) == len(current["world_returns"]) == 5
    if run["mode"] == "adaptive":
        assert not current["updates"]
        updates = [u for block in run["rounds"] for u in block["updates"]]
        positions = [u["index"] for u in updates]
        assert positions == sorted(set(positions))
        assert all(0 <= u["after"] <= 1 for u in updates)
        result["credit"] = dict(updates=len(updates),
                               raised=sum(u["after"] > u["before"] for u in updates),
                               reduced=sum(u["after"] < u["before"] for u in updates),
                               gain=sum(u["gain"] for u in updates))
    result.update(first_world=run["world"], eval_changes=len(current["changes"]),
                  eval_usage=current["stats"],
                  steps=[previous["mean_steps"], current["mean_steps"]],
                  returns=[previous["world_returns"], current["world_returns"]])
    return result


def summarize(root, jobs=JOBS, *, credit=False):
    report = {}
    for mode in (("adaptive", "quarter") if credit else ("validated", "all")):
        report[mode] = {}
        for task in sorted({t for t, _ in jobs}):
            if mode == "quarter" and task != "cartpole_lag2":
                continue
            rows = [compare(load(root, "base", t, seed), load(root, mode, t, seed))
                    for t, seed in jobs if t == task]
            delta = [b-a for row in rows for a, b in zip(*row["returns"])]
            summary = dict(steps=[mean(r["steps"][i] for r in rows) for i in (0, 1)],
                           returns=[mean(v for r in rows for v in r["returns"][i]) for i in (0, 1)],
                           delta=mean(delta), wins=sum(d > 0 for d in delta),
                           ties=delta.count(0), losses=sum(d < 0 for d in delta),
                           failures=[sum(r["training"][i]["failures"] for r in rows) for i in (0, 1)],
                           train_changes=sum(r["executed"] for r in rows),
                           eval_changes=sum(r["eval_changes"] for r in rows))
            print(mode, task, summary)
            report[mode][task] = dict(summary=summary, seeds=rows)
    filename = "credit.json" if credit else "paired.json"
    (root / filename).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


def credit_summary(live, repeat):
    """Read both batches after all models have finished. Never pool different tasks."""
    report = {}
    for task in sorted({t for t, _ in JOBS}):
        rows = []
        bins = {"below_0.1": [], "0.1_to_0.5": [], "at_least_0.5": []}
        modes = ["base", "validated", "all", "adaptive"]
        if task == "cartpole_lag2":
            modes.append("quarter")
        for path, jobs in ((live, JOBS), (repeat, REPLICATION)):
            for t, seed in jobs:
                if task != t:
                    continue
                runs = {m: load(path, m, t, seed) for m in modes}
                assert len({run["world"] for run in runs.values()}) == 1
                # Group by confidence before observing this exit. These are
                # descriptive bins, not eligibility thresholds for planning.
                for block in runs["adaptive"]["rounds"]:
                    for update in block["updates"]:
                        w = update["before"]
                        name = "below_0.1" if w < .1 else "0.1_to_0.5" if w < .5 else "at_least_0.5"
                        bins[name].append(update["gain"])
                row = dict(seed=seed, world=runs["base"]["world"], modes={})
                for mode, run in runs.items():
                    actions = [a for r in run["rounds"] for a in r["actions"]]
                    assert len(actions) == 6000
                    ev = run["evaluation"]
                    assert len(ev["world_returns"]) == 5
                    changes = [e for r in run["rounds"] for e in r.get("changes", [])]
                    row["modes"][mode] = dict(
                        steps=ev["mean_steps"], returns=ev["world_returns"],
                        failures=sum(r["failures"] for r in run["rounds"]),
                        train_changes=sum(actions[c["index"]] == c["after"] for c in changes),
                        eval_changes=len(ev.get("changes", [])),
                        updates=sum(len(r.get("updates", [])) for r in run["rounds"]))
                rows.append(row)
        summary = {}
        for mode in modes:
            items = [row["modes"][mode] for row in rows]
            delta = [x-y for row in rows for x, y in
                     zip(row["modes"]["adaptive"]["returns"], row["modes"][mode]["returns"])]
            summary[mode] = dict(steps=mean(r["steps"] for r in items),
                                 **{k: sum(r[k] for r in items) for k in
                                    ("failures", "train_changes", "eval_changes", "updates")},
                                 adaptive_minus_mode=mean(delta),
                                 adaptive_wtl=[sum(d > 0 for d in delta), delta.count(0),
                                               sum(d < 0 for d in delta)])
            print(task, mode, summary[mode])
        gains = {name: dict(n=len(sample), mean=mean(sample) if sample else None)
                 for name, sample in bins.items()}
        report[task] = dict(summary=summary, seeds=rows, incremental_brier_by_credit=gains)
    (live / "credit_summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replication", action="store_true")
    parser.add_argument("--credit", action="store_true")
    parser.add_argument("--combine-credit", type=Path, metavar="REPEAT")
    args = parser.parse_args()
    if args.combine_credit:
        credit_summary(args.root, args.combine_credit)
        raise SystemExit
    summarize(args.root, REPLICATION if args.replication else JOBS, credit=args.credit)
