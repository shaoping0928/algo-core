"""Shadow audit of history merges under two frozen register policies.

No extra actions or targets are imputed. Both encodings see the very same
observation prefixes, executed actions and subsequent environment signals.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, SystemConfig
from core.arch.factory import build_reference_q_system
from core.arch.toy import MultiCueWalk
from probes.decision_registers import MovingCue


def complete(rows):
    episodes = defaultdict(list)
    for row in rows:
        if "register_view" in row.state.info:
            raise ValueError("expected original experiences")
        episodes[row.episode].append(row)
    for episode in sorted(episodes):
        path = sorted(episodes[episode], key=lambda r: r.step)
        if ([r.step for r in path] != list(range(len(path)))
                or any(r.signal.done for r in path[:-1]) or not path[-1].signal.done):
            raise ValueError("need complete episodes without duplicate positions")
        yield path


def outcomes(rows, value):
    for path in complete(rows):
        target = 0.
        for row in reversed(path):
            target = value._reward(row.signal) + value.gamma * target
            yield row, target


class Partition:
    """Training-only partitions of the actual Q inputs for one action at a time."""

    def __init__(self):
        self.old = defaultdict(list)
        self.new = defaultdict(list)
        self.joint = defaultdict(list)
        self.children = defaultdict(set)
        self.parents = defaultdict(set)

    def add(self, old, new, action, target):
        self.old[old, action].append(target)
        self.new[new, action].append(target)
        self.joint[old, new, action].append(target)
        self.children[old, action].add(new)
        self.parents[new, action].add(old)

    def compare(self, old, new, action):
        # Even when each marginal is known, the intersection can be unseen.
        if (old, new, action) not in self.joint:
            return "unsupported", None
        merge = len(self.parents[new, action]) > 1
        split = len(self.children[old, action]) > 1
        kind = ("mixed" if split else "merge") if merge else ("split" if split else "one_to_one")
        groups = (self.old[old, action], self.new[new, action], self.joint[old, new, action])
        return kind, [(len(g), sum(g)/len(g)) for g in groups]


def views(rows, heads):
    # Use the exact design presented to FittedQ. A permutation of the two
    # reads, or a change in record IDs, need not change that design.
    result = []
    for head in heads:
        mapping = head.state_map
        entries, cache = {}, {}
        for r in mapping.reinterpret(rows):
            event = r.state.info["register_view"]
            key = (tuple(r.state.vector), event.read, event.second_read)
            if key not in cache:
                cache[key] = tuple(mapping.transform(r.state)), head.q_values(r.state)
            design, q = cache[key]
            entries[r.episode, r.step] = (design, float(q[head.action_space.index(r.action)]),
                                          (event.source, event.second_source))
        result.append(entries)
    return result


def audit(train, later, old, new):
    if not train or not later or max(r.episode for r in train) >= min(r.episode for r in later):
        raise ValueError("need a strictly later validation window")
    if (old.gamma, old.risk_weight, old.goal_bonus) != (new.gamma, new.risk_weight, new.goal_bonus):
        raise ValueError("return definitions must match")
    # Validate both windows before attempting to reconstruct missing prefixes.
    fitted = list(outcomes(train, old))
    held = list(outcomes(later, old))
    table = Partition()
    before, after = views(train, (old, new))
    for r, y in fitted:
        pos = r.episode, r.step
        table.add(before[pos][0], after[pos][0], r.action, y)
    before, after = views(later, (old, new))
    groups = defaultdict(Counter)
    examples = {}
    merged = defaultdict(Counter)
    for r, y in held:
        pos = r.episode, r.step
        a, qa, sa = before[pos]
        b, qb, sb = after[pos]
        kind, estimates = table.compare(a, b, r.action)
        counts = Counter(n=1, old_abs=abs(qa-y), new_abs=abs(qb-y),
                         old_sq=(qa-y)**2, new_sq=(qb-y)**2)
        if estimates:
            (_, x), (_, z), (_, joint) = estimates
            # Pooling loss vs the finer partition. Positive means a
            # distinction discarded by this encoding helped on later data.
            counts.update(old_pool=(x-y)**2 - (joint-y)**2,
                          new_pool=(z-y)**2 - (joint-y)**2, supported=1)
            if kind in ("merge", "mixed"):
                merged[b, r.action].update(n=1, loss=counts["new_pool"])
        phase = "terminal" if r.signal.done else "interior"
        for label in ("all", phase, phase + "/" + kind):
            groups[label].update(counts)
        if kind != "one_to_one":
            label = phase + "/" + kind
            if label not in examples:
                examples[label] = dict(episode=r.episode, step=r.step, action=int(r.action),
                                       target=y, old_q=qa, new_q=qb, old_read=sa, new_read=sb,
                                       old_new_joint=estimates)
    merges = Counter()
    for g in merged.values():
        label = "harmful" if g["loss"] > 0 else "beneficial" if g["loss"] < 0 else "neutral"
        merges[label] += 1
        merges[label+"_rows"] += g["n"]
    return dict(groups=dict(groups), examples=examples, merges=dict(merges))


def shadow_scores(report):
    """Positive means lower loss with the candidate. No ties are switched.

    The pooled comparison cancels the common joint predictor. Only changes
    of partition with training support can contribute, at any time step.
    """
    g = report["groups"]["all"]
    return {"partition": g.get("old_pool", 0.) - g.get("new_pool", 0.),
            "whole_q": g["old_sq"] - g["new_sq"]}


def prepare(task, seed):
    """Common factual training and later random-action validation window."""
    length = {"multi": 4, "reverse": 4, "five": 6, "moving": 8}[task]

    class Reverse(MultiCueWalk):
        def obs(self):
            return super().obs()[::-1].copy()

    def factory(i):
        if task == "moving":
            return MovingCue(i, 7)
        return (Reverse if task == "reverse" else MultiCueWalk)(i, cues=length-1)

    cfg = RegisterConfig(second="adaptive", reinterpret=True, feedback="observe")
    m = build_reference_q_system(factory, SystemConfig(
        seed=seed, epsilon=1., experience_tree=True, max_episode_steps=length), registers=cfg)
    rows = m.collect_round(384*length)
    m.fit(rows)
    m.behavior.epsilon = .2
    rows.extend(m.collect_round(128*length))
    candidate = deepcopy(m)
    candidate.value.state_map.config = replace(cfg, feedback="paired")
    train = m.fit(rows)
    candidate.fit(rows)
    # Collect ONE subsequent window. Randomize actions to reduce selection
    # bias in the common-action comparison. No refit on these observations.
    collector = deepcopy(m)
    collector.behavior.epsilon = 1.
    later = collector.encode_transitions(collector.collect_round(256*length),
                                         observe_regions=False, observe_edges=False)
    return m, candidate, train, later


def run(job):
    task, seed = job
    m, candidate, train, later = prepare(task, seed)
    report = audit(train, later, m.value, candidate.value)
    report["shadow"] = shadow_scores(report)
    wins = [model.evaluate(256, seed+300000, details=True)["world_returns"]
            for model in (m, candidate)]
    report.update(seed=seed, task=task, wins=[int(sum(w)) for w in wins],
                  fixed=sum(int(b > a) for a, b in zip(*wins)),
                  lost=sum(int(b < a) for a, b in zip(*wins)))
    return report


def summarize(runs):
    totals = defaultdict(Counter)
    changes = []
    merges = Counter()
    shadow = defaultdict(Counter)
    for run in runs:
        merges.update(run["merges"])
        for name, score in run["shadow"].items():
            # Offline arithmetic only. Never alter a policy or its trajectory.
            pick = int(score > 0)
            shadow[name].update(picked=pick, wins=run["wins"][pick],
                                fixed=pick*run["fixed"], lost=pick*run["lost"])
        for name, c in run["groups"].items():
            totals[name].update(c)
        t = run["groups"]["terminal"]
        changes.append([(t["new_sq"]-t["old_sq"])/t["n"],
                        (run["wins"][1]-run["wins"][0])/256])
    d = np.asarray(changes)
    ix = np.random.default_rng(2015).integers(len(d), size=(20000, len(d)))
    ci = np.percentile(d[ix].mean(axis=1), [2.5, 97.5], axis=0)
    for name, counts in shadow.items():
        pick = np.array([r["shadow"][name] > 0 for r in runs])
        delta = d[:, 1] * pick
        counts["delta_success_ci"] = np.percentile(
            delta[ix].mean(axis=1), [2.5, 97.5]).tolist()
    return dict(groups=dict(totals), merges=dict(merges), shadow=dict(shadow),
                wins=np.sum([r["wins"] for r in runs], axis=0).tolist(),
                fixed=sum(r["fixed"] for r in runs), lost=sum(r["lost"] for r in runs),
                delta_terminal_mse_ci=ci[:, 0].tolist(), delta_success_ci=ci[:, 1].tolist(),
                per_seed=[[r["seed"], *row] for r, row in zip(runs, d.tolist())])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--tasks", nargs="+", choices=("multi", "reverse", "five", "moving"),
                        default=["multi"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for task in args.tasks:
            runs = []
            for r in pool.map(run, [(task, args.start+1000*i) for i in range(args.seeds)]):
                (args.output / f"{task}_{r['seed']}.json").write_text(json.dumps(r, indent=2))
                runs.append(r)
            summary[task] = summarize(runs)
            print(task, summary[task]["wins"], summary[task]["delta_terminal_mse_ci"], flush=True)
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
