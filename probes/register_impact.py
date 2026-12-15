"""Evaluate register changes together with histories sharing their Q inputs.

Experimental only. Selection sees one later random-action stream. Test runs
have a single register bank and a single decision head per policy.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import State
from core.arch.decision_registers import DecisionRegisters
from probes.register_compression import Partition, outcomes, prepare


class SelectedRegisters(DecisionRegisters):
    """Activate a validated continuation at its first distinct write context."""

    def __init__(self, old, new, selected):
        super().__init__(new.config, new.axes, new.quadratic)
        self.__dict__.update(vars(new))
        self.original = old
        self.selected = frozenset(selected)
        self.active = False

    def episode(self, episode, *, seed=None):
        if seed is not None:
            raise ValueError("frozen evaluation only")
        # Keep activation local even when two sessions are interleaved.
        return DecisionRegisters.episode(copy(self), episode)

    def choose_replacement(self, query, items):
        contents = tuple(b.content for b in sorted(items, key=lambda b: -b.age))
        if (query, contents) in self.selected:
            self.active = True
        if self.active:
            return super().choose_replacement(query, items)
        return self.original.choose_replacement(query, items)


def pairs(rows, old, new, designs):
    """Trace the earliest divergence. Addresses reconstruct contents only."""
    targets = {(r.episode, r.step): y for r, y in outcomes(rows, old)}
    left, right = [h.state_map.reinterpret(rows) for h in (old, new)]
    cache = {}

    def encode(head, row, event):
        key = (id(head), tuple(row.state.vector), event.read, event.second_read)
        if key not in cache:
            x = tuple(head.state_map.transform(row.state))
            k = designs.setdefault(x, len(designs))
            cache[key] = k, head.q_values(row.state)
        return cache[key]

    for a, b in sorted(zip(left, right), key=lambda pair: (pair[0].episode, pair[0].step)):
        if a.step == 0:
            prefix, retained, trigger = [], (), None
        u, v = [r.state.info["register_view"] for r in (a, b)]
        if trigger is None and (u.retained, u.second_source) != (v.retained, v.second_source):
            trigger = u.query, tuple(prefix[i] for i in sorted(retained))
        prefix.append(u.query)
        retained = u.retained
        x, qa = encode(old, a, u)
        z, qb = encode(new, b, v)
        yield x, z, trigger, a.action, targets[a.episode, a.step], qa, qb


def components(links):
    """Triggers touching the same source or destination must be judged together."""
    by_group = defaultdict(set)
    for key, groups in links.items():
        for g in groups:
            by_group[g].add(key)
    seen = set()
    for root in links:
        if root in seen:
            continue
        todo, keys, groups = [root], set(), set()
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            seen.add(key)
            keys.add(key)
            for g in links[key] - groups:
                groups.add(g)
                todo.extend(by_group[g] - seen)
        yield keys, groups


def role(x, z, sources, destinations):
    if x != z:
        return "moved"
    if x in sources and x in destinations:
        return "resident_both"
    if x in sources:
        return "resident_source"
    if x in destinations:
        return "resident_destination"
    return "outside"


def assess(fit, validation, actions):
    table = Partition()
    links = defaultdict(set)
    sources, destinations = set(), set()
    decisions = {}
    for x, z, key, action, y, qa, qb in fit:
        table.add(x, z, action, y)
        decisions[x, z] = qa, qb
        if x != z:
            if key is None:
                raise ValueError("changed readout has no preceding register change")
            links[key].update((x, z))
            sources.add(x)
            destinations.add(z)
    parts = list(components(links))
    owner = {g: i for i, (_, groups) in enumerate(parts) for g in groups}
    results = [dict(groups=sorted(groups), triggers=len(keys), gain=0., unknown=0,
                    conflicts=0, degraded=0, missing=0, edges=[]) for keys, groups in parts]
    stats = defaultdict(Counter)
    held = defaultdict(lambda: defaultdict(list))
    gain = Counter()
    total = 0.
    for x, z, key, action, y, qa, qb in validation:
        label = role(x, z, sources, destinations)
        c = stats[label]
        c.update(n=1, old_sq=(qa[actions.index(action)]-y)**2,
                 new_sq=(qb[actions.index(action)]-y)**2,
                 flips=int(qa.argmax() != qb.argmax()))
        _, est = table.compare(x, z, action)
        if est is None:
            c["unsupported"] += 1
        else:
            (_, old), (_, new), _ = est
            diff = (old-y)**2 - (new-y)**2
            total += diff
            gain[x, z] += diff
        if label == "outside":
            continue
        touched = {owner[g] for g in (x, z) if g in owner}
        if (est is None or len(touched) != 1 or
                (x != z and not {x, z} <= links.get(key, set()))):
            for i in touched:
                results[i]["unknown"] += 1
            continue
        held[x, z][action].append(y)
    for (x, z), (qa, qb) in decisions.items():
        if x not in owner:
            continue
        records = held[x, z]
        out = results[owner[x]]
        out["gain"] += gain[x, z]
        i, j = int(qa.argmax()), int(qb.argmax())
        label = role(x, z, sources, destinations)
        # When only the neighbours migrated, did the new top action actually
        # do worse on other randomized visits to this exact intersection?
        a, b = actions[i], actions[j]
        if x == z and i != j:
            if not records.get(a) or not records.get(b):
                out["missing"] += 1
            elif np.mean(records[b]) < np.mean(records[a]):
                out["conflicts"] += 1
            if gain[x, z] < 0:
                out["degraded"] += 1
        out["edges"].append(dict(
            source=x, destination=z, role=label, gain=gain[x, z],
            old_q=qa.tolist(), new_q=qb.tolist(),
            actions={int(k): dict(train=len(table.joint[x, z, k]), held=len(v),
                                  mean=float(np.mean(v))) for k, v in records.items()}))
    selected = {"component": set(), "ranking": set(), "protected": set()}
    for (keys, _), out in zip(parts, results):
        if out["gain"] > 0 and not out["unknown"]:
            selected["component"].update(keys)
            if not out["missing"] and not out["conflicts"]:
                selected["ranking"].update(keys)
                if not out["degraded"]:
                    selected["protected"].update(keys)
    return selected, dict(components=results, partition_gain=total, roles=dict(stats))


def restrict(m, candidate, train, selected):
    # Refit only the external head on the same old observations. Never
    # splice action values fitted to two different register policies.
    view = deepcopy(candidate)
    assert view.policy.value is view.value
    view.value.state_map = SelectedRegisters(m.value.state_map, candidate.value.state_map, selected)
    view.value.weights = view.value.target_weights = None
    view.value.fit(view.value.state_map.reinterpret(train))
    return view


def evaluate(model, seed, designs):
    events = []
    wins = model.evaluate(256, seed+300000, details=True, register_trace=events.append)
    assert all(e.operations <= 2 and not e.exploring for e in events)
    last = {}
    for i, e in {ev.before[0]: ev for ev in events}.items():
        # prepare() uses an identity encoder and no latent coordinates.
        state = State([v for _, _, v in e.query],
                      info=dict(register_read=e.read, register_second_read=e.second_read))
        design = tuple(model.value.state_map.transform(state))
        last[i] = dict(group=designs.setdefault(design, len(designs)),
                       q=model.value.q_values(state).tolist(), reads=[e.source, e.second_source])
    return np.array(wins["world_returns"]), sum(e.operations for e in events), last


def run(job):
    task, seed = job
    m, candidate, train, later = prepare(task, seed)
    designs = {}
    args = m.value, candidate.value, designs
    selected, report = assess(pairs(train, *args), pairs(later, *args), m.value.action_space)
    models = {"original": m, "paired": candidate,
              "partition": candidate if report["partition_gain"] > 0 else m}
    cache = {frozenset(): m}
    for name, keys in selected.items():
        key = frozenset(keys)
        if key not in cache:
            cache[key] = restrict(m, candidate, train, keys)
        models[name] = cache[key]
    report.update(seed=seed, task=task, selected={k: len(v) for k, v in selected.items()})
    # Nothing from the evaluation worlds is available during selection.
    runs = {model: evaluate(model, seed, designs) for model in dict.fromkeys(models.values())}
    base, _, prior = runs[m]
    report["metrics"] = {}
    for name, model in models.items():
        wins, ops, last = runs[model]
        same = np.array([last[i]["group"] == prior[i]["group"] for i in range(len(wins))])
        if name == "protected":
            report["changes"] = [
                dict(world=seed+300000+i, outcome="fixed" if wins[i] > base[i] else "lost",
                     old=prior[i], new=last[i]) for i in range(len(wins)) if wins[i] != base[i]]
        report["metrics"][name] = dict(
            wins=int(wins.sum()), operations=ops, fixed=int(sum(wins > base)),
            lost=int(sum(wins < base)), same_fixed=int(sum(same & (wins > base))),
            same_lost=int(sum(same & (wins < base))))
    return report


def summarize(runs):
    totals, roles = defaultdict(Counter), defaultdict(Counter)
    for r in runs:
        for label, counts in r["metrics"].items():
            totals[label].update(counts)
        for label, counts in r["roles"].items():
            roles[label].update(counts)
    ix = np.random.default_rng(2015).integers(len(runs), size=(20000, len(runs)))
    ci = {}
    for label in totals:
        diff = np.array([r["metrics"][label]["wins"] - r["metrics"]["original"]["wins"]
                         for r in runs])
        ci[label] = np.percentile(diff[ix].mean(axis=1)/256, [2.5, 97.5]).tolist()
    return dict(metrics=dict(totals), roles=dict(roles), delta_success_ci=ci)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=["multi", "five", "reverse", "moving"],
                   default=["multi", "five"])
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for task in args.tasks:
            runs = []
            for r in pool.map(run, [(task, args.start+1000*i) for i in range(args.seeds)]):
                (args.output / f"{task}_{r['seed']}.json").write_text(json.dumps(r, indent=2))
                runs.append(r)
            summary[task] = summarize(runs)
            print(task, summary[task]["metrics"], flush=True)
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
