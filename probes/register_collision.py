"""Frozen diagnostics of register aliasing and shared FittedQ coefficients."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probes.register_impact import assess, pairs, prepare, restrict
from probes.register_compression import complete
from core.arch.experience_tree import Summary


def fit_targets(value, projected):
    """Recover the final backup targets in the unweighted direct-Q experiment."""
    if value.error_weighting or not 0 <= value.tau < 1:
        raise ValueError("need uniform weights and invertible target averaging")
    previous = [(t - value.tau*w)/(1-value.tau)
                for t, w in zip(value.target_weights, value.weights)]
    design = value.state_map.transform
    nxt = np.stack([design(r.next_state) for r in projected])
    future = value._q_design(nxt, previous).max(axis=1)
    return np.array([value._reward(r.signal) + (0. if r.signal.done else value.gamma*y)
                     for r, y in zip(projected, future)])


def cross_fit(old, new, train, query):
    """Hold the regression inputs or the last Bellman targets fixed in turn."""
    if (old.action_space, old.ridge) != (new.action_space, new.ridge):
        raise ValueError("incompatible regression heads")
    rows = [v.state_map.reinterpret(train) for v in (old, new)]
    targets = np.stack([fit_targets(v, t) for v, t in zip((old, new), rows)], axis=1)
    actions = np.array([r.action for r in train])
    result = {}
    for i, (version, value, projected) in enumerate(zip(("old", "new"), (old, new), rows)):
        design = np.stack([value.state_map.transform(r.state) for r in projected])
        estimates = []
        for j, action in enumerate(value.action_space):
            mask = actions == action
            x = design[mask]
            gram = x.T @ x + value.ridge*np.eye(x.shape[1])
            w = np.linalg.solve(gram, x.T @ targets[mask])
            np.testing.assert_allclose(query @ w[:, i], query @ value.weights[j],
                                       rtol=1e-6, atol=1e-8)
            estimates.append(query @ w)
        for name, q in zip(("old", "new"), np.array(estimates).T):
            result[f"{version}_inputs_{name}_targets"] = q.tolist()
    return result


def trace(path, model):
    """Report both the selected and rejected evictions, using only pre-step data."""
    events = [r.state.info["register_view"] for r in path]
    records = []
    for i, e in enumerate(events):
        choices = []
        if e.proposed_victim is not None:
            for ix in sorted(events[i-1].retained):
                content = events[ix].query
                peers = [events[j].query for j in events[i-1].retained if j != ix]
                diff, n = model.feedback.replacement(e.query, content, peers)
                margin = model.effect(e.query)-model.effect(content)
                choices.append(dict(record=ix, raw=margin, paired_delta=diff,
                                    paired_margin=margin+diff, support=n))
        records.append(dict(observation=list(map(float, path[i].state.vector)),
                            retained=e.retained, read=[e.source, e.second_source],
                            candidate=e.proposed_victim, evicted=e.evicted,
                            second_effect=e.second_effect, choices=choices))
    return records


def summary_mean(path):
    """Rebuild the open episode mean before the decision, without its signal."""
    s = Summary(path[0].episode, 0, 0)
    for row in path[:-1]:
        x = row.state.as_array()
        s.update(x, np.zeros_like(x), 0.)
    return tuple(s.mean or ())


def encodings(path, mapping):
    """Keys use pre-action information only, never the hidden environment."""
    e = [r.state.info["register_view"] for r in path]
    last = path[-1]
    x = tuple(mapping.transform(last.state))
    bank = tuple(e[i].query for i in sorted(e[-2].retained)) if len(e) > 1 else ()
    prefix = tuple(event.query for event in e[:-1])
    return dict(read=x, ordered_read=(x, e[-1].read, e[-1].second_read),
                unordered_bank=(x, tuple(sorted(bank))), bank=(x, bank),
                lag1=(x, prefix[-1:]), prefix=(x, prefix), summary=summary_mean(path))


def summary_probe(train, held, value):
    """Auxiliary terminal regression. Omit all training visits to each
    held prefix for the leave-prefix-out variant. Never use predicted actions.
    """
    def observations(paths):
        for path in paths:
            row = path[-1]
            prefix = tuple(tuple(r.state.vector) for r in path[:-1])
            yield prefix, np.array((*summary_mean(path), 1.)), row.action, value._reward(row.signal)
    examples = list(observations(train))
    cache = {}
    totals = Counter()
    for prefix, x, action, y in observations(held):
        totals["summary_n"] += 1
        for omit in (False, True):
            k = (action, prefix if omit else None)
            if k not in cache:
                data = [(u, v) for p, u, a, v in examples if a == action and (not omit or p != prefix)]
                if data:
                    design, outcomes = map(np.asarray, zip(*data))
                    gram = design.T @ design + value.ridge*np.eye(len(x))
                    cache[k] = np.linalg.solve(gram, design.T @ outcomes), float(outcomes.mean())
                else:
                    cache[k] = None
            name = "unseen" if omit else "linear"
            if cache[k] is None:
                totals[name+"_missing"] += 1
                continue
            weights, mean = cache[k]
            totals[name+"_sq"] += float((x @ weights-y)**2)
            totals[name+"_frequency_sq"] += (mean-y)**2
    return totals


def compare(train, held, value):
    """Terminal empirical squared error. All keys condition on the real action."""
    samples = defaultdict(list)
    def rows(paths):
        for path in paths:
            r = path[-1]
            yield encodings(path, value.state_map), r.action, value._reward(r.signal)
    for keys, action, y in rows(train):
        for name, key in keys.items():
            samples[name, key, action].append(y)
    totals = Counter()
    for keys, action, y in rows(held):
        totals["n"] += 1
        base = samples.get(("read", keys["read"], action))
        if not base:
            totals["unsupported"] += 1
            continue
        for name, key in keys.items():
            ys = samples.get((name, key, action))
            totals[name+"_fallback"] += int(not ys)
            ys = ys or base
            totals[name+"_sq"] += (sum(ys)/len(ys)-y)**2
    return dict(totals)


def run(job):
    task, seed, focus = job
    m, candidate, train, later = prepare(task, seed)
    designs = {}
    args = m.value, candidate.value, designs
    selected, _ = assess(pairs(train, *args), pairs(later, *args), m.value.action_space)
    trial = restrict(m, candidate, train, selected["protected"]) if selected["protected"] else m
    value = trial.value
    mapping = value.state_map
    fitted = [mapping.reinterpret(path) for path in complete(train)]
    held = [mapping.reinterpret(path) for path in complete(later)]
    bank = trial.node_bank
    report = dict(seed=seed, task=task, errors=compare(fitted, held, value),
                  wiring=dict(nodes=len(bank.nodes), derived=len(bank.derived_nodes),
                              frames=len(trial.experience_tree.frames),
                              passages=len(trial.experience_tree.passages),
                              episodes=len(trial.experience_tree.episodes),
                              slot_growth=trial.config.slot_growth,
                              regions=bank.region_bank is not None,
                              circuit=bank.circuit_field is not None,
                              concepts=trial.world.concept_growth,
                              concept_capacity=bank.concept_capacity,
                              stage=trial.stage_bridge is not None,
                              world=type(trial.world).__name__,
                              register_feedback=mapping.feedback.settled,
                              external_head=type(value).__name__))
    report["errors"].update(summary_probe(fitted, held, value))
    if not focus:
        return report
    original = [m.value.state_map.reinterpret(path) for path in complete(later)]
    examples = {}
    counts = defaultdict(Counter)
    for window, paths in (("train", fitted), ("later", held)):
        for i, path in enumerate(paths):
            keys = encodings(path, mapping)
            group = designs.get(keys["read"])
            if group not in focus:
                continue
            r = path[-1]
            key = str((group, r.action, value._reward(r.signal)))
            counts[window][key] += 1
            if window != "later" or keys["prefix"] in examples:
                continue
            before = original[i]
            examples[keys["prefix"]] = dict(
                episode=r.episode, group=group, action=r.action, reward=value._reward(r.signal),
                old_group=designs.get(encodings(before, m.value.state_map)["read"]),
                old=trace(before, m.value.state_map), selected=trace(path, mapping))
    report.update(examples=list(examples.values()), observed=dict(counts))
    by_id = {v: np.array(k) for k, v in designs.items()}
    report["cross_fit"] = {str(g): cross_fit(m.value, value, train, by_id[g]) for g in focus}
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--task", choices=["multi", "five", "moving", "reverse"], default="five")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--groups", type=int, nargs="+")
    a = p.parse_args()
    if a.groups and a.seeds != 1:
        p.error("group identifiers are local to one training seed")
    a.output.mkdir(parents=True, exist_ok=True)
    jobs = [(a.task, a.start+1000*i, a.groups) for i in range(a.seeds)]
    with ProcessPoolExecutor(a.jobs) as pool:
        runs = list(pool.map(run, jobs))
    totals = Counter()
    for r in runs:
        totals.update(r["errors"])
        (a.output / f"{a.task}_{r['seed']}.json").write_text(json.dumps(r, indent=2))
    print(totals)
    (a.output / "summary.json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
