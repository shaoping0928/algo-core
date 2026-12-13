"""Replay the joint archive and test observable frame concepts on frozen stage cuts.

The simultaneous comparison uses only pre-action rows. Each later collection is
scored with the preceding detector, expressions and thresholds. Neither trial
writes to stage selection, training actions or credit.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch import Signal, Transition
from core.arch.conditional_transition import observable_concepts
from core.arch.experience_tree import ExperienceTree
from core.arch.stage_dynamics import exit_conditions
from core.arch.stage_memory import build_passage_memory, StageStep, Trajectory
from probes import audit_joint_mechanisms as audit
from probes.architecture_learning_trace import expression
from probes.check_exit_conditions import fitted_concepts


def dependencies(graph, root, width):
    nodes = graph.snapshot([root])["nodes"]
    action = any(node["op"] == "action" for _, node in nodes)
    lag = any(node["op"] == "input" and node["value"] >= width for _, node in nodes)
    return "action" if action else "lag" if lag else "current"


def following(b, tree, stop):
    grouped = defaultdict(list)
    for f in tree.frames[stop:stop+500]:
        grouped[f.episode].append(Transition(
            np.asarray(f.before), f.action, np.asarray(f.after),
            Signal(done=f.done), f.episode, f.step))
    if not grouped:
        return []
    ids = tuple(range(b._ext_dim))
    traj = b._gated_trajectories(b._build_trajectories(grouped, ids))
    mem = build_passage_memory(traj, b.admitted, ids)
    return [(s.source, s.key_signal, mem.frame_indices(tree, i)[-1])
            for i, s in enumerate(mem.segments)]


def score_view(b, tree, indices, fresh, view, blocked, reference, lag):
    if not view or not view.roots:
        return None
    width = b._condition_width
    segments = b.memory.segments
    if not segments:
        return dict(roots=len(view.roots), cases={}, trials=[])
    def features(ix, training=False):
        x = np.asarray([tree.concept_input(i, lag) for i in ix])
        # Match _build_trajectories' row-wise projection exactly, including
        # the last bit of thresholds that participate in route identity.
        base = (np.vstack([b._extend_obs(row[None]) for row in x])
                if training else b._extend_obs(x))
        return np.column_stack((base[:, :width], view.columns(x)))
    x = features(indices, training=True)
    # Pass explicit, anonymous columns to the existing classifier. Preserve
    # trajectory IDs so its split, support and tie-breaking stay unchanged.
    rows = [[] for _ in range(max(s.trajectory_index for s in segments)+1)]
    aligned = []
    groups = defaultdict(list)
    for i, s in enumerate(segments):
        row = rows[s.trajectory_index]
        row.append(StageStep(tuple(enumerate(x[i])), (s.key_signal,)))
        aligned.append(replace(s, stop=len(row)))
        groups[s.source].append(i)
    trajectories = tuple(Trajectory(tuple(row)) for row in rows)
    def select(exclude, alternatives=None):
        return exit_conditions(aligned, trajectories, x.shape[1], exclude, b.min_support,
                               alternatives=alternatives)
    alternatives = {}
    rules = select(blocked, alternatives)
    alone = select(set(range(width)))
    if not lag:
        assert rules == reference, (rules, reference)
    cases = Counter()
    for src, ix in groups.items():
        episodes = sorted({segments[i].trajectory_index for i in ix})
        end = episodes[int(.7 * len(episodes))]
        train = np.array([segments[i].trajectory_index < end for i in ix])
        for col in range(width, x.shape[1]):
            if train.sum() < 2*b.min_support or (~train).sum() < 2:
                cases["small_split"] += 1
            elif len({segments[i].key_signal for i in ix if segments[i].trajectory_index < end}) < 2:
                cases["one_training_exit"] += 1
            elif len({segments[i].key_signal for i in ix if segments[i].trajectory_index >= end}) < 2:
                cases["one_validation_exit"] += 1
            elif np.ptp(x[ix, col][train]) == 0:
                cases["constant"] += 1
            elif np.ptp(x[ix, col][~train]) == 0:
                cases["constant_validation"] += 1
            else:
                cases["varies"] += 1
    trials = []
    backups = [(key, rule) for key, choices in alternatives.items()
               for rule in choices if rule != rules.get(key)]
    for kind, entries in (("alone", alone.items()), ("joint", rules.items()), ("backup", backups)):
        for key, rule in entries:
            cols = [i-width for i in rule.members if i >= width]
            if not cols:
                continue
            names = [expression(view, view.roots[i]) for i in cols]
            uses_lag = any(dependencies(view, view.roots[i], b._obs_dim) == "lag" for i in cols)
            items = [(dst, i) for src, dst, i in fresh if src == key[0]]
            row = dict(kind=kind, source=key[0], target=key[1], terms=rule.terms,
                       expressions=names, lag=uses_lag, n=len(items), gain=rule.validation_gain)
            best = rules.get(key)
            if best:
                src = x[groups[key[0]]]
                row.update(best_gain=best.validation_gain, same_mask=bool(
                    np.array_equal(best.match(src), rule.match(src))))
            if items:
                indices2 = [i for _, i in items]
                actual = np.asarray([dst == key[1] for dst, _ in items], float)
                pred = rule.probability(features(indices2))
                incumbent = b.exit_conditions.get(key)
                if incumbent:
                    base = incumbent.probability(b._condition_inputs(
                        np.asarray([tree.frames[i].before for i in indices2])))
                else:
                    base = b.exit_distribution(key[0])[key[1]]
                row.update(positives=int(actual.sum()), incumbent=bool(incumbent),
                           paired_brier_gain=float(np.mean((actual-base)**2-(actual-pred)**2)))
            trials.append(row)
    return dict(roots=len(view.roots), cases=cases, trials=trials)


def review(path):
    memory = json.loads(path.with_name("memory.json").read_bytes())
    tree = ExperienceTree.load(path.with_name("memory.json"))
    trace = json.loads(path.read_bytes())
    frames = memory["frames"]
    real_fit = audit.fit
    reports = []
    verified = Counter()

    def inspect(mem, stop, window, b):
        captured = {}
        def record(segments, trajectories, width, excluded, minimum, **options):
            proposed = exit_conditions(segments, trajectories, width, excluded, minimum, **options)
            captured.update(blocked=set(excluded), proposed=proposed.copy())
            return proposed
        with patch("core.arch.stage_bridge.exit_conditions", record):
            _, rows = real_fit(mem, stop, window, b)
        indices = []
        for i, segment in enumerate(b.memory.segments):
            span = b.memory.frame_indices(tree, i)
            assert max(0, stop-window) <= span.start < span.stop <= stop
            values = b.memory.recall(tree, i, tuple(range(b._obs_dim)))
            original = np.asarray([frames[k]["before"] for k in span])
            assert np.array_equal(values, original)
            assert np.array_equal(values[0], segment.entry[:b._obs_dim])
            assert np.array_equal(np.median(values, axis=0), segment.summary[:b._obs_dim])
            assert np.array_equal(values[-1] - values[0], segment.displacement[:b._obs_dim])
            indices.append(span[-1])
            verified["passages"] += 1
            verified["multi"] += int(len(span) > 1)
            verified["frames"] += len(span)
        graph = fitted_concepts(mem, stop)
        if not graph:
            return b, rows
        dim = b._obs_dim
        counts = Counter(dependencies(graph, root, dim) for root in graph.roots)
        blocked = captured["blocked"]
        reject = {i for i in range(2*dim) if i % dim in blocked}
        wide = observable_concepts(graph, 2*dim, reject)
        fresh = following(b, tree, stop)
        def score(view, lag):
            return score_view(b, tree, indices, fresh, view, blocked, captured["proposed"], lag)
        reports.append(dict(stop=stop, roots=counts, current=score(b._shared, False),
                            window=score(wide, True)))
        return b, rows

    with patch.object(audit, "fit", inspect):
        audit.replay(trace, memory)
    # Retain failed rounds too. A missing concept at stage selection may
    # already have been rejected by the one-step world model.
    gate = [dict(stop=r["stop"], baseline=r["baseline"], candidate=r["candidate"],
                 retained=len(r["graph"]["roots"]))
            for r in memory["concept_rounds"]]
    return dict(task=trace["task"], seed=trace["seed"], verified=verified,
                frame_gate=gate, reports=reports)


def main(root):
    reports = [review(path) for path in sorted(root.glob("*/*/trace.json"))]
    if not reports:
        raise ValueError("No joint traces found")
    (root / "stage_concepts.json").write_text(json.dumps(reports, indent=2), encoding="utf8")
    for name in ("current", "window"):
        rows = [r[name] for d in reports for r in d["reports"] if r[name]]
        print(name, sum(r["roots"] for r in rows), sum((Counter(r["cases"]) for r in rows), Counter()),
              Counter((t["kind"], t["lag"]) for r in rows for t in r["trials"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
