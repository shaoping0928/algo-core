"""Check independent stage qualification on subsequent real episodes only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

from core.arch import ExperienceTree, StageBridge
from core.arch.concepts import observation_pool
from core.arch.stage_entry import EntryTrial
from probes.architecture_learning_trace import expression
from probes.stage_demand_lifetime import fit


def recover(tree, index):
    """Regenerate the pre-selection pool from a joint trace (drop_terminal)."""
    rounds = tree.concept_rounds
    record = rounds[index]
    previous = rounds[index-1]["graph"] if index else None
    indices = [i for i in range(record["start"], record["stop"]) if not tree.frames[i].done]
    cut = len(indices)*3//4
    assert len(indices) == record["count"] and indices[cut] == record["validation_start"]
    x = np.asarray([tree.concept_input(i, record["lag"]) for i in indices[:cut]])
    actions = np.asarray([tree.frames[i].action for i in indices[:cut]])
    return observation_pool(previous, x, actions, record["start"])


def compare(forecast, batch, source):
    ix, losses = forecast.compare(batch, source)
    model = forecast.expanded
    values = batch.columns[ix, model.column]
    branch = model.branch(batch.columns[ix])
    return dict(n=len(ix), high=int(branch.sum()),
                limits=[float(values.min()), float(values.max())] if ix and model.column >= 0 else [],
                outcomes=len({batch.exits[i] for i in ix}),
                losses=losses.sum(axis=0).tolist(),
                entered=[batch.indices[i] for i in ix])


def sensitivity(tree, trial, root, threshold, indices):
    """Diagnostic for entry expressions on float32 observations, never a gate."""
    if not indices:
        return None
    x = np.asarray([tree.concept_input(i, trial.lag) for i in indices])
    columns = [node["value"] for _, node in trial.graph.snapshot([root])["nodes"]
               if node["op"] == "input"]
    if len(columns) > 3 or not np.array_equal(x.astype(np.float32), x):
        return None
    initial = trial.graph.evaluate(x)[root] >= threshold
    flips = np.zeros(len(x), dtype=bool)
    for directions in product((-np.inf, np.inf), repeat=len(columns)):
        varied = x.copy()
        varied[:, columns] = np.nextafter(x[:, columns], directions, dtype=np.float32)
        flips |= initial != (trial.graph.evaluate(varied)[root] >= threshold)
    return int(flips.sum())


def review(path):
    trace = json.loads(path.read_bytes())
    archive = path.with_name("memory.json")
    memory = json.loads(archive.read_bytes())
    tree = ExperienceTree.load(archive)
    b = StageBridge(reward_mode="first", action_contrast=True, rule_memory=True,
                    partition_memory=True, prefer_validated_factor=True,
                    guard_stage_return=True, split_credit=True)
    reports = []
    rounds = tree.concept_rounds
    assert len(rounds) == len(trace["rounds"])
    for i, record in enumerate(rounds[:-1]):
        stop, lag = record["stop"], record["lag"]
        fit(memory, stop, 2000, b)
        assert b.cut_schema() == trace["rounds"][i]["schema"]
        pool = recover(tree, i)
        trial = EntryTrial.fit(b, tree, stop, pool, lag)
        graph, forecasts = trial.graph, trial.forecasts
        valid = trial.subsequent(tree, stop, rounds[i+1]["stop"])
        qualified = trial.qualify(valid)
        later = (trial.subsequent(tree, rounds[i+1]["stop"], rounds[i+2]["stop"])
                 if i+2 < len(rounds) else None)
        rows = []
        for source, model in forecasts.items():
            col = model.expanded.column - 4*b._obs_dim
            row = dict(source=source, training=model.training,
                       labels=model.labels, selected=col >= 0, qualified=source in qualified,
                       validation=compare(model, valid, source))
            if col >= 0:
                root = graph.roots[col % len(graph.roots)]
                row.update(term=expression(graph, root), revision=root,
                           read="entry" if col < len(graph.roots) else "previous_median",
                           threshold=model.expanded.threshold, rates=model.expanded.rates.tolist(),
                           in_frame=root in record["graph"]["roots"])
            if later is not None:
                row["test"] = compare(model, later, source)
            if row.get("read") == "entry":
                for name in ("validation", "test"):
                    if name in row:
                        row[name]["sensitive"] = sensitivity(
                            tree, trial, root, row["threshold"], row[name]["entered"])
            rows.append(row)
        reports.append(dict(stop=stop, pool=len(pool.roots), frame=len(record["graph"]["roots"]),
                            schema=b.cut_schema(), rows=rows,
                            unknown_validation=sum(s not in forecasts for s in valid.sources),
                            unknown_test=sum(s not in forecasts for s in later.sources) if later else None))
    return dict(task=trace["task"], seed=trace["seed"], rounds=reports)


def main(root, workers):
    paths = sorted(root.glob("*/*/trace.json"))
    if not paths:
        raise ValueError("No joint traces found")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        data = list(executor.map(review, paths))
    (root/"stage_entry.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    for task in sorted({item["task"] for item in data}):
        rows = [r for item in data if item["task"] == task
                for record in item["rounds"] for r in record["rows"]]
        print(task, "sources", len(rows), "selected", sum(r["selected"] for r in rows),
              "qualified", sum(r["qualified"] for r in rows))
        for kind in ("validation", "test"):
            seen = [r for r in rows if kind in r and r[kind]["n"]]
            n = sum(r[kind]["n"] for r in seen)
            if n:
                loss = np.sum([r[kind]["losses"] for r in seen], axis=0)
                gated = sum(r[kind]["losses"][1] - r[kind]["losses"][2]
                            for r in seen if r["qualified"])
                print(kind, n, loss/n, "qualified vs history" if kind == "test" else "",
                      gated/n if kind == "test" else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(args.root, args.workers)
