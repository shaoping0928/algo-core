"""Can an independently learned subexpression retrieve a useful extension?

Offline only. Replay one donor to obtain full verified expressions. Freeze a
MemoryGraph, bind its slots by observation role, then test on other streams.
The discovery prefix, two validation windows and final measurement are disjoint.
No application-specific equation or variable name is supplied to the learner.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from core.arch.memory_nodes import MemoryGraph
from core.arch.rule_archive import _arithmetic
from core.arch.rule_numeric import numeric_values
from core.arch.world_rules import WorldRuleBank
from probes.rule_upgrade_audit import FACTORIES, ROOT, issue


def read(directory, name, seed):
    with gzip.open(directory / f"{name}_{seed}.json.gz", "rt", encoding="utf8") as file:
        data = json.load(file)
    assert (data["task"], data["seed"]) == (name, seed)
    return data["dim"], data["facts"]


def rebind(term, width, origin, dim, target):
    """Only the predicted variable's own history and the action have known roles."""
    if isinstance(term, tuple):
        return (term[0], *(rebind(t, width, origin, dim, target) for t in term[1:]))
    if not isinstance(term, str) or term == "baseline":
        return term
    i = int(term[1:])
    if i == 2*width:
        return f"x{2*dim}"
    lag, column = divmod(i, width)
    if lag > 1 or column != origin:
        raise ValueError("no unambiguous role for this operand")
    return f"x{lag*dim+target}"


def remember(dim, facts):
    bank = WorldRuleBank(dim, review=True, fit_baseline=True)
    for f in facts:
        if len(f["x"]) != 2*dim+1:
            raise ValueError("expected two observation blocks followed by one action")
        issue(bank, f)
        bank.settle(f["y"])
    graph = MemoryGraph()
    for m in bank.learners:
        roots = {}
        for s in sorted(m.archive.entries.values(), key=lambda item: item.stored_step):
            if not _arithmetic(s.term):
                continue
            try:
                rebind(s.term, dim, m.target, dim, m.target)
            except ValueError:
                continue
            node = graph.add("rule", value=dict(term=s.term, source=s.source, dim=dim,
                                                coord=m.target, verified=s.stored_step))
            for i, child in enumerate(s.term[1:]):
                if child in roots and roots[child].value["verified"] < s.stored_step:
                    # A previously verified child can be a retrieval key for
                    # multiple versions. This edge carries no prediction credit.
                    roots[child].links.append((f"extension:{i}", node.id))
            roots[s.term] = node
    return graph


def variants(expr, protected, size):
    """Keep the matching child intact. Modify one other operand at a time."""
    yield expr
    for i, other in enumerate(expr[1:]):
        if i == protected:
            continue
        for j in range(size):
            x = f"x{j}"
            for op, a, b in (("mul", x, other), ("add", x, other),
                             ("sub", x, other), ("sub", other, x)):
                yield (*expr[:i+1], (op, a, b), *expr[i+2:])


def operations(term):
    return 1 + sum(operations(t) for t in term[1:]) if isinstance(term, tuple) else 0


def choose(graph, dim, learner):
    rows = list(learner.history)
    x = np.array([list(r.inputs.values()) for r in rows]).T
    if x.shape[0] != 2*dim+1:
        raise ValueError("incompatible history layout")
    y = np.array([r.actual for r in rows])
    background = np.array([r.baseline for r in rows])
    base = float(np.mean((background-y)**2))

    def values(term):
        with np.errstate(all="ignore"):
            return numeric_values(term, x, background)

    def loss(term):
        return float(np.mean((values(term)-y)**2))

    checks = edits = 0
    winner = None
    for prop in graph.nodes:
        if not prop.links:
            continue
        v = prop.value
        child = rebind(v["term"], v["dim"], v["coord"], dim, learner.target)
        property_loss = loss(child)
        checks += 1
        # This is a testable property of the settled prefix, not a label
        # inferred from the next target or the identity of its environment.
        if not property_loss < base - 1e-15:
            continue
        for link, addr in prop.links:
            parent = graph.get(addr).value
            expr = rebind(parent["term"], v["dim"], v["coord"], dim, learner.target)
            i = int(link.split(":")[1])
            assert expr[i+1] == child
            for candidate in variants(expr, i, len(x)):
                if operations(candidate) > 8:
                    continue
                edits += 1
                err = loss(candidate)
                if err < property_loss and (winner is None or err < winner["loss"]):
                    winner = dict(source=parent["source"], child=child, original=expr,
                                  term=candidate, loss=err, child_loss=property_loss,
                                  unchanged_loss=loss(expr), base=base, ties=[])
                elif (winner is not None and err == winner["loss"] and err < property_loss
                      and parent["source"] == winner["source"] and expr == winner["original"]
                      and candidate != winner["term"] and candidate not in winner["ties"]
                      and len(winner["ties"]) < learner.trials-1
                      and np.array_equal(values(candidate), values(winner["term"]))):
                    winner["ties"].append(candidate)
    return winner, checks, edits


def first_difference(trial, facts, target):
    """Post-run audit only. A disagreement is observable before the target arrives."""
    if not trial["ties"]:
        return None
    x = np.array([f["x"] for f in facts]).T
    b = np.array([f["b"][target] for f in facts])
    main = numeric_values(trial["term"], x, b)
    different = np.zeros(len(facts), dtype=bool)
    for other in trial["ties"]:
        different |= numeric_values(other, x, b) != main
    indices = np.flatnonzero(different)
    return int(indices[0])+1 if indices.size else None


def run(job):
    graph, directory, name, seed = job
    dim, facts = read(directory, name, seed)
    local = WorldRuleBank(dim, review=True, fit_baseline=True)
    isolated = WorldRuleBank(dim, review=True)
    retained = WorldRuleBank(dim, review=True)
    n = isolated.learners[0].window
    stop = 8*n
    if len(facts) < stop or len({f["version"] for f in facts[:stop]}) != 1:
        raise ValueError("expected eight complete windows before refit")
    for m in (*isolated.learners, *retained.learners):
        m.interval = stop+1  # Only the proposed transfers compete in these banks.
    trials, records = {}, []
    for tick, fact in enumerate(facts[:stop], 1):
        banks = local, isolated, retained
        for bank in banks:
            issue(bank, fact)
        actual = fact["y"]
        old, new, kept = (b.settle(actual)["selected"] for b in banks)
        if tick == n:
            for m in isolated.learners:
                candidate, checks, edits = choose(graph, dim, m)
                records.append(dict(target=m.target, checks=checks, edits=edits,
                                    trial=candidate, promoted=False, uses=0))
                if candidate:
                    candidates = [candidate["term"], *candidate["ties"]]
                    for model, terms in ((m, candidates[:1]), (retained.learners[m.target], candidates)):
                        for term in terms:
                            rule = model._compile(term)
                            model.expressions[rule.rule_id] = term
                            assert not model.library.evidence_for(rule.rule_id).tries
                            if model is m:
                                trials[m.target] = rule
        if tick <= 3*n:
            assert not new and not kept
            if tick == 3*n:
                for i, rule in trials.items():
                    records[i]["promoted"] = rule.status == "active"
                    records[i]["retained_winner"] = next(retained.learners[i].ranked_expressions(), None)
            continue
        for i in trials:
            row = records[i]
            if i in new:
                row.setdefault("first_use", tick)
                row["uses"] += 1
                assert not new[i]["applied"]
            b, y = fact["b"][i], actual[i]
            raw = float(numeric_values(row["trial"]["original"], np.asarray(fact["x"]), b))
            for key, pred in (("background", b), ("unchanged", raw),
                              ("local", old.get(i, {}).get("prediction", b)),
                              ("retained", kept.get(i, {}).get("prediction", b)),
                              ("trial_only", new.get(i, {}).get("prediction", b))):
                row[key] = row.get(key, 0.) + (pred-y)**2 / (stop-3*n)
                if abs(pred-y) < 1e-9:
                    row[key+"_exact"] = row.get(key+"_exact", 0) + 1
    for i in trials:
        records[i]["scored_positions"] = stop-3*n
        records[i]["first_difference"] = first_difference(records[i]["trial"], facts[:stop], i)
    return dict(task=name, seed=seed, records=records)


def summarize(rows):
    result = Counter(targets=len(rows))
    for row in rows:
        result.update(matches=int(row["edits"] > 0), proposed=int(bool(row["trial"])),
                      promoted=int(row["promoted"]), selected=row["uses"])
        for group in ("unchanged", "local", "trial_only", "retained"):
            result[group+"_exact"] += row.get(group+"_exact", 0)
        if row["trial"]:
            result["extra_trials"] += len(row["trial"]["ties"])
    selected = [r for r in rows if r["trial"]]
    result["scored_positions"] = sum(r["scored_positions"] for r in selected)
    if selected:
        for group in ("unchanged", "local", "trial_only", "retained"):
            result[group+"_mse"] = float(np.mean([r[group] for r in selected]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=FACTORIES, default="PointMassGoal")
    parser.add_argument("--source-seed", type=int, default=7301)
    parser.add_argument("--source-dir", type=Path, default=ROOT/"upgrade_base")
    parser.add_argument("--directory", type=Path, default=ROOT/"new_transfer_facts")
    parser.add_argument("--tasks", nargs="+", choices=FACTORIES, default=list(FACTORIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[12101, 12301, 12501, 12701, 12901])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=ROOT/"property_memory.json")
    args = parser.parse_args()
    if args.source_seed in args.seeds:
        parser.error("keep the source seed separate")
    graph = remember(*read(args.source_dir, args.source, args.source_seed))
    jobs = product([graph], [args.directory], args.tasks, args.seeds)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    summary = {name: summarize([r for run in rows if run["task"] == name for r in run["records"]])
               for name in args.tasks}
    data = dict(source=args.source, seed=args.source_seed, summary=summary, rows=rows,
                nodes=[dict(value=node.value, links=node.links) for node in graph.nodes])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
    print(json.dumps(summary))
