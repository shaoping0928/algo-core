"""Probe when a known subexpression stops retrieval of a better extension.

The recorded arm replays the exact production inputs. The separate known-child
stress test uses the donor's independently learned child as the background on
one output. Both arms of each pair get identical observations and backgrounds.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from core.arch.property_library import PropertyLibrary
from core.arch.property_memory import PropertyMemory, _variants
from core.arch.rule_budget import MAX_RULE_STEPS, rule_steps
from core.arch.rule_numeric import numeric_values
from core.arch.world_rules import WorldRuleBank
from probes.property_transfer_audit import ROOT, START, STOP, TOL, issue, read


class Fallback(PropertyMemory):
    """Only on an empty shortlist, try one rejected link. Same validation."""
    def __init__(self, dim):
        super().__init__(dim)
        self.stats = Counter()
        self.attempts = []

    def _shortlist(self, learner, rows, width):
        regular = super()._shortlist(learner, rows, width)
        if regular:
            return regular
        turn = learner.clock // learner.interval - 1
        links = self.library.extensions(self.dimensions, width, learner.target,
                                        limit=2*learner.width, turn=turn)
        if not links:
            return
        x = np.asarray([list(f.inputs.values()) for f in rows], dtype=float).T
        y = np.asarray([f.actual for f in rows])
        b = np.asarray([f.baseline for f in rows])
        floor = min(np.mean((b-y)**2), np.mean([f.error for f in rows]))
        if not floor > 1e-15:
            return
        blocked = set(learner.expressions.values())
        blocked.update(t for expiry, t in learner.seen if expiry > learner.clock)
        errors = [(np.mean((numeric_values(link.child, x, b)-y)**2), link) for link in links]
        rejected = [(e, k) for e, k in errors if np.isfinite(e) and e >= floor-1e-15]
        if not rejected:
            return
        child, link = min(rejected, key=lambda pair: pair[0])
        self.stats["searched"] += 1
        operands = tuple(self._operands(learner, width, link, turn))
        best, tied, predictions = min(floor, child), [], None
        for term, concept in _variants(link, operands):
            if term in blocked or rule_steps(term) > MAX_RULE_STEPS:
                continue
            blocked.add(term)
            self.stats["screened"] += 1
            z = numeric_values(term, x, b)
            error = np.mean((z-y)**2)
            if error < best:
                best, predictions, tied = error, z, []
            if (predictions is not None and len(tied) < learner.property_slots
                    and np.array_equal(predictions, z)):
                tied.append((term, link, concept))
        if tied:
            self.stats["offered"] += len(tied)
            self.attempts.append(dict(target=learner.target, step=learner.clock,
                                      child=float(child), floor=float(floor), best=float(best),
                                      terms=[t for t, _, _ in tied]))
        return tied


def compare(job):
    task, seed, folder, snapshot, known = job
    dim, facts = read(folder, task, seed)
    lib = PropertyLibrary.restore(snapshot)
    banks = [WorldRuleBank(dim, fit_baseline=True, properties=True) for _ in range(2)]
    banks[1].properties = Fallback(dim)
    for bank in banks:
        bank.import_properties(lib)
    links = banks[0].properties.library.extensions(dim, len(facts[0]["x"]), 0)
    if known and len(links) != 1:
        raise ValueError("expected one portable donor property on the first axis")
    counts, examples = Counter(), []
    for step, f in enumerate(facts[:STOP], 1):
        if known:
            b = list(f["b"])
            b[0] = float(numeric_values(links[0].child, f["x"], b[0]))
            f = dict(f, b=b)
        for bank in banks:
            issue(bank, f)
        for i in range(dim):
            a, b = [bank._issued[i][0] for bank in banks]
            y = f["y"][i]
            if step >= START:
                counts.update(n=1, regular=int(abs(a-y) < TOL), fallback=int(abs(b-y) < TOL),
                              regular_err=(a-y)**2, fallback_err=(b-y)**2,
                              changed=int(abs(a-b) >= TOL))
            if abs(a-b) >= TOL and len(examples) < 2:
                examples.append(dict(step=step, target=i, actual=y, regular=a, fallback=b,
                                     expression=banks[1]._issued[i][1]))
        for bank in banks:
            report = bank.settle(f["y"])
            assert not any(v["applied"] for v in report["selected"].values())
    gate = banks[1].properties
    counts.update(gate.stats)
    promoted = [e for e in gate.events if e["action"] == "promote" and any(
        e["property"]["born"] == a["step"] and e["target"] == a["target"]
        and e["term"] in a["terms"] for a in gate.attempts)]
    counts.update(promoted=len(promoted))
    return dict(task=task, seed=seed, background="known_child" if known else "recorded",
                counts=counts, attempts=gate.attempts, promoted=promoted, examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT/"property_transfer_final.json")
    parser.add_argument("--out", type=Path, default=ROOT/"property_gate.json")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    prior = json.loads(args.report.read_text(encoding="utf8"))
    jobs, control = [], {}
    for row in prior["rows"]:
        task, seed = row["task"], row["seed"]
        folder = "new_transfer_facts" if row["cohort"] == "initial" else "property_fresh"
        control[task, seed] = sum(r["late"]["transfer_exact"] for r in row["records"])
        for known in (False, True) if task in ("PointMassGoal", "RegimePointMass") else (False,):
            jobs.append((task, seed, ROOT/folder, prior["source"]["snapshot"], known))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(compare, jobs))
    summary = {}
    for row in rows:
        if row["background"] == "recorded":
            assert control[row["task"], row["seed"]] == row["counts"]["regular"]
        key = row["task"] + "/" + row["background"]
        summary.setdefault(key, Counter()).update(row["counts"])
    for name, counts in summary.items():
        print(name, dict(counts))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=rows), allow_nan=False,
                                   indent=2), encoding="utf8")
