"""Retrain R2 mixed with and without independent leaf recombination.

Run with python -m probes.self_growing.v4_branch_comparison --workers 16.
Requires the section 9 v4_evidence_adopted.json reference. Only the training
order and initialization change for the four new seeds; the 36 tests are shared.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

from probes.self_growing import v4_evidence_comparison as evidence
from probes.self_growing import v4_foundations_comparison as bench


_GROUPS = dict(archived=range(10, 26), new=range(26, 30), combined=range(10, 30))
_MODES = dict(baseline=False, recombine=True)


class _Trace(bench._Trace):
    """Audit the public graph only. Its node IDs are monotonic within one run."""

    def __init__(self, agent):
        super().__init__(agent)
        self.rules = {}

    def edit(self, port, **kwargs):
        action, proposal = super().edit(port, **kwargs)
        if action == "branch" and proposal is not None:
            details = self.agent.kernel.ledger.records[proposal.origin_ref].details
            if details.get("recombination_selected"):
                self.rules[proposal.node_id] = dict(
                    step=proposal.created_step, expr=details["expr"], deps=proposal.deps,
                    sides=details["recombination_sides"], va_mae=details["va_mae"],
                    calls=Counter(), events={}, dependents=[])
        return action, proposal

    def _inputs(self, phase, fr, label):
        super()._inputs(phase, fr, label)
        if not self.rules:
            return
        root = fr.chosen_nodes["y"]
        hit = fr.chosen_memory_hits["y"]
        # An absolute memory hit replaces the rule. Keep residual-assisted
        # direct calls distinct from unassisted formal output.
        if root is None or (hit is not None and hit.payload_kind != "residual"):
            return
        for nid, rule in self.rules.items():
            if nid not in fr.node_values:
                continue
            if nid == root:
                role = "direct" if hit is None else "assisted"
            elif self.agent.graph.depends_on_any(root, (nid,)):
                role = "upstream"
            else:
                continue
            rule["calls"][phase + "_" + role] += 1

    def settle(self, fr, y):
        result = super().settle(fr, y)
        # Observe new dependencies now, before a later rejection removes
        # the downstream shadow. Calls above count only formal DAG consumers.
        if self.rules:
            for other in self.agent.graph.nodes.values():
                for dep in other.deps:
                    if dep in self.rules and other.node_id not in self.rules[dep]["dependents"]:
                        self.rules[dep]["dependents"].append(other.node_id)
        for outcome in ("promoted", "consolidated", "rejected", "demoted"):
            for nid in result[outcome]:
                if nid in self.rules:
                    self.rules[nid]["events"][outcome] = fr.step
        return result

    def export(self, entry):
        result = super().export(entry)
        counts, sides, selections = Counter(), Counter(), []
        issued = set()
        ledger = self.agent.kernel.ledger
        for ref in ledger.ordered_refs:
            op = ledger.records[ref]
            details = op.details
            if op.kind == "propose_branch" and details.get("recombination_selected"):
                issued.add(op.target)
            if op.kind != "branch" or "residual_gate" not in details:
                continue
            counts["competitions"] += 1
            saved = details.get("recombination_saved", 0)
            trials = details.get("recombination_trials", 0)
            if not 0 <= trials <= saved:
                raise RuntimeError(f"Extra trial allowance at {ref}")
            counts["saved"] += saved
            counts["trials"] += trials
            counts["compared"] += int(details.get("recombination_compared", False))
            counts["cached"] += int(details.get("recombination_cached", False))
            if details.get("recombination_selected"):
                counts["selected"] += 1
                sides[" / ".join(details["recombination_sides"])] += 1
                selections.append(dict(step=ref.fact.index, **details))
        if issued != set(self.rules):
            raise RuntimeError("Missing registration in the public trace")
        counts["issued"] = len(issued)
        for rule in self.rules.values():
            counts.update(rule["events"].keys())
            counts.update(rule["calls"])
            counts["dependency_edges"] += len(rule["dependents"])
        result["recombination"] = dict(counts=counts, sides=sides, rules=self.rules, selections=selections)
        return result


def _run(seed, arm, mode, snapshot):
    cfg = replace(bench._config("all"), enable_split_recombination=_MODES[mode])
    with patch.object(bench, "_Trace", _Trace), patch.object(bench, "_config", lambda _: cfg):
        return bench._run(seed, arm, "all", snapshot)


def _summarize(runs, seeds, mode, arm):
    result = evidence._summarize(runs, seeds, mode, arm)
    arms = bench._ARMS if arm == "overall" else (arm,)
    counts, sides = Counter(), Counter()
    for s in seeds:
        for a in arms:
            audit = runs[s][a][mode]["recombination"]
            counts.update(audit["counts"])
            sides.update(audit["sides"])
    result.update(recombination=counts, selected_sides=sides)
    return result


def _sources():
    path = Path(__file__).resolve()
    return {**evidence._sources(), path.relative_to(bench.tasks.ROOT).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--output", type=Path, default=bench._OUT / "v4_branch_comparison.json")
    args = parser.parse_args()
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    snapshot = bench.tasks._core_snapshot(bench.tasks._load_base_core())
    core_hash = hashlib.sha256(snapshot).hexdigest()
    data_hash = hashlib.sha256(bench.tasks.MATH_OP_PATH.read_bytes()).hexdigest()
    prior = json.loads((bench._OUT / "v4_evidence_adopted.json").read_bytes())
    if (prior["core_sha256"], prior["data_sha256"]) != (core_hash, data_hash):
        raise RuntimeError("Changed core or data")
    refs = {int(s): {a: arms[a]["all"] for a in bench._ARMS} for s, arms in prior["runs"].items()}
    if set(refs) != set(_GROUPS["archived"]):
        raise RuntimeError("Expected all 16 archived training seeds")
    hashes = _sources()
    runs = {s: {a: {} for a in bench._ARMS} for s in _GROUPS["combined"]}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, s, a, m, snapshot): (s, a, m)
                for s in runs for a in bench._ARMS for m in _MODES}
        for i, job in enumerate(as_completed(jobs), 1):
            s, a, m = jobs[job]
            row = runs[s][a][m] = job.result()
            if m == "baseline" and s in refs:
                for k in ("trace_sha256", "mae_full", "cost_full", "exact_full"):
                    if row[k] != refs[s][a][k]:
                        raise RuntimeError(f"Archived trace mismatch at {s}/{a}/{k}")
            print(f"{i}/{len(jobs)} {s} {a} {m} {row['test_mae']}", row["recombination"]["counts"], flush=True)
    if _sources() != hashes:
        raise RuntimeError("Source changed during comparison")
    verified = bench._verify(runs, refs)
    if verified["baseline_differences"] or verified["baseline_matched"] != len(refs) * len(bench._ARMS):
        raise RuntimeError(verified)
    verified["paired_streams"] = len(runs) * len(bench._ARMS)
    verified["unchanged_eval_predictions"] = sum(
        modes["baseline"]["trace_sha256"]["eval_predictions"] == modes["recombine"]["trace_sha256"]["eval_predictions"]
        for arms in runs.values() for modes in arms.values())
    summary = {group: {m: {a: _summarize(runs, seeds, m, a) for a in ("overall", *bench._ARMS)}
                       for m in _MODES} for group, seeds in _GROUPS.items()}
    report = dict(groups={k: list(v) for k, v in _GROUPS.items()}, enable_split_recombination=_MODES,
                  archived_core_sha256=prior["core_sha256"],
                  arms=bench._ARMS, bootstrap=evidence._BOOTSTRAP, core_sha256=core_hash, data_sha256=data_hash,
                  source_sha256=hashes, verification=verified, summary=summary, runs=runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    print(verified)
    for group, modes in summary.items():
        for m, stats in modes.items():
            print(group, m, {k: v for k, v in stats["overall"].items() if k not in ("counts", "seed_deltas")})


if __name__ == "__main__":
    main()
