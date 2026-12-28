"""Audit public recombination promotions, both leaves and competing readouts on the same facts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from statistics import mean
from unittest.mock import patch

from probes.self_growing import v4_branch_comparison as study


class _Trace(study._Trace):
    def __init__(self, agent, *, test):
        super().__init__(agent)
        self.audit = {}
        self.queries = iter(test)

    def _observe(self, fr, actual, phase):
        graph, kernel = self.agent.graph, self.agent.kernel
        for nid in self.rules:
            shadow = nid in fr.shadow_preds["y"]
            if not shadow and nid not in fr.active_preds["y"]:
                continue
            node = graph.nodes[nid]
            record = kernel.ledger.records[node.origin_ref].details
            gate = fr.node_values[record["residual_gate"]]
            side = "left" if gate < record["residual_threshold"] else "right"
            if shadow:
                kind, value = "shadow", fr.shadow_preds["y"][nid]
                comparison = fr.formal_preds["y"]
                other = fr.chosen_nodes["y"]
            elif fr.chosen_nodes["y"] == nid and fr.chosen_memory_hits["y"] is None:
                # Read-only ablation of rule choice, not of the resulting history.
                # Do not replay memory or credit hypothetical alternatives.
                kind, value = phase, fr.rule_preds["y"]
                cands = {k: (v, fr.active_costs["y"][k]) for k, v in fr.active_preds["y"].items()
                         if k != nid and not graph.depends_on_any(k, (nid,))}
                comparison, other, _ = kernel._select_port_incumbent("y", cands, fr.baseline_preds["y"])
            else:
                continue
            self.audit.setdefault(nid, []).append(dict(phase=kind, step=fr.step, side=side,
                actual=float(actual), value=value, comparison=comparison, other=other))

    def settle(self, fr, y):
        self._observe(fr, y, "train")
        return super().settle(fr, y)

    def _eval(self, fr, y=None):
        super()._eval(fr, y)
        x, target = next(self.queries)
        if list(x) != [fr.node_values[k] for k in self.agent.graph.input_names]:
            raise RuntimeError("Evaluation order changed")
        self._observe(fr, target, "eval")

    def export(self, entry):
        result = super().export(entry)
        result["audit"] = self.audit
        return result


def _run(job):
    seed, arm, ref, snapshot = job
    with patch.object(study, "_Trace", partial(_Trace, test=study.bench._inputs(seed)[1])):
        row = study._run(seed, arm, "recombine", snapshot)
    if any(ref[k] != row[k] for k in ("trace_sha256", "mae_full", "cost_full")):
        raise RuntimeError(f"Changed trajectory at {seed}/{arm}")
    rules = []
    for nid, rule in row["recombination"]["rules"].items():
        events = row["audit"].get(nid, [])
        groups = {}
        for phase in ("shadow", "train", "eval"):
            for side in ("left", "right", "both"):
                obs = [e for e in events if e["phase"] == phase and side in ("both", e["side"])]
                if obs:
                    groups[phase + "_" + side] = dict(n=len(obs),
                        mae=mean(abs(e["value"] - e["actual"]) for e in obs),
                        alternative=mean(abs(e["comparison"] - e["actual"]) for e in obs),
                        wins=sum(abs(e["value"] - e["actual"]) < abs(e["comparison"] - e["actual"])
                                 for e in obs))
        rules.append(dict(seed=seed, arm=arm, node=nid, rule=rule, groups=groups, observations=events))
    return rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    snapshot = study.bench.tasks._core_snapshot(study.bench.tasks._load_base_core())
    root = study.bench._OUT
    ref = json.loads((root / "v4_branch_comparison.json").read_text("utf8"))
    jobs = [(int(s), arm, rows["recombine"], snapshot)
            for s, data in ref["runs"].items() for arm, rows in data.items()
            if rows["recombine"]["recombination"]["rules"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rules = [row for rows in pool.map(_run, jobs) for row in rows]
    print(len(jobs), "trajectories,", len(rules), "registered programs")
    (root / "v4_branch_path.json").write_text(
        json.dumps(dict(trajectories=len(jobs), rules=rules), indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
