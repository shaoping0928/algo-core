"""Only change the treatment of the largest scalar error at frozen evaluation.

Run after v4_residual_convergence --modes base full. A checkpoint must
exactly reproduce the original formal predictions before the intervention.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import sqrt
import os
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

import numpy as np
from probes.self_growing import v4_residual_convergence as study


def _risk(node, *, kernel, normal):
    losses = [x for x, _ in node.selection_losses]
    n = len(losses)
    if n < max(6, kernel.config.consolidate_min_uses) or node.target_port in kernel.config.probability_ports:
        return normal(node)
    avg = mean(losses)
    if n > 16:
        k = len(node.recent_errs)
        avg = (n * avg + k * node.robust_err) / (n + k)
    return avg + kernel.config.lcb_z * stdev(losses) / sqrt(n)


def _run(job):
    seed, arm, expected = job
    original = study._point
    rows = {}
    def compare(agent, test, step, rolling, seen):
        if step not in (280, 560):
            return {}
        before = original(agent, test, step, rolling, seen)
        if before["predictions"] != expected[str(step)]["predictions"]:
            raise RuntimeError(f"Checkpoint mismatch at {seed}/{arm}/{step}")
        kernel = agent.kernel
        alternative = partial(_risk, kernel=kernel, normal=kernel.selection_risk)
        with patch.object(kernel, "selection_risk", alternative):
            after = original(agent, test, step, rolling, seen)
        stats = {}
        for nid, node in agent.graph.active_nodes("y").items():
            losses = [x for x, _ in node.selection_losses]
            stats[nid] = dict(n=len(losses), untrimmed=mean(losses) if losses else None,
                              largest=max(losses, default=None), risk=before["active"][nid]["risk"],
                              adjusted=after["active"][nid]["risk"], expr=node.display(),
                              mae=before["active"][nid]["mae"])
        rows[step] = dict(original=before["mae"], alternative=after["mae"],
                          chosen=before["used"], changed=after["used"], active=stats)
        return before
    with patch.object(study, "_point", compare):
        source = study.bench.tasks
        study._run(seed, arm, "base", source._core_snapshot(source._load_base_core()))
    return seed, arm, rows


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=study.bench._OUT / "v4_residual_final.json")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    ref = json.loads(args.input.read_bytes())
    runs = {s: {} for s in ref["seeds"]}
    jobs = [(s, arm, ref["runs"][str(s)][arm]["base"]["points"]) for s in runs for arm in study._ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for s, arm, row in pool.map(_run, jobs):
            runs[s][arm] = row
    ids = np.random.default_rng(302).integers(len(runs), size=(20000, len(runs)))
    stats = {}
    for t in (280, 560):
        stats[t] = study._paired([[r[a][t]["alternative"] - r[a][t]["original"]
                                   for a in study._ARMS] for r in runs.values()], ids)
    out = args.input.with_name(args.input.stem + "_risk.json")
    out.write_text(json.dumps(dict(summary=stats, runs=runs), allow_nan=False, indent=2), encoding="utf8")
    print(stats)
