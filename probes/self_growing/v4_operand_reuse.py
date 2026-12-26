"""Can a new output reuse intermediate computations learned from final feedback?"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.self_growing.v4 import ActivityConfig, UnifiedSelfGrowingAgent
from probes.self_growing.v4_capability_transfer import read, snapshot
from probes.self_growing.v4_independent_growth import dataset


def run(seed):
    columns = np.random.default_rng(seed + 11_000).permutation(6)
    ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("first", "second"), seed=seed,
                                activity_config=ActivityConfig(independent_growth=True))
    rng = np.random.default_rng(seed + 87_000)
    x = rng.uniform(-1.5, 1.5, (298, 6))
    a, b, _, d, _, f = x[:, columns].T
    z = np.abs((a*b)**2 + d) + f
    train, test = (x[:170], z[:170]), (x[170:], z[170:])
    checkpoints = {}
    for t, (obs, y) in enumerate(zip(*dataset(seed, "B", 0, columns)), 1):
        ag.settle(ag.predict(obs), {"first": float(y)})
        if t not in (96, 340):
            continue
        snap = pickle.dumps(ag)
        first = read(ag, "first", dataset(seed, "B", 1, columns))[0]
        checkpoint = {"first_mae": first, "sources": snapshot(ag)}
        for arm in ("shared", "private"):
            model = pickle.loads(snap)
            # Both arms keep the complete formal graph. Hide only access
            # to the inside of the old computations during discovery.
            start = model.kernel.total_cost_spent
            share = model.activity._shared_sites if arm == "shared" else lambda *args: ()
            with patch.object(model.activity, "_shared_sites", share):
                for u, label in zip(*train):
                    model.settle(model.predict(u), {"second": float(label)})
            before = pickle.dumps(model)
            loss, rows = read(model, "second", test)
            assert pickle.dumps(model) == before
            chosen = {r.chosen_nodes["second"] for r in rows}
            checkpoint[arm] = dict(mae=loss, cost=model.kernel.total_cost_spent-start,
                                   recalled=model.activity.transferred,
                                   expressions={k: v["expr"] for k, v in snapshot(model).items() if k in chosen})
        assert pickle.dumps(ag) == snap
        checkpoints[str(t)] = checkpoint
    return dict(seed=seed, checkpoints=checkpoints)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(311, 323)))
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/capability/operand_access.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(run, args.seeds))
    summary = {}
    for age in ("96", "340"):
        group = [r["checkpoints"][age] for r in rows]
        record = {"first_solved": sum(r["first_mae"] < .05 for r in group)}
        for arm in ("shared", "private"):
            record[arm] = dict(solved=sum(r[arm]["mae"] < .05 for r in group),
                               mae=mean(r[arm]["mae"] for r in group),
                               cost=mean(r[arm]["cost"] for r in group),
                               reused=sum(r[arm]["recalled"] > 0 for r in group))
        summary[age] = record
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False), encoding="utf-8")
    print(summary)
