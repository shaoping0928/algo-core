"""New-stack side of the fair legacy/new Flappy comparison.

Same worlds as the legacy runner: training seed 100, eval seeds 200..219
(env seed = eval_seed * 10000), cap 2000. Usage:
    python -m probes.flappy_fair_new LAG FRAMES ROUNDS
"""
import json
import sys
from pathlib import Path

import numpy as np

import probes.architecture_flappy_compare as cmp

lag, frames, rounds = (int(v) for v in sys.argv[1:4])
cmp.LAG = lag
system, trained = cmp._run_search(frames, rounds, 8, 64)
seeds = tuple(range(200, 220))
evals = [cmp.play(system, s * 10000) for s in seeds]
fs = [e["frames"] for e in evals]
ps = [e["passes"] for e in evals]
report = {
    "stack": "new_search", "lag": lag, "train_frames": int(trained),
    "mean_frames": float(np.mean(fs)), "median_frames": float(np.median(fs)),
    "mean_passes": float(np.mean(ps)), "max_frames": int(max(fs)),
    "frames": fs, "passes": ps,
}
out = cmp.ROOT / "results" / ("fair_new_lag%d_%d.json" % (lag, frames))
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k not in ("frames", "passes")}))
