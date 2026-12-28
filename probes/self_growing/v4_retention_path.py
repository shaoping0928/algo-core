"""Follow R2 divergence and disable just the reviewed computations at frozen evaluation.

Run with python -m probes.self_growing.v4_retention_path. The masked arm must
have the same entire training trace as the unmasked arm. It cannot remove what
other learners already learned in a different training history.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from probes.self_growing import v4_retention_comparison as comparison


class _Trajectory(comparison._Trace):
    mask = False
    records = None

    def __init__(self, agent, mode, task):
        super().__init__(agent, mode, task)
        self.rows = []
        self.records[agent.kernel.ledger.stream] = self.rows
        self.edit_row = None

    def edit(self, port, **kwargs):
        g = self.agent.graph
        pool = [*g.shadow_nodes(port).values(), *g.memory.shadow_policies(port).values()]
        review = [n for n in pool if n.origin_ref.lane == "review"]
        action, proposal = super().edit(port, **kwargs)
        self.edit_row = dict(action=action, pool=len(pool), review=len(review),
                             plasticity=kwargs.get("plasticity"),
                             expression=proposal.canonical_key if proposal else None)
        return action, proposal

    def settle(self, fr, *args, **kwargs):
        self.edit_row = None
        result = super().settle(fr, *args, **kwargs)
        self.rows.append(dict(step=fr.step, prediction=fr.formal_preds["y"],
                              chosen=fr.chosen_nodes["y"], edit=self.edit_row))
        return result

    def preview(self, obs):
        if not self.mask:
            return super().preview(obs)
        kernel = self.agent.kernel
        permitted = kernel.permitted
        with patch.object(kernel, "permitted", lambda n: n.origin_ref.lane != "review" and permitted(n)):
            return super().preview(obs)


def _run(seed, mode, snapshot):
    _Trajectory.mask = mode == "masked"
    _Trajectory.records = {}
    with patch.object(comparison, "_Trace", _Trajectory):
        data = comparison._run("mixed", seed, "0" if mode == "off" else "1", snapshot)
    return {arm: (row, _Trajectory.records[f"r2_mix_{arm}_{seed}"]) for arm, row in data.items()}


def _compare(off, on, masked):
    a, x = off
    b, y = on
    c, z = masked
    for key in b["trace_sha256"]:
        if key.startswith("train") or key == "eval_inputs":
            if b["trace_sha256"][key] != c["trace_sha256"][key]:
                raise RuntimeError(f"Mask changed {key}")
    if y != z or len(x) != len(y) or a["trace_sha256"]["train_inputs"] != b["trace_sha256"]["train_inputs"]:
        raise RuntimeError("Incompatible histories")

    def first(key):
        for old, new in zip(x, y):
            if key(old) != key(new):
                return dict(off=old, on=new)

    return dict(off=a["test_mae"], on=b["test_mae"], masked=c["test_mae"],
                identical_eval=b["trace_sha256"]["eval_predictions"] == c["trace_sha256"]["eval_predictions"],
                first_action=first(lambda r: (r["edit"] or {}).get("action")),
                first_proposal=first(lambda r: bool((r["edit"] or {}).get("expression"))),
                first_prediction=first(lambda r: r["prediction"]),
                promoted=b["retention"].get("promoted", 0), chosen=b["retention"].get("chosen", 0),
                trace_sha256=b["trace_sha256"])


def main():
    os.environ["PYTHONHASHSEED"] = "0"
    snapshot = comparison.tasks._core_snapshot(comparison.tasks._load_base_core())
    sources = comparison._sources()
    seeds, modes = (10, 11), ("off", "on", "masked")
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = {(s, m): pool.submit(_run, s, m, snapshot) for s in seeds for m in modes}
        runs = {key: future.result() for key, future in jobs.items()}
    if sources != comparison._sources():
        raise RuntimeError("Source changed during comparison")
    rows = {s: {a: _compare(*(runs[s, m][a] for m in modes)) for a in runs[s, "on"]} for s in seeds}
    path = comparison.tasks.ROOT / "results/self_growing/v4_retention_path.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(rows=rows, source_sha256=sources,
                                    core_sha256=hashlib.sha256(snapshot).hexdigest()),
                               indent=2, allow_nan=False), encoding="utf8")
    for seed, arms in rows.items():
        for arm, row in arms.items():
            print(seed, arm, row["off"], row["on"], row["masked"], row["identical_eval"])


if __name__ == "__main__":
    main()
