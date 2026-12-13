"""Check matched shadow forecasts offline in deterministic benchmark adapters.

No policy or learner sees these alternative trajectories. Reconstruct the
original projection from the same preceding fit window, never future rows.
"""
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from core.arch import StageBridge
from probes.architecture_cross_task_regression import CAPS, _factory
from probes.check_exit_conditions import advance_fit


def check(trace, memory):
    task = trace["task"]
    factory = _factory(task, CAPS[task])
    frames = memory["frames"]
    results = []
    fit_stop = 0
    bridge = StageBridge(reward_mode="first", rule_memory="rule_memory" in trace["rounds"][0],
                         partition_memory="partition_memory" in trace["rounds"][0])
    for p in memory["passages"]:
        s = p["settlement"]
        c = s and s["contrast"]
        if not c or c["status"] != "matched":
            continue
        origin = p["first"] - frames[p["first"]]["step"]
        start = origin + c["step"]
        stop = start // 500 * 500
        if stop != fit_stop:
            advance_fit(bridge, memory, fit_stop, stop, rewards=True)
            fit_stop = stop
        bridge.demand = bridge.plan_stage(p["source"])
        key = bridge._route(p["source"], s["target"], s["factor"], s["above"],
                            s["magnitude"], s["threshold"], s.get("pre_exit", False),
                            bridge.demand.condition)
        assert all(s.get(k, False if k == "pre_exit" else None) == v for k, v in key._asdict().items())
        assert bridge.demand.threshold == s["threshold"] and bridge.demand.factor_id == s["factor"]
        assert (bridge.demand.above, bridge.demand.magnitude) == (s["above"], s["magnitude"])
        for alternative in c["alternatives"]:
            env = factory(trace["seed"] + p["episode"])
            obs = env.reset()
            for f in frames[origin:start]:
                obs, _, _ = env.step(f["action"])
            np.testing.assert_allclose(obs, frames[start]["before"])
            difference = hit = None
            for j, a in enumerate(c["controls"]):
                obs, _, done = env.step(alternative if j == 0 else a)
                states = np.array([frames[start+j]["after"], obs])
                values = bridge.factor_values(states)
                if difference is None and not np.isclose(*values, atol=1e-7, rtol=1e-6):
                    difference = j + 1
                actual, peer = bridge.factor_satisfied(states)
                assert actual == (j+1 == len(c["controls"]))
                if hit is None and peer:
                    hit = j + 1
                if done:
                    break
            results.append(dict(start=start, peer=alternative, predicted=c["first_difference"],
                                observed=difference, hit=hit, horizon=len(c["controls"]),
                                truncated=j+1 < len(c["controls"])))
    return results


if __name__ == "__main__":
    root = Path(os.environ.get("LEARNING_TRACE_DIR", "results/learning_trace_contrast"))
    for f in sorted(root.glob("*/trace.json")):
        rows = check(json.loads(f.read_text(encoding="utf8")),
                     json.loads(f.with_name("memory.json").read_text(encoding="utf8")))
        f.with_name("action_check.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        print(f.parent.name, Counter((r["predicted"], r["observed"], r["hit"], r["truncated"])
                                    for r in rows))
