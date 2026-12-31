"""Separate planning depth, boundary rules and value in the V2 recheck.

Run after probes.flappy_v2_recheck, with the same trusted local checkpoints.
Each job starts from a fresh pickle and changes only one inference setting.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import pickle
from statistics import mean

from probes.flappy_v2_recheck import REV, ROOT, archived_source, historical_runtime

CAP = 500
ARMS = ("short", "no_boundary", "no_value")


def trial(seed, world, arm):
    with (ROOT / f"results/stream_off_s{seed}/flappy/r010.pkl").open("rb") as f:
        system = pickle.load(f)
    planner = system.policy.planner
    assert planner is system.planner and system.value is system.policy.value
    assert (planner.horizon, planner.max_horizon, planner.beam_width) == (12, 24, 64)
    assert system.env_factory(world).lag == 3
    system.config = replace(system.config, max_episode_steps=CAP)
    rules = system.value._boundary_rules.rules_
    if arm == "short":
        # The first three frames already have commands in the delay queue.
        planner.horizon = planner.max_horizon = 8
    elif arm == "no_boundary":
        assert rules and not system.value._doom_rules.rules_
        system.value._boundary_rules = None
    elif arm == "no_value":
        assert planner.value_weight == .01
        planner.value_weight = 0.
    else:
        raise ValueError(arm)
    steps = int(system.evaluate(worlds=1, seed_base=world)["mean_steps"])
    return dict(seed=seed, world=world, arm=arm, steps=steps, original_rule_count=len(rules))


def main():
    folder = ROOT / "results/self_interface"
    baseline = json.loads((folder / "flappy_v2_recheck.json").read_text(encoding="utf8"))
    assert baseline["revision"] == REV and len(baseline["rows"]) == 24
    original = {(r["seed"], r["env_seed"]): min(CAP, r["steps"]) for r in baseline["rows"]}
    assert set(original) == {(s, w) for s in range(3) for w in range(9100, 9108)}
    rows = []
    with archived_source() as temp:
        with ProcessPoolExecutor(max_workers=6, initializer=historical_runtime,
                                 initargs=(temp,)) as pool:
            jobs = [pool.submit(trial, s, w, a) for a in ARMS
                    for w in range(9100, 9108) for s in range(3)]
            for future in as_completed(jobs):
                rows.append(future.result())
                if len(rows) % 12 == 0:
                    print(len(rows), "completed", flush=True)
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["world"]))
    for r in rows:
        r["baseline"] = original[r["seed"], r["world"]]
    summary = {"original": baseline["summary"][str(CAP)]}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        steps = [r["steps"] for r in group]
        summary[arm] = dict(mean_steps=mean(steps), reached_cap=steps.count(CAP),
                            better=sum(r["steps"] > r["baseline"] for r in group),
                            worse=sum(r["steps"] < r["baseline"] for r in group),
                            by_seed=[mean(r["steps"] for r in group if r["seed"] == s) for s in range(3)])
    print(summary)
    (folder / "flappy_v2_ablation.json").write_text(json.dumps(
        dict(revision=REV, cap=CAP, summary=summary, rows=rows), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
