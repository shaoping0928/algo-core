"""Audit horizon, observability and concept validation on live Flappy traces.

python -m probes.flappy_concept_trace
Replicates the property audit, then varies episode limit, action history and
horizon. All task counters and least-squares analyses stay outside the learner.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch.world import ConnectedWorld
from core.legacy.env.flappy import BIRD_X
from probes import property_concept_audit as audit


def expression(graph, key):
    node = graph.nodes[key]
    if node["op"] == "input":
        return "x" + str(node["value"])
    if not node["children"]:
        return (node["op"], node["value"])
    return (node["op"], *(expression(graph, c) for c in node["children"]))


def stage_after_fit(system):
    shadow = system.stage_entry_shadow
    trial = shadow.checking
    trials = []
    for source, record in shadow.report.get("validation", {}).items():
        split = trial.forecasts[source].expanded
        offset = split.column - 4 * trial.detector._obs_dim
        block, index = divmod(offset, len(trial.graph.roots))
        term = expression(trial.graph, trial.graph.roots[index])
        trials.append(dict(source=str(source), phase="entry" if block == 0 else "previous",
                           term=term, threshold=split.threshold, validation=record))
    return dict(history_width=system.world.active_history_dim, trials=trials,
                test={str(k): v for k, v in shadow.report.get("test", {}).items()})


def replay(rounds, seed):
    """Identical held-out transitions for every feature set. No refits on test."""
    xs, ys, train, test = [], [], [], []
    for i, rows in enumerate(rounds):
        recent = []
        for r in rows:
            if r.step == 0:
                recent = []
                previous = np.zeros_like(r.obs)
            assert list(r.history) == recent[:len(r.history)]
            xs.append([1., *r.obs, *previous, r.action, *(recent + [0.] * 5)[:5]])
            ys.append(r.next_obs)
            train.append(i == 0 and not r.signal.done)
            test.append(i > 0 and "rule_feedback" in r.info)
            previous = r.obs
            recent = [r.action] + recent[:4]
    x, y = np.array(xs), np.array(ys)
    base = x.shape[1] - 5
    term = x[:, 2] * x[:, 3]

    def score(features):
        coefs = np.linalg.lstsq(features[train], y[train], rcond=None)[0]
        mse = ((features[test] @ coefs - y[test])**2).mean(axis=0)
        return dict(mean=mse.mean(), per_coordinate=mse.tolist())

    by_history = {}
    for k in range(6):
        columns = x[:, :base+k]
        by_history[k] = dict(raw=score(columns), product=score(np.column_stack((columns, term))))
    shuffled = x[:, :base+3].copy()
    rng = np.random.default_rng(seed)
    for mask in (train, test):
        shuffled[mask, -1] = rng.permutation(shuffled[mask, -1])
    return dict(fit=sum(train), test=sum(test), by_previous_actions=by_history,
                shuffled_third=score(shuffled))


def run(job):
    seed, (cap, history, horizon) = job
    config, trace, step = audit.SystemConfig, audit.trace_round, ConnectedWorld.step
    rounds, stages, current, facts = [], [], [], []

    def configure(**kwargs):
        return config(**dict(kwargs, max_episode_steps=cap, max_history=history, horizon=horizon))

    def measure(env, action):
        world = env.world
        passed = world.passed
        old = world.pipes[0][0] - BIRD_X
        result = step(env, action)
        dx = old - world.speed
        facts.append((abs(dx) < .06, old > -.06 >= dx and not result[2],
                      world.passed - passed, abs(dx)))
        return result

    def capture(system):
        if current:
            stages.append(stage_after_fit(system))
        current[:] = [system]
        with patch.object(ConnectedWorld, "step", measure):
            rows, log = trace(system)
        rounds.append(rows)
        return rows, log

    with patch.object(audit, "SystemConfig", configure), patch.object(audit, "trace_round", capture):
        report = audit.run(("Flappy", seed, 4, None))
    stages.append(stage_after_fit(current[0]))
    for phase, following in zip(stages, stages[1:]):
        tests = following["test"]
        for trial in phase["trials"]:
            result = tests.get(trial["source"])
            if result and result["fitted"] == trial["validation"]["fitted"]:
                trial["test"] = result
    for phase in stages:
        del phase["test"]

    rows = [r for batch in rounds for r in batch]
    assert len(rows) == len(facts)
    official = [item for log in report["rounds"] for item in log["official"]]
    feedback = [r.info["rule_feedback"] for r in rows if "rule_feedback" in r.info]
    exposure = dict(episodes=sum(r.step == 0 for r in rows), frames=len(rows),
                    max_length=max(r.step+1 for r in rows),
                    reached_cap_alive=sum(r.step+1 == cap and not r.signal.done for r in rows),
                    nearest=min(f[3] for f in facts),
                    contact_episodes=len({r.episode for r, f in zip(rows, facts) if f[0]}),
                    contact_frames=sum(f[0] for f in facts),
                    cleared_band_alive=sum(f[1] for f in facts), passed=sum(f[2] for f in facts))
    return dict(seed=seed, cap=cap, history=history, horizon=horizon,
                exposure=exposure, stages=stages, official=official,
                counts=report["counts"], replay=replay(rounds, seed),
                background_mse=np.mean([f["baseline_mse"] for f in feedback]))


if __name__ == "__main__":
    arms = [(60, 2, 3), *product((240,), (2, 5), (3, 6))]
    with ProcessPoolExecutor(max_workers=12) as pool:
        data = list(pool.map(run, product((7301, 12101, 12301), arms)))
    out = Path("results/feedback_integrity/rule_context/flappy_concept_trace.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(data, default=lambda x: x.item(), allow_nan=False, indent=2),
                   encoding="utf8")
    for row in data:
        print(row["seed"], row["cap"], row["history"], row["horizon"],
              row["exposure"], row["background_mse"])
