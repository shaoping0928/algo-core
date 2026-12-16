"""Audit selected forecasts against committed trajectories, without changing decisions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from probes.architecture_learning_trace import trace_system


HORIZONS = (1, 2, 4, 8, 12)


def audit(frames, issued, bridge, counts, examples):
    """Score the original demand before the next fit changes its feature basis."""
    assert len(issued) == len(frames)
    start = previous = current = 0
    for i, (f, (demand, path)) in enumerate(zip(frames, issued)):
        if not i or f.episode != frames[i - 1].episode:
            start = previous = current = i
        elif frames[i - 1].cut:
            previous, current = current, i
        assert f.step == i - start
        if demand is None or not path or path[0][0] != f.action:
            continue
        n = min(len(path), HORIZONS[-1], len(frames) - i)
        while n and frames[i + n - 1].episode != f.episode:
            n -= 1
        # Only completed transitions inside the original query window can be sources.
        history = frames[max(previous, i - 32):i]
        observed = frames[i:i + n]
        past = bridge.test_demand(demand, np.asarray([v.before for v in history] + [f.before]))
        past_after = past[1:]  # Continuous prefix ending at the current observation.
        actual = bridge.test_demand(demand, np.asarray([v.after for v in observed]))
        predicted = bridge.test_demand(demand, np.asarray([p[1] for p in path[:n]]))
        actions = tuple(p[0] for p in path[:n])
        executed = tuple(v.action for v in observed)
        for h in HORIZONS:
            row = counts[h]
            row["issued"] += 1
            if h > n:
                row["missing"] += 1
                continue
            same = executed[:h] == actions[:h]
            group = "aligned" if same else "changed"
            row[group] += 1
            error = actual[h - 1] != predicted[h - 1]
            row[group + "_errors"] += int(error)
            row[group + "_hold_errors"] += int(actual[h - 1] != past[-1])
            row[group + "_reach_errors"] += int(actual[:h].any() != predicted[:h].any())
            if not same:
                continue
            crossed = any(v.cut for v in observed[:h - 1])
            row["crossed"] += int(crossed)
            row["crossed_errors"] += int(crossed and error)
            # A crude observable rule: match entry condition and the planned controls.
            # Future factual labels are used exclusively below for scoring.
            matches = [j for j in range(len(history) - h + 1)
                       if past[j] == past[-1] and
                       tuple(v.action for v in history[j:j+h]) == actions[:h]]
            answers = {bool(past_after[j+h-1]) for j in matches}
            row["ambiguous"] += int(len(answers) > 1)
            if len(answers) == 1:
                answer = next(iter(answers))
                kind = "single" if len(matches) == 1 else "multiple"
                row["unanimous"] += 1
                row["fixed"] += int(error and answer == actual[h-1])
                row["broken"] += int(not error and answer != actual[h-1])
                row[kind] += 1
                row[kind + "_fixed"] += int(error and answer == actual[h-1])
                row[kind + "_broken"] += int(not error and answer != actual[h-1])
            if error and str(h) not in examples:
                examples[str(h)] = dict(
                    episode=f.episode, step=f.step, factor=int(demand.factor_id),
                    controls=actions[:h], crossed=crossed, initial=bool(past[-1]),
                    predicted=predicted[:h].tolist(), actual=actual[:h].tolist(),
                    sources=[dict(step=history[j].step, result=bool(past_after[j+h-1]))
                             for j in matches])


def run(job):
    task, seed, rounds = job
    system = trace_system(task, seed)
    cfg, bridge = system.config, system.stage_bridge
    counts = {h: Counter() for h in HORIZONS}
    examples, replay, paths, issued = {}, [], [], []
    act = system.behavior.act

    def capture(state, history):
        demand = bridge.demand
        paths.clear()
        action = act(state, history=history)
        issued.append((demand, paths[-1] if paths else ()))
        return action

    demands = 0
    with patch.object(system.behavior, "act", capture), patch.object(
            system.planner, "selected_path_sink", paths.append):
        for r in range(rounds):
            issued.clear()
            system.begin_training_round()
            system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**r)
            batch = system.collect_round()
            demands += sum(d is not None for d, _ in issued)
            audit(system.experience_tree.frames[-len(batch):], issued, bridge, counts, examples)
            replay = (replay + batch)[-cfg.replay_size:]
            system.fit(replay)
    for row in counts.values():
        assert row["issued"] == row["aligned"] + row["changed"] + row["missing"]
    return dict(task=task, seed=seed, rounds=rounds, demands=demands,
                horizons=counts, first_aligned_error=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[301, 302, 303])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/stage_recall/horizons.json"))
    args = parser.parse_args()
    jobs = [(t, s, args.rounds) for t in ("flappy", "pendulum", "cartpole_lag2")
            for s in args.seeds]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for h in HORIZONS:
        print(h, dict(sum((r["horizons"][h] for r in results), Counter())))
