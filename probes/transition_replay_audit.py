"""Compare chronological replay policies on the same real training streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from core.arch import SystemConfig, build_search_system
from probes.architecture_aggregation_signal_audit import _make_env
from probes.learning_quality_audit import BitsWorld, CONTROL_TASKS, RandomActions, SEEDS, control_run


PHYSICAL = ("cartpole_lag2", "flappy", "pendulum")


def offset_run(seed, adaptive, offset, *, online=False, restore=None, policy=False):
    """Change an action's effect partway through round four without a cue."""
    order = np.random.default_rng(seed+300).permutation(4)
    target = int(np.flatnonzero(order == 3)[0])

    class Shift(BitsWorld):
        def __init__(self, episode_seed):
            super().__init__(episode_seed, "choice", order)
            self.clock = 256 * (episode_seed - seed)

        def step(self, action):
            self.reverse = self.clock >= 3*256 + offset and (restore is None or self.clock < 3*256 + restore)
            self.clock += 1
            return super().step(action)

    cfg = SystemConfig(seed=seed, horizon=1, max_history=0, gamma=.5,
                       max_episode_steps=256, steps_per_round=256)
    system = build_search_system(Shift, cfg, concept_growth=True, node_circuit_gpu=False,
                                 adaptive_replay=adaptive, online_transition=online, step_stride=1, n_trees=8)
    system.behavior = RandomActions(seed)
    rows, timeline, trace = [], [], []

    class TracedPolicy:
        def act(self, state, history):
            action = system.policy.act(state, history)
            states = np.repeat(state.as_array()[None], 2, axis=0)
            predicted = system.world.predict_batch(states, np.arange(2), [history]*2)
            trace.append(dict(state=states[0].tolist(), action=int(action),
                              predictions=predicted[:, target].tolist()))
            return action

    for _ in range(7):
        system.begin_training_round()
        if policy and len(rows) == 3*256:
            system.behavior = TracedPolicy()
        trace.clear()
        rows.extend(system.collect_round())
        frames = system.experience_tree.frames[-256:]
        errors = [f.step for f in frames if f.prediction is not None and
                  (f.prediction[target] > 0) != (f.after[target] > 0)]
        system.fit(rows)
        concepts = system.world.concepts
        timeline.append(dict(errors=errors, roots=len(concepts.roots) if concepts else 0,
                             recorded=sum(f.prediction is not None for f in frames),
                             replay=system.world.replay_gate.report if adaptive else None))
        if online:
            learner = system.world.replay_gate.online
            timeline[-1].update(checks=learner.checks, events=list(learner.events))
        if trace:
            timeline[-1]["trace"] = [dict(record, observed=f.after[target])
                                     for f, record in zip(frames, trace)]
        timeline[-1].update(reward=sum(f.reward for f in frames), target=target,
                            retained=system.world.retained[0] if system.world.retained else [],
                            actions=[f.action for f in frames],
                            misses=[f.step for f in frames if not f.reward])
    return dict(seed=seed, adaptive=adaptive, offset=offset, rows=timeline, online=online,
                restore=restore, policy=policy)


def run(job):
    task, seed, adaptive = job
    online = adaptive == "online"
    adaptive = bool(adaptive)
    if task in ("policy", "recovery", "stationary", "policy_stable", "policy_shift"):
        stable = task in ("stationary", "policy_stable")
        onset, end = (37, 169) if task == "policy_shift" else (64, 192)
        return offset_run(seed, adaptive, 4096 if stable else onset, online=online,
                          restore=None if stable else end, policy=task.startswith("policy"))
    if task.startswith("offset_"):
        return offset_run(seed, adaptive, int(task.split("_")[1]), online=online)
    if task not in PHYSICAL:
        underlying = {"return": "reverse", "choice_return": "choice"}
        switches = [False]*3 + [True]*5 + [False]*4 if task in underlying else None
        result = control_run(underlying.get(task, task), seed, adaptive_replay=adaptive,
                             reversals=switches)
        result.update(task=task, adaptive=adaptive)
        return result
    cfg = SystemConfig(seed=seed, convergence_validation_worlds=1, rounds=2, steps_per_round=256,
                       max_episode_steps=128, horizon=4, experience_tree=True)
    system = build_search_system(lambda s: _make_env(task, s), cfg, adaptive_replay=adaptive,
                                 online_transition=online,
                                 node_circuit_gpu=False, concept_growth=True, step_stride=1,
                                 beam_width=8, n_trees=8)
    system.run()
    ev = system.evaluate(worlds=4, seed_base=35000, details=True)
    return dict(task=task, seed=seed, adaptive=adaptive, evaluation=ev,
                events=list(system.world.replay_gate.online.events) if online else None,
                replay=system.world.replay_gate.report if adaptive else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/transition_replay"))
    parser.add_argument("--online", action="store_true", help="Compare batch and within-round updates")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--tasks", nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shared = (*PHYSICAL, "offset_64", "offset_128", "offset_224")
    online = ("offset_0", "policy", "recovery", "stationary", *shared)
    batch = ("return", "choice_return", *CONTROL_TASKS, *shared)
    tasks = args.tasks or (online if args.online else batch)
    if args.online and any(t in CONTROL_TASKS or t in ("return", "choice_return") for t in tasks):
        parser.error("Batch-only task requested in online comparison")
    jobs = [(task, seed, adaptive) for task in tasks
            for seed in args.seeds for adaptive in ((True, "online") if args.online else (False, True))]
    with ProcessPoolExecutor(args.workers) as pool:
        for job, result in zip(jobs, pool.map(run, jobs)):
            task, seed, adaptive = job
            mode = "online" if adaptive == "online" else ("adaptive" if adaptive else "base")
            path = args.out / f"{task}_{seed}_{mode}.json"
            path.write_text(json.dumps(result, allow_nan=False, indent=2))
            print(path, flush=True)


if __name__ == "__main__":
    main()
