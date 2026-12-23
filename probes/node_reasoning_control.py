"""Paired control runs with frozen shadow forecasts.

Run python -m probes.node_reasoning_control with single-threaded BLAS.
MSE is averaged over observation coordinates and then over issued frames.
Positive gain means lower prediction loss. Neither arm deploys the shadow.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from math import fsum
from pathlib import Path
import pickle

from core.arch import NodeReasoningConfig, PointMassGoal, SystemConfig, build_search_system, connect_world
from core.legacy.env.cartpole_env import DelayedCartPole


TASKS = ("PointMassGoal", "DelayedCartPole")
GROUPS = {"initial": (18701, 21101), "new": (30101, 30201, 30301, 30401)}
OFFSET = 9_300_000
WORLDS = 8
TRAIN = dict(rounds=3, steps_per_round=224, max_episode_steps=96, epsilon=.4, horizon=6,
             max_history=5, replay_size=2048, experience_tree=True, stage_search=True,
             convergence_validation_worlds=1)
SEARCH = dict(step_stride=1, beam_width=6, n_trees=4, ensemble_rounds=1, node_circuit_gpu=False)


class RecordedWorld:
    """Capture real evaluation steps without changing any model methods."""
    def __init__(self, env, seed, trace):
        self.env, self.seed, self.trace = env, seed, trace
        self.obs_dim, self.action_space = env.obs_dim, env.action_space

    def reset(self):
        obs = self.env.reset()
        self.trace.append((self.seed, tuple(obs)))
        return obs

    def step(self, action):
        obs, signal, done = self.env.step(action)
        self.trace.append((action, tuple(obs), signal, done))
        return obs, signal, done


def train(task, seed, enabled):
    """Run with the default on/off switch or a specific shadow configuration."""
    trace = None

    def factory(world):
        env = (PointMassGoal(seed=world, cap=30) if task == "PointMassGoal" else
               connect_world(DelayedCartPole(seed=world, lag=2, cap=96), action_space=(0, 1), lag=0))
        return env if trace is None else RecordedWorld(env, world, trace)

    reasoning = enabled if isinstance(enabled, NodeReasoningConfig) else (
        NodeReasoningConfig() if enabled else None)
    cfg = SystemConfig(seed=seed, node_reasoning=reasoning, **TRAIN)
    system = build_search_system(factory, cfg, **SEARCH)
    rounds = system.run()
    brain = system.node_reasoning
    frozen = pickle.dumps(brain)
    trace = []
    metrics = system.evaluate(worlds=WORLDS, seed_base=OFFSET + seed, details=True)
    if frozen != pickle.dumps(brain):
        raise AssertionError("evaluation changed the learning state")
    return system, rounds, trace, metrics


def pair(job):
    task, seed = job
    base, rounds, steps, metrics = train(task, seed, False)
    system, new_rounds, new_steps, result = train(task, seed, True)
    scores = result.pop("node_reasoning")
    frames = system.experience_tree.frames
    checks = dict(training_frames=frames == base.experience_tree.frames,
                  training_metrics=rounds == new_rounds, evaluation_trace=steps == new_steps,
                  evaluation_metrics=metrics == result,
                  full_coverage=scores["predictions"] == sum(result["world_steps"]))
    if not all(checks.values()):
        raise AssertionError((task, seed, checks))
    result.pop("stage_events", None)
    brain = system.node_reasoning
    return dict(task=task, seed=seed, checks=checks, frames=len(frames),
                issued=brain.clock, events=list(brain.events),
                active={i: str(s.proposal.expression) for i, s in brain.studies.items()
                        if s.policy is not None},
                evaluation=result, node_reasoning=scores)


def summary(runs):
    rows = [r["node_reasoning"] for r in runs]
    n = sum(row["predictions"] for row in rows)
    baseline, shadow = (fsum(r["predictions"] * r[key] for r in rows) / n
                        for key in ("baseline_mse", "mse"))
    return dict(predictions=n, changed=sum(r["changed"] for r in rows),
                baseline_mse=baseline, mse=shadow, gain=baseline-shadow,
                relative_gain=(baseline-shadow)/baseline if baseline else None,
                improved_seeds=sum(r["mse"] < r["baseline_mse"] for r in rows),
                events=Counter(e["action"] for r in runs for e in r["events"]))


def main():
    jobs = [(task, seed) for seeds in GROUPS.values() for task in TASKS for seed in seeds]
    with ProcessPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(pair, jobs))
    report = dict(training=TRAIN, search=SEARCH, config=asdict(NodeReasoningConfig()),
                  eval_seed_offset=OFFSET, eval_worlds=WORLDS, groups={})
    for label, seeds in GROUPS.items():
        group = report["groups"][label] = {}
        for task in TASKS:
            runs = [r for r in pairs if r["task"] == task and r["seed"] in seeds]
            group[task] = dict(runs=runs, summary=summary(runs))
            print(label, task, group[task]["summary"])
    output = Path("results/learning_trace/node_reasoning_control.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
