"""Paired online training and frozen control evaluation on the project's four environments.

Run with single-threaded BLAS, e.g. python -m probes.real_forecast_experience.
Both arms issue two forecasts. Only the learned override of the EMA differs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
import json
from pathlib import Path
import pickle
from statistics import mean
import time

from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from probes.multitask_standalone_self_interface import EVAL_SEEDS, TASKS, TRAIN_FRAMES, _random_baseline


def train(task, seed, learn, frames, out):
    started = time.monotonic()
    spec = TASKS[task]
    arm = "learned" if learn else "ema"
    name = f"{task}_{seed}_{arm}"
    runtime = SelfInterfaceRuntime(forecast_choice=True, forecast_experience=learn)
    controller = OnlineSelfController(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                                      seed=seed, update_mode="online")
    training = controller.train(spec["factory"](seed), total_frames=frames, runtime=runtime,
                                max_episode_steps=spec["cap"], seed=seed)
    info = training.pop("runtime")
    rows = training.pop("episode_rows")
    gate = info.get("forecast_experience", {})
    if (training["frames"] != frames or info["paired_forecasts"] != frames
            or info["failures"] or runtime.interface.residuals.pending
            or learn and gate["pairs"] != frames or not controller.model.ready):
        raise RuntimeError(f"Invalid training run: {name}, {info}")
    actions = [frame.action for frame in controller.replay]
    if len(actions) != frames:
        raise RuntimeError("Incomplete action history")
    # Store a standalone inference snapshot. Evaluation does not consult training
    # replay or update the controller or selector in the held-out worlds.
    snapshot = copy(controller)
    snapshot.replay = type(controller.replay)(maxlen=controller.replay.maxlen)
    with (out / (name + ".pkl")).open("wb") as f:
        pickle.dump((snapshot, runtime.forecast_gate), f, protocol=pickle.HIGHEST_PROTOCOL)
    peaks = {}

    def factory(world):
        env = spec["factory"](world)
        if task == "mountaincar":
            step = env.step

            def record(action):
                peaks[world] = max(peaks.get(world, env.position), env.position)
                value = step(action)
                peaks[world] = max(peaks[world], env.position)
                return value

            env.step = record
        return env

    score = controller.evaluate(factory, seeds=EVAL_SEEDS, max_steps=spec["cap"])
    if peaks:
        for row in score["rows"]:
            row["peak_position"] = peaks[row["seed"]]
        score["mean_peak_position"] = mean(peaks.values())
    if controller.online_updates != training["online_updates"]:
        raise AssertionError("evaluation changed training counters")
    result = dict(task=task, arm=arm, seed=seed, training=training,
                  reward_sum=sum(row["reward"] for row in rows), runtime=info,
                  frozen_linear=controller.linear_dynamics, evaluation=score,
                  events=dict(Counter(e["action"] for e in gate.get("events", ()))),
                  train_actions=actions, seconds=round(time.monotonic() - started, 2))
    (out / (name + ".json")).write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    return result


def summarize(task, pairs):
    data = {"random": _random_baseline(task), "seeds": []}
    for old, new in pairs:
        diffs = [i for i, (a, b) in enumerate(zip(old["train_actions"], new["train_actions"], strict=True))
                 if a != b]
        data["seeds"].append(dict(seed=old["seed"], action_differences=len(diffs),
                                  first_difference=diffs[0] if diffs else None,
                                  ema=old["evaluation"]["mean_steps"],
                                  learned=new["evaluation"]["mean_steps"]))
    for arm, group in zip(("ema", "learned"), zip(*pairs), strict=True):
        worlds = [r for run in group for r in run["evaluation"]["rows"]]
        stats = dict(steps=mean(r["steps"] for r in worlds),
                     at_cap=sum(r["steps"] == TASKS[task]["cap"] for r in worlds),
                     passed=mean(r["passed"] for r in worlds), worlds=len(worlds),
                     linear_at_end=sum(r["frozen_linear"] for r in group),
                     changed_suggestions=sum(r["runtime"].get("forecast_experience", {}).get(
                         "changed_suggestions", 0) for r in group),
                     matched=sum(r["runtime"]["paired_forecasts"] for r in group))
        if task == "mountaincar":
            stats["successes"] = sum(r["passed"] > 0 for r in worlds)
            stats["mean_peak_position"] = mean(r["peak_position"] for r in worlds)
        data[arm] = stats
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--frames", type=int, default=TRAIN_FRAMES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/self_interface/forecast_real_5000"))
    args = parser.parse_args()
    if not 1 <= args.frames <= TRAIN_FRAMES or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct training seeds and a budget within the action history capacity")
    if set(args.seeds).intersection(EVAL_SEEDS) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Use unique tasks and separate training and evaluation seeds")
    args.out.mkdir(parents=True, exist_ok=False)
    runs = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train, task, seed, learn, args.frames, args.out)
                for seed in args.seeds for task in args.tasks for learn in (False, True)]
        for f in as_completed(jobs):
            row = f.result()
            key = (row["task"], row["seed"], row["arm"])
            runs[key] = row
            print(*key, row["evaluation"]["mean_steps"], row["seconds"], flush=True)
    summary = {t: summarize(t, [(runs[t, s, "ema"], runs[t, s, "learned"]) for s in args.seeds])
               for t in args.tasks}
    report = dict(frames=args.frames, training_seeds=args.seeds, eval_seeds=EVAL_SEEDS, tasks=summary)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
