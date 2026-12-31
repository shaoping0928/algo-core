"""Combine two matched five-seed runs and verify the saved MountainCar models."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle
from statistics import mean

from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from probes.real_forecast_experience import EVAL_SEEDS, TASKS, summarize

ROOT = Path(__file__).resolve().parents[1] / "results/self_interface"
BATCHES = ("forecast_real_5000", "forecast_real_5000_s5_9")
CHECK_WORLDS = tuple(range(12000, 12100))
ARMS = ("ema", "learned")


def paths(task, seed, arm):
    return ROOT / BATCHES[seed // 5] / f"{task}_{seed}_{arm}"


def load(task, seed, arm):
    row = json.loads(paths(task, seed, arm).with_suffix(".json").read_text(encoding="utf8"))
    assert (row["task"], row["seed"], row["arm"]) == (task, seed, arm)
    assert row["training"]["frames"] == 5000
    assert tuple(r["seed"] for r in row["evaluation"]["rows"]) == EVAL_SEEDS
    return row


def verify(key):
    task, seed, arm = key
    row = load(*key)
    # Only consume snapshots created by this experiment in this workspace.
    with paths(*key).with_suffix(".pkl").open("rb") as f:
        controller, gate = pickle.load(f)
    assert controller.model.ready and not controller.replay
    assert (gate is not None) == (arm == "learned")
    spec = TASKS[task]
    score = controller.evaluate(spec["factory"], seeds=EVAL_SEEDS, max_steps=spec["cap"])
    for old, new in zip(row["evaluation"]["rows"], score["rows"], strict=True):
        assert all(old[k] == v for k, v in new.items()), (key, old, new)
    if task != "mountaincar":
        return None
    trial = controller.evaluate(spec["factory"], seeds=CHECK_WORLDS, max_steps=spec["cap"])
    wins = [r["steps"] for r in trial["rows"] if r["passed"]]
    return dict(seed=seed, arm=arm, goals=len(wins),
                successful_steps=mean(wins) if wins else None, **trial)


def first_change(key):
    """Replay the common prefix and test both heads before the first different action."""
    task, seed, index = key
    spec = TASKS[task]
    rows = [load(task, seed, arm) for arm in ARMS]
    assert index > 0
    trace = dict(task=task, seed=seed, action_index=index)

    class Inspect(SelfInterfaceRuntime):
        def begin(self, obs, **kwargs):
            if self.clock == index:
                trace["state"] = obs.tolist()
                trace["actions"] = {}
                # Read both plans from the same pre-outcome state. Restoring the
                # selector leaves the online training stream untouched.
                selected = controller.linear_dynamics
                for head in (False, True):
                    controller.linear_dynamics = head
                    trace["actions"]["linear" if head else "full"] = controller.choose_action(obs, explore=False)
                controller.linear_dynamics = selected
            snapshot = super().begin(obs, **kwargs)
            if self.clock == index - 1:
                vote = self._forecast_trial.vote
                trace.update(decision_index=self.clock, expression=vote.rule,
                             values=dict(zip(vote.names, vote.readings, strict=True)),
                             ema_linear=vote.initial, learned_linear=self.linear_dynamics)
            return snapshot

    controller = OnlineSelfController(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                                      seed=seed, update_mode="online")
    controller.train(spec["factory"](seed), total_frames=index+1, runtime=Inspect(forecast_choice=True),
                     max_episode_steps=spec["cap"], seed=seed)
    assert [r.action for r in controller.replay] == rows[1]["train_actions"][:index+1]
    for arm, row in zip(ARMS, rows, strict=True):
        pred = trace["actions"]["linear" if trace[arm + "_linear"] else "full"]
        assert pred == row["train_actions"][index]
    return trace


def main():
    summary = {}
    seeds = range(10)
    for task in TASKS:
        pairs = [tuple(load(task, s, arm) for arm in ARMS) for s in seeds]
        summary[task] = summarize(task, pairs)
        for arm, group in zip(ARMS, zip(*pairs), strict=True):
            summary[task][arm].update(
                elapsed_mean=mean(r["seconds"] for r in group),
                online_updates=sum(r["training"]["online_updates"] for r in group),
                mean_suggested_gain=mean(r["runtime"].get("forecast_experience", {}).get(
                    "mean_suggested_gain", 0.) for r in group))
    assert not set(EVAL_SEEDS).intersection(CHECK_WORLDS)
    keys = [(task, s, arm) for task in ("mountaincar", "flappy", "pendulum", "cartpole")
            for s in seeds for arm in ARMS]
    with ProcessPoolExecutor(max_workers=9) as pool:
        extra = [result for result in pool.map(verify, keys) if result is not None]
        changes = [(task, r["seed"], r["first_difference"]) for task, data in summary.items()
                   for r in data["seeds"] if r["first_difference"] is not None]
        examples = list(pool.map(first_change, changes))
    report = dict(batches=BATCHES, frames=5000, training_seeds=list(seeds), evaluation_seeds=EVAL_SEEDS,
                  tasks=summary, snapshots_verified=len(keys), mountaincar_extra=extra, first_changes=examples)
    target = ROOT / "forecast_real_review.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print([(r["seed"], r["arm"], r["goals"]) for r in extra])
    for task, s in summary.items():
        print(task, s["ema"], s["learned"])


if __name__ == "__main__":
    main()
