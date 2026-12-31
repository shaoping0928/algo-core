"""Change only the first training action on which the two planners disagree.

Each arm trains from scratch. The exploratory draw is always the real one.
An alternate planner is read only on greedy steps and never samples the RNG.
All evaluation uses both frozen planners, regardless of the training arm.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from probes.self_interface_state_contract import (
    _ProbeController, SelfInterfaceRuntime, TASKS, TRAIN_FRAMES,
)


PLANNERS = ("original", "shared")
CASES = (("cartpole", 0), ("cartpole", 1), ("cartpole", 2), ("mountaincar", 2))


class _TrainingFork(_ProbeController):
    def __init__(self, contract, flip, **kwargs):
        super().__init__(update_mode="online", **kwargs)
        self.contract = contract
        self.flip = flip
        self.frames = 0
        self.fork = None
        self.prefix = []

    def choose_action(self, obs, **kwargs):
        if not kwargs.get("explore", True) or self.fork is not None:
            return super().choose_action(obs, **kwargs)

        # An empty transition trace indicates random exploration or a cold model.
        self.trace = []
        self.tracing = True
        action = super().choose_action(obs, **kwargs)
        self.tracing = False
        if self.trace:
            own = self.contract
            other = PLANNERS[1] if own == PLANNERS[0] else PLANNERS[0]
            self.contract = other
            alternate = super().choose_action(obs, explore=False)
            self.contract = own
            if action != alternate:
                plans = {key: self.explain(obs, key) for key in PLANNERS}
                self.contract = own
                assert (plans[own]["action"], plans[other]["action"]) == (action, alternate)
                self.fork = dict(
                    frame=self.frames, episode=self.episodes, step=len(self.pending_episode),
                    obs=obs.tolist(), plans=plans, executed=alternate if self.flip else action,
                    labeled_before=self.model.frames_observed, updates_before=self.model.updates,
                    step_extent=self._step_extent.tolist(),
                )
                return self.fork["executed"]
        self.prefix.append((*obs, action))
        return action

    def observe_step(self, obs, action, next_obs, **kwargs):
        super().observe_step(obs, action, next_obs, **kwargs)
        if self.fork and self.frames == self.fork["frame"]:
            self.fork.update(next_obs=next_obs.tolist(), pain=kwargs["pain"])
            # Compare both simulated successors against the SAME executed action.
            for plan in self.fork["plans"].values():
                executed = next(b for b in plan["branches"] if b["action_id"] == action)
                plan["executed_successor_mae"] = float(np.mean(abs(next_obs - executed["next_state"])))
        self.frames += 1

    def end_episode(self, **kwargs):
        track = self.fork and self.episodes == self.fork["episode"]
        if track:
            batch = self.pending_episode
        super().end_episode(**kwargs)
        if track:
            self.fork.update(
                enqueue_frame=self.frames - 1,
                labels_added=len(batch),
                hazard_at_fork=batch[self.fork["step"]].hazard,
                terminal_pain=batch[-1].pain,
                updates_at_enqueue=self.model.updates,
            )


def _run(job):
    task, seed, contract, flip, world_start = job
    spec = TASKS[task]
    c = _TrainingFork(contract, flip, action_space=spec["actions"], obs_dim=spec["obs_dim"], seed=seed)
    info = c.train(spec["factory"](seed), total_frames=TRAIN_FRAMES, seed=seed,
                   max_episode_steps=spec["cap"], runtime=SelfInterfaceRuntime(forecast_choice=False))
    assert not info["runtime"]["failures"] and c.model.ready
    if world_start is None:
        world_start = 9200 if task == "mountaincar" else 9100
    worlds = list(range(world_start, world_start + 8))
    frozen = c.model.linear_updates, c.model.updates
    scores = {}
    for name in PLANNERS:
        c.contract = name
        ev = c.evaluate(spec["factory"], seeds=worlds, max_steps=spec["cap"])
        scores[name] = dict(mean_steps=ev["mean_steps"], goals=sum(r["passed"] for r in ev["rows"]))
        assert frozen == (c.model.linear_updates, c.model.updates)
    return dict(task=task, seed=seed, worlds=worlds, trained=contract, flip=flip, fork=c.fork,
                episodes=c.episodes, scores=scores), np.asarray(c.prefix)


def _validate(arms):
    """Confirm that only the assigned action differs at the comparison point."""
    (control, prefix), *_ = arms
    for arm, prior in arms:
        np.testing.assert_array_equal(prefix, prior)
        fork = arm["fork"]
        if fork is None:
            assert control["fork"] is None
            continue
        for key in ("frame", "episode", "step", "obs", "labeled_before", "updates_before", "step_extent"):
            assert fork[key] == control["fork"][key]
        assert fork["frame"] == len(prefix)
        for name in PLANNERS:
            assert fork["plans"][name]["branches"] == control["fork"]["plans"][name]["branches"]
            selected = name == arm["trained"]
            assert (fork["executed"] == fork["plans"][name]["action"]) == (selected != arm["flip"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--task", choices=("cartpole", "mountaincar"))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--world-start", type=int)
    parser.add_argument("--out", type=Path, default=Path("results/self_interface/trace_training_new.json"))
    args = parser.parse_args()
    if bool(args.task) != bool(args.seeds):
        parser.error("specify --task and --seeds together")
    cases = [(args.task, seed) for seed in args.seeds] if args.seeds else CASES
    jobs = [(task, seed, policy, flip, args.world_start) for task, seed in cases
            for policy in PLANNERS for flip in (False, True)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run, jobs))
    for i in range(0, len(results), 4):
        _validate(results[i:i + 4])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps([arm for arm, _ in results], indent=2, allow_nan=False), encoding="utf8")
    print(args.out)


if __name__ == "__main__":
    main()
