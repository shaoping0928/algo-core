"""Cross training and frozen planning on the same state-transition models.

Run with python -m probes.self_interface_state_contract --workers 12.
The old absolute clip and raw ablation live only in this diagnostic.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from probes.multitask_standalone_self_interface import EVAL_SEEDS, TASKS, TRAIN_FRAMES


class _ProbeController(OnlineSelfController):
    tracing = False
    recording = False

    def _transition_batch(self, features, *, head, with_hazard=False):
        if self.contract == "shared":
            future, risk = super()._transition_batch(features, head=head, with_hazard=with_hazard)
        else:
            full = self.model.predict(features) if head == "full" or with_hazard else None
            pred = full if head == "full" else self.model._linear(features)
            future = features[:, :self.obs_dim] + pred[:, :self.obs_dim]
            risk = np.clip(full[:, self.obs_dim], 0., 2.) if with_hazard else None
            if self.contract == "original" and with_hazard:
                future = np.clip(future, -10., 10.)
        if self.tracing and with_hazard:
            self.trace.append((features.copy(), future.copy(), risk.copy()))
        return future, risk

    def choose_action(self, obs, **kwargs):
        action = super().choose_action(obs, **kwargs)
        if self.recording:
            self.decisions.append((obs.copy(), action))
        return action

    def explain(self, obs, contract):
        self.contract = contract
        self.trace = []
        self.tracing = True
        action = self.choose_action(obs, explore=False)
        self.tracing = False
        features, future, _ = self.trace[0]
        first = np.argmax(features[:, self.obs_dim:], axis=1)
        risk = sum(.6 ** depth * cost for depth, (_, _, cost) in enumerate(self.trace))
        return dict(action=action, branches=[
            dict(action_id=a, next_state=future[first == i][0].tolist(),
                 best_risk=float(risk[first == i].min()))
            for i, a in enumerate(self.action_space)
        ])


def _run(job):
    task, seed, variant, train_contract, worlds = job
    spec = TASKS[task]
    c = _ProbeController(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                         seed=seed, update_mode="online")
    c.contract = train_contract
    runtime = SelfInterfaceRuntime(forecast_choice=variant == "live")
    info = c.train(spec["factory"](seed), seed=seed, total_frames=TRAIN_FRAMES,
                   max_episode_steps=spec["cap"], runtime=runtime)
    assert info["runtime"]["failures"] == 0 and c.model.ready
    frozen = c.model.updates, c.model.linear_updates
    scores = {}
    outcomes = {}
    traces = {}
    for contract in ("original", "shared", "raw"):
        c.contract = contract
        c.recording = True
        c.decisions = []
        ev = c.evaluate(spec["factory"], seeds=worlds, max_steps=spec["cap"])
        c.recording = False
        scores[contract] = ev["mean_steps"]
        outcomes[contract] = ev["rows"]
        traces[contract] = []
        start = 0
        for row in ev["rows"]:
            end = start + row["steps"]
            traces[contract].append(c.decisions[start:end])
            start = end
        assert start == len(c.decisions)
        assert frozen == (c.model.updates, c.model.linear_updates)

    # Follow only the identical factual prefix of each pair. Once the actions
    # diverge, no subsequent steps are treated as same-state comparisons.
    differences = []
    for seed_id, old, new in zip(worlds, traces["original"], traces["shared"]):
        for index, ((obs, a), (other, b)) in enumerate(zip(old, new)):
            np.testing.assert_array_equal(obs, other)
            if a != b:
                differences.append(dict(
                    world=seed_id, frame=index, obs=obs.tolist(),
                    original=c.explain(obs, "original"), shared=c.explain(obs, "shared"),
                    raw=c.explain(obs, "raw"),
                ))
                break
    return dict(task=task, seed=seed, variant=variant, trained=train_contract,
                worlds=list(worlds), frozen_linear=c.linear_dynamics, steps=scores, outcomes=outcomes,
                lengths={k: [len(x) for x in v] for k, v in traces.items()},
                extent=c._step_extent.tolist(), divergences=differences)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/self_interface/state_contract.json"))
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS), default=["flappy", "cartpole"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--world-start", type=int, default=EVAL_SEEDS[0])
    args = parser.parse_args()
    worlds = tuple(range(args.world_start, args.world_start + len(EVAL_SEEDS)))
    jobs = [(task, seed, variant, trained, worlds) for task in args.tasks
            for seed in args.seeds for variant in ("legacy", "live")
            for trained in ("original", "shared")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    print(args.out)


if __name__ == "__main__":
    main()
