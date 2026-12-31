"""Trace which part of a factual residual can change an external action.

Run each intervention from the same seed. Swap coordinates only in the
forecasts issued to the self interface at one clock, before the world steps.
The controller still plans and learns with its unmodified model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from probes.multitask_standalone_self_interface import TASKS


TARGET = "core:observation"


def _swap_forecasts(predictor, columns):
    def predict(snapshot, action, *, targets, horizon, head):
        other = {"linear": "full", "full": "linear"}[head]
        own = predictor(snapshot, action, targets=targets, horizon=horizon, head=head)
        alt = predictor(snapshot, action, targets=targets, horizon=horizon, head=other)
        mixed = np.array(own[TARGET], copy=True)
        mixed[list(columns)] = alt[TARGET][list(columns)]
        return {TARGET: mixed}
    return predict


class _TraceRuntime(SelfInterfaceRuntime):
    def __init__(self, frame, columns, *, paired=True, disable_predict=False):
        super().__init__(forecast_choice=paired)
        self.frame = frame
        self.columns = columns
        if disable_predict:
            triggers = self.interface.triggers
            self.interface.clear_triggers()
            for trigger in triggers:
                if trigger.capability_id != "predict":
                    self.interface.register_trigger(trigger)

    def begin(self, obs, *, planned_action=None, predictor=None):
        if self.clock == self.frame and self.columns:
            predictor = _swap_forecasts(predictor, self.columns)
        return super().begin(obs, planned_action=planned_action, predictor=predictor)


class _TraceController(OnlineSelfController):
    def _transition_batch(self, features, *, head, with_hazard=False):
        if with_hazard:
            self.planning_head = head
        return super()._transition_batch(features, head=head, with_hazard=with_hazard)

    def choose_action(self, obs, **kwargs):
        self.planning_head = None
        action = super().choose_action(obs, **kwargs)
        self.heads.append(self.planning_head)  # None on cold or exploratory steps.
        return action


def _trace(runtime, heads):
    reports = runtime.interface.residuals.reports
    rows = []
    # An extra real frame exposes the next begin snapshot even for the last
    # action of interest. The after snapshot precedes residual settlement.
    entries = runtime.interface.replay.entries[-4:]
    for current, following in zip(entries, entries[1:]):
        before = current.before
        settled = {}
        for r in reports:
            if r.issued_clock != before.clock:
                continue
            if r.status != "settled" or (r.action_id is not None and r.action_id != current.action):
                raise ValueError("unexpected settlement")
            residual = np.asarray(r.actual) - np.asarray(r.predicted)
            settled[r.capability_id] = dict(
                prediction_id=r.prediction_id, version=r.capability_version,
                target=r.target, action=r.action_id, due=r.due_clock,
                predicted=np.asarray(r.predicted).tolist(), actual=np.asarray(r.actual).tolist(),
                signed=residual.tolist(), mae=r.error,
            )
        rows.append(dict(
            clock=before.clock, episode=current.episode, step=current.step,
            observation=current.observation.tolist(), action=current.action,
            planner=heads[before.clock],
            executed=[op.action for op in current.operations if op.executed],
            scores={op.action: op.score for op in current.operations if op.score is not None},
            gain_before=before.channels["policy.linear_gain"],
            gain_after_snapshot=current.after.channels["policy.linear_gain"],
            gain_next=following.before.channels["policy.linear_gain"],
            ema_before=dict(before.residuals), ema_after_snapshot=dict(current.after.residuals),
            ema_next=dict(following.before.residuals), reports=settled,
        ))
    return rows


def _run(job):
    task, seed, frame, arm, columns = job
    spec = TASKS[task]
    runtime = _TraceRuntime(frame, columns, paired=not arm.startswith("default"),
                            disable_predict=arm == "default_without_predict")
    c = _TraceController(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                         seed=seed, update_mode="online")
    c.heads = []
    info = c.train(spec["factory"](seed), runtime=runtime, seed=seed,
                   total_frames=frame + 4, max_episode_steps=spec["cap"])
    if info["runtime"]["failures"] or len(c.heads) != frame + 4:
        raise RuntimeError(f"{arm} did not finish cleanly")
    history = np.asarray([(*f.obs, f.action, *f.next_obs) for f in c.replay])
    return arm, _trace(runtime, c.heads), history


def _check(results):
    traces = {name: rows for name, rows, history in results}
    history = {name: h for name, rows, h in results}
    np.testing.assert_array_equal(history["default"], history["default_without_predict"])
    reference = traces["paired"]
    for arm, rows in traces.items():
        if arm.startswith("default"):
            continue
        # The decision at t has already been made. The operation authorizing
        # the planner at t+1 is also selected before the new fact arrives.
        np.testing.assert_array_equal(history[arm][:-2], history["paired"][:-2])
        np.testing.assert_array_equal(rows[2]["observation"], reference[2]["observation"])
        for i in (0, 1):
            assert rows[i]["planner"] == reference[i]["planner"]
            np.testing.assert_allclose(rows[i]["ema_next"][TARGET],
                                       reference[i]["ema_next"][TARGET], rtol=0, atol=1e-12)
        assert rows[0]["executed"] == reference[0]["executed"]
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASKS), default="flappy")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--frame", type=int, default=2712)
    parser.add_argument("--columns", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/self_interface/residual_lifecycle.json"))
    args = parser.parse_args()
    dims = set(range(TASKS[args.task]["obs_dim"]))
    subset = set(args.columns)
    if not 0 <= args.frame <= 4996 or not subset < dims:
        parser.error("choose a frame with four steps in replay and a proper subset of observation columns")
    arms = dict(default=[], default_without_predict=[], paired=[],
                swap_selected=sorted(subset), swap_rest=sorted(dims - subset), swap_all=sorted(dims))
    jobs = [(args.task, args.seed, args.frame, name, cols) for name, cols in arms.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        traces = _check(list(pool.map(_run, jobs)))
    payload = dict(task=args.task, seed=args.seed, frame=args.frame, swapped=arms, traces=traces)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf8")
    for name, rows in traces.items():
        print(name, rows[0]["gain_next"], [(r["planner"], r["action"]) for r in rows])


if __name__ == "__main__":
    main()
