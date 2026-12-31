"""Compare the first actions of the two readouts on the same training prefix.

Run with python -B -m probes.self_interface_readout_trace --workers 6.
Only actual, non-exploratory linear decisions differing from full are forked.
Copies of the environment play out the rest of the episode under each fixed
continuation policy. Neither counterfactual observations nor scores are sent
to the learner. These are local interventions during training, not test scores.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

import numpy as np

from core.self_interface.standalone import SelfInterfaceRuntime
from probes.multitask_standalone_self_interface import TASKS, TRAIN_FRAMES
from probes.self_interface_state_contract import _ProbeController


HEADS = ("full", "linear")


class _ReadoutTrace(_ProbeController):
    contract = "shared"

    def __init__(self, task, seed, runtime):
        spec = TASKS[task]
        super().__init__(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                         seed=seed, update_mode="online")
        self.env = spec["factory"](seed)
        self.runtime = runtime
        self.cap = spec["cap"]
        self.divergences = []
        self.compared = 0
        self.factual_errors = []
        self.frame = -1

    def _transition_batch(self, features, *, head, with_hazard=False):
        if with_hazard:
            self.planned = True
        return super()._transition_batch(features, head=head, with_hazard=with_hazard)

    def choose_action(self, obs, **kwargs):
        if not kwargs.get("explore", True):
            return super().choose_action(obs, **kwargs)
        # finish() settled the previous action after observe_step(). Its gain
        # is visible now, while the current head was authorized before settlement.
        if self.divergences and self.divergences[-1]["frame"] == self.frame:
            self.divergences[-1].update(
                settled_gain=self.runtime.policy_component.linear_gain,
                next_head="linear" if self.linear_dynamics else "full",
            )
        self.frame += 1
        self.planned = False
        # The production call itself consumes its usual epsilon draw. A random
        # action, even one agreeing with the planner, never rolls out a plan.
        chosen = super().choose_action(obs, **kwargs)
        if self.model.ready:
            features = self.features(obs, chosen)[None, :]
            self.predictions = {
                h: self._transition_batch(features, head=h)[0][0].copy() for h in HEADS
            }
        else:
            self.predictions = None
        if not self.planned or not self.linear_dynamics:
            return chosen
        self.compared += 1
        self.linear_dynamics = False
        try:
            alternative = super().choose_action(obs, explore=False)
            if alternative != chosen:
                self.divergences.append(self._fork(obs, chosen, alternative))
        finally:
            self.linear_dynamics = True
        return chosen

    def _fork(self, obs, chosen, alternative):
        plans = {}
        for h in HEADS:
            self.linear_dynamics = h == "linear"
            plans[h] = self.explain(obs, self.contract)
            # Replay the *same* feature arrays with the hazard clamp omitted.
            # This diagnoses ties only. Negative hazards are not valid costs.
            first = np.argmax(self.trace[0][0][:, self.obs_dim:], axis=1)
            raw = sum(.6 ** depth * self.model.predict(x)[:, self.obs_dim]
                      for depth, (x, _, _) in enumerate(self.trace))
            for i, branch in enumerate(plans[h]["branches"]):
                branch["raw_best_risk"] = float(raw[first == i].min())
        assert (plans["linear"]["action"], plans["full"]["action"]) == (chosen, alternative)
        start = len(self.pending_episode)
        outcomes = {}
        for label, first in (("linear", chosen), ("full", alternative)):
            env = deepcopy(self.env)
            next_obs, _, done = env.step(first)
            errors = {}
            for h in HEADS:
                branch = next(b for b in plans[h]["branches"] if b["action_id"] == first)
                errors[h] = float(np.mean(np.abs(next_obs - np.asarray(branch["next_state"]))))
            steps = {}
            for tail in HEADS:
                self.linear_dynamics = tail == "linear"
                branch_env = deepcopy(env)
                current, terminal, elapsed = next_obs, done, 1
                while not terminal and start + elapsed < self.cap:
                    action = super().choose_action(current, explore=False)
                    current, _, terminal = branch_env.step(action)
                    elapsed += 1
                steps[tail] = elapsed
            outcomes[label] = dict(successor=next_obs.tolist(), mae=errors, steps=steps)
        return dict(frame=self.frame, episode=self.episodes, step=start,
                    observation=obs.tolist(), plans=plans, outcomes=outcomes,
                    authorized_by=[op.action for op in self.runtime.operations if op.executed],
                    previous_gain=self.runtime.policy_component.linear_gain)

    def observe_step(self, obs, action, next_obs, **kwargs):
        if self.predictions is not None:
            errors = {h: float(np.mean(np.abs(self.predictions[h] - next_obs))) for h in HEADS}
            self.factual_errors.append((errors["full"], errors["linear" if self.linear_dynamics else "full"]))
            if self.divergences and self.divergences[-1]["frame"] == self.frame:
                event = self.divergences[-1]
                assert action == event["plans"]["linear"]["action"]
                factual = event["outcomes"]["linear"]
                np.testing.assert_array_equal(next_obs, factual["successor"])
                np.testing.assert_allclose(list(errors.values()), list(factual["mae"].values()), atol=1e-12)
        super().observe_step(obs, action, next_obs, **kwargs)


def _tie_counts(events, head):
    counts = dict(raw=0, clipped=0, clipped_zero=0, distinct_to_zero=0)
    for event in events:
        branches = event["plans"][head]["branches"]
        raw = [b["raw_best_risk"] for b in branches]
        clipped = [b["best_risk"] for b in branches]
        counts["raw"] += raw.count(min(raw)) > 1
        counts["clipped"] += clipped.count(min(clipped)) > 1
        if clipped.count(0.) > 1:
            counts["clipped_zero"] += 1
            counts["distinct_to_zero"] += raw.count(min(raw)) == 1
    return counts


def summarize(rows):
    events = [e for row in rows for e in row["divergences"]]
    n = sum(row["ready"] for row in rows)
    ready_mae = {k: sum(row["sum_error"][k] for row in rows) / n if n else None
                 for k in ("full", "selected")}
    result = dict(ready=n, ready_mae=ready_mae, compared=sum(row["compared"] for row in rows),
                  different=len(events))
    result["risk_ties_on_divergence"] = {h: _tie_counts(events, h) for h in HEADS}
    total = sum(r["sum_error"]["full"] - r["sum_error"]["selected"] for r in rows)
    divergence = sum(e["outcomes"]["linear"]["mae"]["full"]
                     - e["outcomes"]["linear"]["mae"]["linear"] for e in events)
    result["factual_error_reduction"] = dict(
        total=total, at_divergences=divergence, share=divergence / total if total else None)
    if not events:
        return result
    # Compare both forecasts on the same action. Only the linear-selected
    # action was taken in training. The other successor is from a fork.
    result["mae_by_first_action"] = {
        a: {h: mean(e["outcomes"][a]["mae"][h] for e in events) for h in HEADS}
        for a in HEADS
    }
    result["tail"] = {}
    for tail in HEADS:
        deltas = [e["outcomes"]["linear"]["steps"][tail] - e["outcomes"]["full"]["steps"][tail]
                  for e in events]
        accurate = [e["outcomes"]["linear"]["mae"]["linear"] < e["outcomes"]["linear"]["mae"]["full"]
                    for e in events]
        result["tail"][tail] = dict(
            linear_wins=sum(d > 0 for d in deltas), ties=deltas.count(0),
            linear_losses=sum(d < 0 for d in deltas), mean_step_delta=mean(deltas),
            lower_factual_mae=sum(accurate),
            lower_mae_but_shorter=sum(a and d < 0 for a, d in zip(accurate, deltas)),
        )
    return result


def run(job):
    task, seed = job
    runtime = SelfInterfaceRuntime(forecast_choice=True)
    c = _ReadoutTrace(task, seed, runtime)
    info = c.train(c.env, seed=seed, total_frames=TRAIN_FRAMES,
                   max_episode_steps=c.cap, runtime=runtime)
    assert info["runtime"]["failures"] == 0 and c.frame + 1 == TRAIN_FRAMES
    if c.divergences and c.divergences[-1]["frame"] == c.frame:
        c.divergences[-1].update(settled_gain=runtime.policy_component.linear_gain, next_head=None)
    errors = np.asarray(c.factual_errors).sum(axis=0)
    return dict(task=task, seed=seed, ready=len(c.factual_errors),
                sum_error=dict(full=float(errors[0]), selected=float(errors[1])),
                compared=c.compared, divergences=c.divergences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/self_interface/trace_readout_new.json"))
    args = parser.parse_args()
    tasks = ("flappy", "cartpole")
    jobs = [(task, seed) for task in tasks for seed in range(3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs))
    summary = {task: summarize([r for r in rows if r["task"] == task]) for task in tasks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False),
                        encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
