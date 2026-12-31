"""Shadow revision of a frozen one-step program using existing V2 operators.

The program issues its forecast before the environment moves. The rule bank
can see only the observation, the chosen action and the corresponding base
estimate. Only a verified report supplies a label. Re-evaluate exported
expressions on unseen worlds without a learner or an error stream.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from core.arch.rule_numeric import numeric_values
from core.arch.world_rules import WorldRuleBank
from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime, _reset_env
from probes.multitask_standalone_self_interface import TASKS, TRAIN_FRAMES


TARGET = "core:observation"


def _identity(row):
    return (row.prediction_id, row.issued_clock, row.due_clock, row.capability_id,
            row.capability_version, row.target, row.action_id)


class RevisionTrial:
    """One program version, independent search and credit per output coordinate."""

    def __init__(self, width, capability="forecast_full", version="1"):
        self.origin = capability, version, TARGET
        self.bank = WorldRuleBank(width, fit_baseline=True)
        self.pending = None

    def issue(self, snapshot, record):
        if self.pending is not None:
            raise RuntimeError("unsettled forecast")
        if ((record.capability_id, record.capability_version, record.target) != self.origin
                or record.issued_clock != snapshot.clock or record.state_version != snapshot.version
                or record.horizon != 1 or type(record.action_id) is not int):
            raise ValueError("unexpected issuer, time or action")
        x = np.asarray(snapshot.core["observation"], dtype=float)
        base = np.asarray(record.predicted, dtype=float)
        if x.shape != (len(self.bank.learners),) or base.shape != x.shape:
            raise ValueError("wrong observation width")
        prediction = base[None, :].copy()
        self.bank.apply(x[None, :], [record.action_id], prediction, learn=True)
        self.pending = _identity(record)
        return prediction[0]

    def settle(self, report, episode):
        if self.pending is None:
            raise RuntimeError("no open trial")
        try:
            if _identity(report) != self.pending or not np.array_equal(report.predicted, self.bank.baseline):
                raise ValueError("wrong report")
            if report.status != "settled" or report.settled_clock != report.due_clock:
                return None
            return self.bank.settle(report.actual, episode=episode)
        finally:
            self.pending = None
            self.bank.cancel()

    def export(self):
        # Save the actual positive-credit order, including fallbacks for
        # undefined expressions. No learner history or per-frame errors.
        return [list(m.ranked_expressions()) for m in self.bank.learners]


def frozen_predict(expressions, inputs, actions, baseline):
    """Execute syntax only. Each row needs no other row or previous outcome."""
    columns = (*inputs.T, np.asarray(actions, dtype=float))
    result = np.asarray(baseline, dtype=float).copy()
    with np.errstate(all="ignore"):
        for i, terms in enumerate(expressions):
            for term in reversed(terms):
                values = numeric_values(term, columns, baseline[:, i])
                result[:, i] = np.where(np.isfinite(values), values, result[:, i])
    return result


def _transitions(spec, controller, seeds):
    """The caller must execute exactly one real step per yield."""
    for seed in seeds:
        env = spec["factory"](seed)
        obs = _reset_env(env)
        for step in range(spec["cap"]):
            action = controller.choose_action(obs, explore=False)
            yield seed, step, env, obs, action
            if env.dead:
                break
            obs = np.asarray(env.obs(), dtype=float).copy()


def _calibrate(spec, controller, count, explore_after=None):
    # No live internal operations. Keep the original forecast_full trigger.
    rt = SelfInterfaceRuntime(forecast_choice=True, control_mode="shadow")
    interface = rt.interface
    trigger, = [t for t in interface.triggers if t.capability_id == "forecast_full"]
    interface.clear_triggers()
    interface.register_trigger(trigger)
    trial = RevisionTrial(spec["obs_dim"], trigger.capability_id, trigger.version)
    examples = {}
    withdrawals = []
    actions = Counter()
    exploration = np.random.default_rng(0)
    for index, (episode, step, env, obs, action) in enumerate(
            _transitions(spec, controller, range(8000, 8000 + count))):
        if explore_after is not None and index >= explore_after:
            # This arm actually executes the sampled action. Held-out branches
            # are never a source of rule evidence.
            action = int(exploration.choice(spec["actions"]))
        before = rt.snapshot(obs, planned_action=action)
        actions[action] += 1
        interface.begin_step(before, predictor=controller.forecast, raise_errors=True)
        record, = interface.residuals.pending
        issued = trial.issue(before, record)
        after, _, done = env.step(action)
        fact, = interface.finish_step(rt.snapshot(after, clock=before.clock + 1), executed_action=action)
        feedback = trial.settle(fact, episode)
        if feedback is None:
            raise ValueError("missing factual feedback")
        for node, choice in feedback["selected"].items():
            if choice["prediction"] != issued[node]:
                raise AssertionError("credit assigned to a different prediction")
            key = node, choice["rule_id"], choice["version"]
            sample = dict(frame=index, episode=episode, step=step, report_id=fact.prediction_id,
                          node=node, action=action, inputs=obs.tolist(), actual=float(fact.actual[node]),
                          **{k: v for k, v in choice.items() if k != "applied"})
            examples.setdefault(key, sample)
            events = trial.bank.learners[node].events
            if any(e["step"] == index + 1 and e["action"] == "retired" and
                   e["expression"] == choice["expression"] for e in reversed(events)):
                withdrawals.append(sample)
        if done:
            rt.end_episode()
        if index + 1 == count:
            break
    return trial, list(examples.values()), withdrawals, dict(actions)


def _evaluate(spec, controller, trial, seeds):
    rt = SelfInterfaceRuntime()
    rows = []
    for seed, _, env, obs, chosen in _transitions(spec, controller, seeds):
        snapshot = rt.snapshot(obs)
        # Probe every legal action from identical hidden state and RNG. Only
        # the original controller's chosen action advances the real trajectory.
        expected = None
        for action in spec["actions"]:
            base = controller.forecast(snapshot, action, targets=(TARGET,))[TARGET]
            actual, _, _ = deepcopy(env).step(action)
            rows.append((seed, obs, action, base, np.asarray(actual, dtype=float).copy(), action == chosen))
            if action == chosen:
                expected = rows[-1][4]
        observed, _, _ = env.step(chosen)
        np.testing.assert_array_equal(observed, expected)
    worlds, x, actions, base, targets, factual = map(np.asarray, zip(*rows))
    exported = json.loads(json.dumps(trial.export(), allow_nan=False))
    pred = frozen_predict(exported, x, actions, base)
    reference = base.copy()
    trial.bank.apply(x, actions, reference, learn=False)
    np.testing.assert_allclose(pred, reference, rtol=0, atol=1e-12)
    reverse = frozen_predict(exported, x[::-1], actions[::-1], base[::-1])
    np.testing.assert_array_equal(pred, reverse[::-1])
    errors = np.abs(np.stack((base, pred)) - targets)
    per_world = [errors[:, (worlds == w) & factual].mean(axis=(1, 2)).tolist() for w in seeds]
    by_action = {a: errors[:, actions == a].mean(axis=1).tolist() for a in spec["actions"]}
    return dict(frames=int(factual.sum()), changed=int((np.any(base != pred, axis=1) & factual).sum()),
                expressions=exported, actions=dict(Counter(actions[factual].tolist())),
                all_actions_mae=errors.mean(axis=(1, 2)).tolist(), by_action=by_action,
                mae=errors[:, factual].mean(axis=(1, 2)).tolist(),
                per_node=errors[:, factual].mean(axis=1).tolist(), per_world=per_world)


def _run(job):
    task, seed, count, explore_after = job
    spec = TASKS[task]
    c = OnlineSelfController(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                             seed=seed, update_mode="online")
    info = c.train(spec["factory"](seed), runtime=SelfInterfaceRuntime(), seed=seed,
                   total_frames=TRAIN_FRAMES, max_episode_steps=spec["cap"])
    if info["runtime"]["failures"] or not c.model.ready or c.linear_dynamics:
        raise RuntimeError("unusable base checkpoint")
    frozen = c.model.updates, c.model.linear_updates
    trial, examples, withdrawals, actions = _calibrate(spec, c, count, explore_after)
    start = 9200 if task == "mountaincar" else 9100
    seeds = list(range(start, start + 8))
    evaluation = _evaluate(spec, c, trial, seeds)
    assert frozen == (c.model.updates, c.model.linear_updates)
    assert all(m.clock == count for m in trial.bank.learners)
    return dict(task=task, seed=seed, origin=trial.origin, calibration=count, explore_after=explore_after,
                calibration_actions=actions, worlds=seeds, evaluation=evaluation, first_use=examples,
                withdrawn_on_use=withdrawals, events=[list(m.events) for m in trial.bank.learners])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=("cartpole", "flappy", "mountaincar"),
                   default=["cartpole", "flappy", "mountaincar"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--frames", type=int, default=384)
    p.add_argument("--explore-after", type=int, help="switch to uniform real actions after N calibration steps")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("results/self_interface/rule_revision.json"))
    args = p.parse_args()
    if not 1 <= args.frames <= 1000 or any(8000 <= seed < 9300 for seed in args.seeds):
        p.error("use 1 to 1000 calibration frames and training seeds outside reserved worlds")
    if args.explore_after is not None and not 0 <= args.explore_after < args.frames:
        p.error("exploration must begin within calibration")
    jobs = [(task, seed, args.frames, args.explore_after) for task in args.tasks for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, allow_nan=False, indent=2), encoding="utf8")
    for row in results:
        ev = row["evaluation"]
        print(row["task"], row["seed"], ev["frames"], ev["changed"], ev["mae"])


if __name__ == "__main__":
    main()
