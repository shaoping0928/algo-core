"""Replay stage guidance against an independent local beam and fork real actions.

Run with python -m probes.architecture_stage_forks. The probe uses deterministic
environment resets. Both branches replay the same action prefix, perform one
intervention, then use local search for the remaining horizon.
"""
import argparse
import json
from copy import copy, deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch.stage_returns import StageReturns
from core.arch.types import Signal
from probes.architecture_stage_audit import SEEDS, TRAIN_SEED, _train


def predicted_path(bridge, state, path, target):
    """Read the first forecast cut against the current real cursor, without advancing it."""
    obs = state.as_array()[:bridge._obs_dim]
    record = dict(actions=[], states=[], risk=[], exit=None, delay=None, reached=False)
    for i, (action, predicted, risk) in enumerate(path):
        nxt = predicted[:bridge._obs_dim]
        record["actions"].append(action)
        record["states"].append(nxt.tolist())
        record["risk"].append(risk)
        if record["exit"] is None:
            hits = bridge._gate_cut_signals(
                bridge._detect_signals(obs, nxt, Signal(pain=risk)),
                bridge._step_index + i, bridge._last_cut_step,
            )
            if hits or risk > .5:
                dst = hits[0] if hits else "terminal"
                record.update(exit=dst, delay=i+1, reached=dst == target and risk <= .5)
        obs = nxt
    return record


def compare(system, seed, mode, horizon, *, capture_arrivals=False, capture_paths=False):
    bridge = system.stage_bridge
    planner = system.planner
    policy = system.policy
    local = copy(policy)
    local.planner = copy(planner)
    local.planner.stage_bridge = None
    local.planner.exploring = False
    local.planner.curiosity_weight = 0.
    local.planner.decision_noise = 0.
    local.planner.score_policy = copy(planner.score_policy)
    guided_paths, local_paths = [], []
    if capture_paths:
        local.planner.selected_path_sink = local_paths.append
    bridge.reward_mode = mode
    base = (seed - TRAIN_SEED) * 10000
    prefix = []
    events = []
    act = policy.act
    # Score with a private bridge so the real planner also records the wiring
    # normally skipped in evaluation. Roll back every hypothetical settlement.
    shadow = deepcopy(bridge)
    shadow.read_only = False
    shadow.begin_episode()
    observe = bridge.observe_step
    previous = []
    passage = []
    decisions = []
    witness_step = None
    commit = shadow._observe_commit

    def track_commit(next_obs, signal, action):
        nonlocal witness_step
        before = shadow._passage_decision
        commit(next_obs, signal, action)
        if shadow._passage_decision is not before:
            witness_step = len(prefix) - 1

    shadow._observe_commit = track_commit

    def observe_pair(obs, nxt, signal, done):
        nonlocal witness_step
        step = len(prefix) - 1
        passage.append(bridge._extend_obs(obs[None])[0])
        trace = shadow._last_trace
        action = prefix[-1]
        wired = bool(trace and any(w.action == action for w in trace.wired))
        decisions.append(dict(step=step, action=action, wired=wired))
        hits = observe(obs, nxt, signal, done)
        before = shadow.belief
        predicates = shadow._predicates.copy()
        credits = shadow.passage_credit.copy()
        recorded = shadow.observe_step(obs, nxt, signal, done, action=action)
        assert recorded == hits
        if hits or done:
            for event in reversed(events):
                if "cut" in event:
                    break
                event.update(cut=step, observed=hits, passage_actions=decisions.copy(),
                             **settlement)
            shadow.belief = before
            shadow._predicates = predicates
            shadow.passage_credit = credits
            decisions.clear()
            witness_step = None
            previous[:] = passage
            passage.clear()
            settlement.clear()
        return hits

    settlement = {}
    settle = shadow._settle_passage

    def settle_shadow(signal, hits):
        trace, committed = shadow._passage_decision
        d = shadow.demand
        old = shadow.belief.factor_of(d.stage_id, d.factor_id)
        settlement.update(
            witness=witness_step, committed=committed,
            wired=any(w.action == committed for w in trace.wired),
            observed_factor=d.factor_id in shadow._pending_nodes,
            passage_return=shadow._pending_return,
        )
        settle(signal, hits)
        new = shadow.belief.factor_of(d.stage_id, d.factor_id)
        settlement["credit_delta"] = (new.credit if new else 0.) - (old.credit if old else 0.)

    shadow._settle_passage = settle_shadow

    def traced(state, history):
        guided_paths.clear()
        local_paths.clear()
        guided = act(state, history)
        scores = policy.last_plan.components
        independent = local.act(state, history)
        retained = scores["retained_local_action"]
        if independent != guided or retained != independent:
            d = bridge.demand
            col = d.factor_id
            x = bridge._extend_obs(state.as_array()[None])[0, col]
            prior = [float(row[col]) for row in previous]
            recent = [float(row[col]) for row in passage]
            trace = shadow._last_trace
            events.append(dict(
                previous_median=float(np.median(prior)) if prior else None,
                previous_entry=prior[0] if prior else None,
                previous_displacement=prior[-1] - prior[0] if prior else None,
                previous_length=len(prior), age=len(recent), recent=recent, value=float(x),
                actions=history.tolist(),
                predicted_hit=shadow._hit_step,
                wired_now=bool(trace and any(w.action == guided for w in trace.wired)),
                step=len(prefix), local=independent, guided=guided,
                retained_local=retained, bonus=scores["stage_bonus"],
                source=bridge._current_stage, target=d.stage_signal,
                factor=d.factor_id, above=d.above, threshold=d.threshold,
                root_satisfied=bool(bridge.factor_satisfied(state.as_array()[None])[0]),
                consumed=bridge.demand_met,
            ))
            if capture_paths:
                assert guided_paths[0][0][0] == guided and local_paths[0][0][0] == independent
                events[-1]["paths"] = {
                    name: predicted_path(bridge, state, branch[0], d.stage_signal)
                    for name, branch in (("guided", guided_paths), ("local", local_paths))
                }
        prefix.append(guided)
        return guided

    with (patch.object(policy, "act", traced),
          patch.object(planner, "stage_bridge", shadow),
          patch.object(planner, "selected_path_sink", guided_paths.append if capture_paths else None),
          patch.object(bridge, "observe_step", observe_pair)):
        result = system.evaluate(1, base)

    local.planner.selected_path_sink = None
    for event in events:
        step = event["step"]
        if event["guided"] == event["local"]:
            continue
        for key in ("local", "guided"):
            actions = iter(prefix[:step] + [event[key]])

            executed = []
            def replay(state, history):
                chosen = next(actions, None)
                if chosen is not None:
                    executed.append(chosen)
                    policy.last_plan = None
                    return chosen
                action = local.act(state, history)
                executed.append(action)
                policy.last_plan = local.last_plan
                return action

            # For the arrival audit, allow a full follow-up even for late
            # arrivals. The original fork metric still stops at horizon.
            samples = []
            def capture(obs, nxt, signal, done):
                hits = observe(obs, nxt, signal, done)
                samples.append((obs.copy(), nxt.copy(), signal, done, hits))
                return hits

            limit = step + horizon * (2 if capture_arrivals else 1)
            with (patch.object(bridge, "observe_step", capture if capture_arrivals else observe),
                  patch.object(policy, "act", replay),
                  patch.object(system.config, "max_episode_steps", limit)):
                outcome = system.evaluate(1, base, details=True)
            if capture_paths:
                size = len(event["paths"][key]["actions"])
                event[key + "_executed"] = executed[step:step + size]
            if capture_arrivals:
                event[key + "_boundary"] = boundary_record(samples, step, horizon, event["target"])
                event[key + "_steps"] = min(horizon, len(samples) - step)
                event[key + "_return"] = sum(float(t[2].dopamine) for t in samples[:step + horizon])
            else:
                event[key + "_steps"] = int(outcome["mean_steps"]) - step
                event[key + "_return"] = outcome["mean_return"]
            event[key + "_cuts"] = [
                [e["step"] - step, e["hits"], e["done"]]
                for e in outcome["stage_events"] if step <= e["step"] < step + horizon and (e["hits"] or e["done"])
            ]
        event["return_delta"] = event["guided_return"] - event["local_return"]
    return dict(seed=seed, mode=mode, frames=int(result["mean_steps"]), events=events)


def boundary_record(samples, step, horizon, target):
    """Only the first exit counts. Follow-up starts AFTER the crossing."""
    start = max((i + 1 for i, row in enumerate(samples[:step]) if row[4]), default=0)
    net = lambda row: float(row[2].dopamine - row[2].pain)
    record = dict(reached=False, net=sum(map(net, samples[step:step + horizon])),
                  origin=samples[step][0].tolist())
    for i in range(step, min(len(samples), step + horizon)):
        obs, nxt, signal, done, hits = samples[i]
        if not (hits or done):
            continue
        dst = hits[0] if hits else "terminal"
        record.update(exit=dst, delay=i-step+1, duration=i-start+1)
        if dst == target and signal.pain <= .5:
            tail = samples[i+1:i+1+horizon]
            assert done or len(tail) == horizon or (tail and tail[-1][3])
            record.update(reached=True, entry=samples[start][0].tolist(),
                          before=obs.tolist(), arrival=nxt.tolist(),
                          crossing_delta=(nxt-obs).tolist(), follow_steps=len(tail),
                          follow_return=sum(map(net, tail)))
        break
    return record


def context_check(rows):
    """Predict paired return differences using only pre-action information.

    Hold out whole worlds. Compare within a fixed demand and action contrast.
    Each fold standardizes on training examples only. A unit penalty on mean
    squared loss keeps the very small regressions from interpolating the data.
    """
    examples = []
    for row in rows:
        for event in row["events"]:
            if "return_delta" not in event or not event["previous_length"]:
                continue
            key = (row["mode"],) + tuple(event[k] for k in (
                "source", "target", "factor", "above", "local", "guided",
            ))
            x = [event[k] for k in (
                "value", "age", "previous_median", "previous_entry",
                "previous_displacement", "previous_length",
            )]
            examples.append((row["seed"], key, x, event["return_delta"]))
    predictions = []
    for seed, key, features, actual in examples:
        train = [e for e in examples if e[0] != seed and e[1] == key]
        if not train:
            continue
        y = np.asarray([e[3] for e in train])
        row = dict(seed=seed, actual=actual, mean=float(y.mean()), zero=0.)
        for name, width in (("current", 2), ("median", 3), ("trajectory", 6)):
            x = np.asarray([e[2][:width] for e in train])
            mu, sd = x.mean(axis=0), x.std(axis=0)
            sd[sd < 1e-8] = 1.
            z = (x - mu) / sd
            w = np.linalg.solve(z.T @ z + len(y) * np.eye(width), z.T @ (y - y.mean()))
            row[name] = float(y.mean() + ((features[:width] - mu) / sd) @ w)
        predictions.append(row)
    mse = {
        name: float(np.mean([(p[name] - p["actual"]) ** 2 for p in predictions]))
        for name in ("zero", "mean", "current", "median", "trajectory")
    } if predictions else {}
    return dict(n=len(predictions), excluded=len(examples) - len(predictions),
                mse=mse, predictions=predictions)


def ablation(system, seeds):
    """Compare all reward modes without running a second beam on every step."""
    rows = []
    planner = system.planner
    for seed in seeds:
        for mode in ("repeat", "first", "consume", "local"):
            system.stage_bridge.reward_mode = mode if mode != "local" else "repeat"
            planner.stage_bonus_weight = 0. if mode == "local" else 0.05
            changes = planner.stage_changes
            metrics = system.evaluate(1, (seed - TRAIN_SEED) * 10000, details=True)
            rows.append(dict(
                seed=seed, mode=mode, changes=planner.stage_changes - changes, **metrics,
            ))
            print(seed, mode, metrics["mean_steps"], flush=True)
    return rows


def delayed_comparison(system, seeds, horizon, calibration_steps):
    """Freeze the fitted stage graph. Learn delayed credit on fresh training data."""
    planner, bridge = system.planner, system.stage_bridge
    ledger = StageReturns(horizon, bridge.stage_gamma)
    bridge.returns = ledger
    planner.stage_bonus_weight = 0.
    system.collect_round(calibration_steps)
    ledger.reset_episode()
    reference = ledger.diagnostics()
    rows = []
    for seed in seeds:
        for mode in ("local", "consume", "delayed"):
            bridge.reward_mode = "consume"
            bridge.returns = ledger if mode == "delayed" else None
            planner.stage_bonus_weight = 0. if mode == "local" else .05
            before = planner.stage_changes
            metrics = system.evaluate(1, (seed - TRAIN_SEED) * 10000, details=True)
            rows.append(dict(seed=seed, mode=mode, changes=planner.stage_changes - before,
                             **metrics))
            print(seed, mode, metrics["mean_steps"], rows[-1]["changes"], flush=True)
            assert ledger.diagnostics() == reference
    return dict(calibration_steps=calibration_steps, ledger=reference, rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--calibrate-hits", action="store_true",
                        help="track intermediate hits during the 500 calibration steps too")
    parser.add_argument("--split-credit", action="store_true",
                        help="freeze the same calibration rows, then use separate realization and arrival rates")
    parser.add_argument("--delayed", action="store_true")
    parser.add_argument("--calibration-steps", type=int, default=500)
    parser.add_argument("--modes", nargs="+", choices=("repeat", "first", "consume"),
                        default=["repeat", "first", "consume"])
    parser.add_argument("--horizon", type=int, default=96)
    args = parser.parse_args()
    if args.calibration_steps < 1 or (args.calibration_steps != 500 and not args.delayed):
        parser.error("custom calibration requires --delayed and a positive step count")
    if args.calibrate_hits and not args.split_credit:
        parser.error("--calibrate-hits requires --split-credit")
    if args.split_credit and (args.ablation or args.delayed):
        parser.error("use --split-credit with the independent fork comparison")
    if args.delayed and args.ablation:
        parser.error("choose either --delayed or --ablation")
    if args.horizon < 1:
        parser.error("horizon must be positive")
    system, bridge, _, trained = _train("gated")
    if args.delayed:
        seeds = args.seeds or SEEDS
        report = delayed_comparison(system, seeds, args.horizon, args.calibration_steps)
        out = Path(__file__).resolve().parents[1] / "results" / f"stage_veto_{args.calibration_steps}_{seeds[0]}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return
    system.planner.stage_bonus_weight = 0.
    bridge.split_credit = args.calibrate_hits
    system.collect_round(500)
    system.planner.stage_bonus_weight = 0.05
    bridge.split_credit = args.split_credit
    evidence = bridge.passage_credit.copy()
    belief = bridge.belief
    rows = []
    out = Path(__file__).resolve().parents[1] / "results" / "stage_credit_forks.json"
    out.parent.mkdir(exist_ok=True)
    if args.split_credit:
        out = out.with_name("stage_split_hits.json" if args.calibrate_hits else "stage_split_forks.json")
    if args.ablation:
        rows = ablation(system, args.seeds or SEEDS)
        assert bridge.belief is belief
        out.with_name("stage_once_ablation.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8",
        )
        return
    for seed in args.seeds or SEEDS[:2]:
        for mode in args.modes:
            row = compare(system, seed, mode, args.horizon)
            assert bridge.belief is belief and bridge.passage_credit == evidence
            rows.append(row)
            print(seed, mode, row["frames"], len(row["events"]), flush=True)
            out.write_text(json.dumps(dict(
                trained=trained, extra=500, horizon=args.horizon, rows=rows,
                context=context_check(rows), diag=bridge.diagnostics(),
            ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
