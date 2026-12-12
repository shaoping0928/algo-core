"""Compare frozen forecasts, exact plan execution and receding-horizon forks."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch.loop import _with_terminal_signal
from probes.architecture_stage_audit import TRAIN_SEED, _train
from probes.architecture_stage_arrival import collect, _ridge


def exact_plan(system, base, prefix, event, name):
    """Reset and commit the entire selected plan without further search."""
    env = system.env_factory(base)
    obs = np.asarray(env.reset()).copy()
    bridge = system.stage_bridge
    trace = event["paths"][name]
    errors = []
    result = dict(reached=False, delay=None, exit=None)
    with bridge.evaluation():
        bridge.begin_episode()
        for i, act in enumerate(prefix + trace["actions"]):
            offset = i - len(prefix)
            if offset == 0:
                np.testing.assert_allclose(obs, event[name + "_boundary"]["origin"])
                assert bridge._current_stage == event["source"]
            nxt, sig, done = env.step(act)
            sig, done = _with_terminal_signal(sig, done)
            nxt = np.asarray(nxt).copy()
            hits = bridge.observe_step(obs, nxt, sig, done)
            obs = nxt
            if offset >= 0:
                errors.append(float(np.mean(np.abs(nxt - trace["states"][offset]))))
                if result["exit"] is None and (hits or done):
                    dst = hits[0] if hits else "terminal"
                    result.update(exit=dst, delay=offset+1,
                                  reached=dst == event["target"] and sig.pain <= .5)
            if done or sig.pain > .5:
                assert offset >= 0
                break
    result["state_mae"] = errors
    return result


def intervene(system, base, prefix, event, count):
    """Keep the first one or two guided controls; thereafter plan locally."""
    commands = iter(prefix + event["paths"]["guided"]["actions"][:count])
    policy, bridge = system.policy, system.stage_bridge
    act, observe = policy.act, bridge.observe_step
    transitions = []

    def replay(state, history):
        command = next(commands, None)
        if command is None:
            return act(state, history)
        policy.last_plan = None
        return command

    def capture(obs, nxt, signal, done):
        hits = observe(obs, nxt, signal, done)
        transitions.append((hits, float(signal.dopamine-signal.pain), signal.pain, done))
        return hits

    with (patch.object(policy, "act", replay), patch.object(system.planner, "stage_bridge", None),
          patch.object(bridge, "observe_step", capture),
          patch.object(system.config, "max_episode_steps", len(prefix)+64)):
        system.evaluate(1, base)
    tail = transitions[len(prefix):]
    delay = None
    for i, (hits, _, pain, done) in enumerate(tail[:len(event["paths"]["guided"]["actions"])]):
        if hits or done:
            if hits and hits[0] == event["target"] and pain <= .5:
                delay = i+1
            break
    return dict(delay=delay, net=sum(t[1] for t in tail), frames=len(tail))


def verify(rows):
    system, bridge, _, _ = _train("gated")
    bridge.split_credit = True
    system.planner.stage_bonus_weight = 0.
    system.collect_round(500)
    system.planner.stage_bonus_weight = .05
    bridge.reward_mode = "repeat"
    frozen = bridge.diagnostics()
    act = system.policy.act
    for row in rows:
        base = (row["seed"] - TRAIN_SEED) * 10000
        actions = []

        def record(state, history):
            actions.append(act(state, history))
            return actions[-1]

        with patch.object(system.policy, "act", record):
            system.evaluate(1, base)
        assert len(actions) == row["frames"]
        for event in row["events"]:
            if "return_delta" not in event:
                continue
            step = event["step"]
            assert actions[step] == event["guided"]
            for name in ("local", "guided"):
                event[name + "_exact"] = exact_plan(system, base, actions[:step], event, name)
            if event["guided_exact"]["reached"] and not within_plan(event, "guided"):
                trial = [intervene(system, base, actions[:step], event, n) for n in (1, 2)]
                assert trial[0]["delay"] is None
                assert np.isclose(trial[0]["net"], event["guided_boundary"]["net"])
                event["commitment"] = trial
        assert bridge.diagnostics() == frozen
        print("verified", row["seed"], flush=True)


def features(event, name):
    # All inputs must exist at selection time. No realized paths or outcomes.
    plan = event["paths"][name]
    horizon = len(plan["actions"])
    length = plan["delay"] or horizon
    return {
        "risk": [max(plan["risk"])],
        "exit": [float(plan["reached"]), float(plan["exit"] is None), length/horizon],
        "state": plan["states"][length-1],
    }


def within_plan(event, name):
    actual = event[name + "_boundary"]
    return actual["reached"] and actual["delay"] <= len(event["paths"][name]["actions"])


def pairs(rows):
    records = []
    for row in rows:
        for e in row["events"]:
            if "return_delta" not in e:
                continue
            local, guided = (features(e, name) for name in ("local", "guided"))
            vector = {k: guided[k] + local[k] for k in guided}
            item = dict(seed=row["seed"], step=e["step"], vector=vector,
                        net=e["guided_boundary"]["net"]-e["local_boundary"]["net"])
            if "commitment" in e:
                one, two = e["commitment"]
                item["second_action"] = dict(restored=two["delay"] is not None,
                                             net_delta=two["net"]-one["net"])
            for name in ("local", "guided"):
                plan = e["paths"][name]
                exact = e[name + "_exact"]
                actual = e[name + "_boundary"]
                replanned = within_plan(e, name)
                mismatch = next((i+1 for i, (a, b) in enumerate(zip(
                    plan["actions"], e[name + "_executed"])) if a != b), None)
                item[name] = dict(predicted=plan["reached"], exact=exact["reached"],
                                  replanned=replanned, mismatch=mismatch,
                                  delay=plan["delay"], exact_delay=exact["delay"],
                                  actual_delay=actual["delay"] if replanned else None)
            records.append(item)
    return records


def evaluate(records):
    # Leave whole worlds out. Fit to the net difference across ALL forks,
    # including paths that did not reach a boundary within the search horizon.
    sets = {"risk": ("risk",), "exit": ("risk", "exit"),
            "state": ("risk", "exit", "state")}
    y = np.array([r["net"] for r in records])
    worlds = np.array([r["seed"] for r in records])
    if len(set(worlds)) < 2:
        raise ValueError("need forks from at least two worlds")
    predictions = {k: np.zeros(len(y)) for k in ["zero", "mean", *sets]}
    for seed in sorted(set(worlds)):
        test = worlds == seed
        predictions["mean"][test] = y[~test].mean()
        for name, fields in sets.items():
            x = np.array([np.hstack([r["vector"][k] for k in fields]) for r in records])
            predictions[name][test] = _ridge(x[~test], x[test], y[~test])
    scores = {}
    for name, pred in predictions.items():
        scores[name] = dict(mse=float(np.mean((pred-y)**2)), mae=float(np.mean(abs(pred-y))),
                            positive=int(sum(pred > 0)), correct=int(sum(pred*y > 0)),
                            retained_net=float(y[pred > 0].sum()))
        for i, item in enumerate(records):
            item.setdefault("estimates", {})[name] = float(pred[i])
    accuracy = {}
    for name in ("local", "guided"):
        paths = [r[name] for r in records]
        accuracy[name] = dict(
            predicted=sum(p["predicted"] for p in paths),
            exact=sum(p["exact"] for p in paths),
            replanned=sum(p["replanned"] for p in paths),
            model_misses=sum(p["predicted"] != p["exact"] for p in paths),
            execution_changes=sum(p["exact"] != p["replanned"] for p in paths),
            total_misses=sum(p["predicted"] != p["replanned"] for p in paths))
    trials = [r["second_action"] for r in records if "second_action" in r]
    second = dict(n=len(trials), restored=sum(t["restored"] for t in trials),
                  positive=sum(t["net_delta"] > 0 for t in trials),
                  negative=sum(t["net_delta"] < 0 for t in trials),
                  total_delta=sum(t["net_delta"] for t in trials))
    return dict(count=len(records), accuracy=accuracy, scores=scores, second_action=second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[*range(200,205), *range(150,154)])
    args = parser.parse_args()
    if args.inputs:
        rows = [row for path in args.inputs for row in json.loads(path.read_text())["rows"]]
    else:
        rows = collect(args.seeds, Path("results/stage_paths_raw.json"), capture_paths=True)["rows"]
    verify(rows)
    records = pairs(rows)
    report = evaluate(records)
    print(json.dumps(report, indent=2))
    Path("results/stage_paths.json").write_text(
        json.dumps(dict(report=report, pairs=records, rows=rows), indent=2), encoding="utf8")
