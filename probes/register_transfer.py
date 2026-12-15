"""Paired representation and growth diagnostics. No new decision policy."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, Signal, State, SystemConfig
from core.arch.concepts import learn_concepts
from core.arch.experience_tree import Summary
from core.arch.factory import build_reference_q_system
from core.arch.reference import CircuitMemory, RidgeWorldModel, WindowMemory
from core.arch.toy import MultiCueWalk


class CueControl(MultiCueWalk):
    """Same physical transitions and observation width, alternative feedback."""

    def __init__(self, seed, layout, rule):
        self.layout, self.rule = layout, rule
        super().__init__(seed, cues=5)

    def obs(self):
        x = super().obs()
        if self.layout == "serial" and self.phase < self.cues:
            x[:self.cues] = 0.
            x[0] = self.cue[self.phase]
        return x

    def step(self, action):
        x, signal, done = super().step(action)
        if done and self.rule != "majority":
            target = self.cue[0 if self.rule == "first" else -1]
            hit = int(action) == target
            signal = Signal(dopamine=float(hit), pain=float(not hit), done=True)
        return x, signal, done


def representations(observations):
    """The last observation is visible but its outcome has not arrived."""
    mean = Summary(0, 0, 0)
    circuit = CircuitMemory(len(observations[0]))
    for x, nxt in zip(observations, observations[1:]):
        mean.update(x, np.abs(nxt-x), 0.)
    for x in observations:
        circuit.update(x)
    # Avoid distinguishing equal counts via floating-point roundoff.
    avg = np.round(mean.mean, 12)
    rc = circuit.vector()
    return dict(mean=avg, mean_motion=np.r_[avg, np.round(mean.motion, 12)],
                circuit=rc, joint=np.r_[avg, rc], window=observations[:-1].ravel())


def records(rows):
    prefix = []
    for r in rows:
        if r.step != len(prefix):
            raise ValueError("incomplete prefix")
        prefix.append(r.obs)
        if r.signal.done:
            yield np.stack(prefix), r.action, float(r.signal.dopamine)
            prefix = []
    if prefix:
        raise ValueError("incomplete episode")


def score(rows, cut, ridge):
    """Action-specific linear probes. Remove every copy of the test prefix."""
    samples = list(records(rows))
    actions = np.array([a for _, a, _ in samples])
    rewards = np.array([y for _, _, y in samples])
    obs = np.stack([x for x, _, _ in samples])
    _, ids = np.unique(obs.reshape(len(samples), -1), axis=0, return_inverse=True)
    ids = ids.ravel()
    templates = {i: representations(obs[j]) for j, i in enumerate(ids)}
    features = {name: np.stack([templates[i][name] for i in ids])
                for name in templates[ids[0]]}
    features["constant"] = np.empty((len(samples), 0))
    report = {}
    splits = []
    for i in np.unique(ids[cut:]):
        for a in np.unique(actions):
            fit = (np.arange(len(samples)) < cut) & (actions == a) & (ids != i)
            test = (np.arange(len(samples)) >= cut) & (actions == a) & (ids == i)
            if test.any():
                if not fit.any():
                    raise ValueError("action has no remaining training examples")
                splits.append((fit, test))
    for name, x in features.items():
        design = np.column_stack((x, np.ones(len(samples))))
        pred = np.full(len(samples), np.nan)
        for fit, test in splits:
            d = design[fit]
            w = np.linalg.solve(d.T @ d + ridge*np.eye(d.shape[1]), d.T @ rewards[fit])
            pred[test] = design[test] @ w
        report[name] = float(np.mean((pred[cut:]-rewards[cut:])**2))
    counts = {k: len(np.unique(v[:cut], axis=0)) for k, v in features.items() if v.shape[1]}
    return dict(mse=report, distinct=counts)


def one_column(pool, train, later, ridge):
    """Value-only audit. Do not alter the world roots or the deployed policy."""
    fit = list(records(train))
    data = fit + list(records(later))
    x = np.stack([obs[::-1].ravel() for obs, _, _ in data])
    actions = np.array([a for _, a, _ in data])
    y = np.array([r for _, _, r in data])
    columns = pool.columns(x)
    loss = np.zeros((2, columns.shape[1]))
    baseline = 0.
    is_fit = np.arange(len(y)) < len(fit)
    for action in np.unique(actions):
        tr = (actions == action) & is_fit
        test = (actions == action) & ~is_fit
        if not tr.any():
            raise ValueError("missing training action")
        center, average = columns[tr].mean(axis=0), y[tr].mean()
        normalized = columns[tr] - center
        slope = (normalized.T @ (y[tr]-average))/((normalized**2).sum(axis=0)+ridge)
        baseline += float(np.sum((y[test]-average)**2))
        for idx, mask in enumerate((tr, test)):
            errors = (columns[mask]-center)*slope + average-y[mask, None]
            loss[idx] += (errors**2).sum(axis=0)
    winner = int(loss[0].argmin())
    key = pool.roots[winner]
    return dict(selected=key, expression=pool.snapshot([key]),
                mse=float(loss[1, winner]/(len(data)-len(fit))),
                frequency=baseline/(len(data)-len(fit)))


def temporal_growth(tree, rows, world, lag):
    """Use the existing window layout and actual concept selection on a copy."""
    d = len(tree.frames[0].before)
    memory = WindowMemory(d, history=lag+1)
    predictor = RidgeWorldModel(d+memory.dim, world.action_space, obs_dim=d,
                               history_dim=world.history_dim, memory_step_fn=memory.advance_window)
    predictor.concept_lag = lag
    predictor.concept_growth = True
    expanded = []
    for r in rows:
        if not r.step:
            memory.reset()
            memory.update(r.state.as_array())
        before = State(np.r_[r.state.as_array(), memory.vector()])
        memory.update(r.next_state.as_array())
        after = State(np.r_[r.next_state.as_array(), memory.vector()])
        expanded.append(replace(r, state=before, next_state=after))
    pool = []
    tree = deepcopy(tree)
    graph = learn_concepts(tree, expanded, predictor, on_pool=pool.append)
    batch = tree.concept_rounds[-1]
    finals = [i for i, r in enumerate(rows) if r.signal.done]
    inputs = np.array([tree.concept_input(i, lag) for i in finals])
    def distinct(g):
        if g is None or not g.roots:
            return 1
        # Compare for each fixed action. Never use the observed action as a cue.
        return max(len(np.unique(g.columns(inputs, np.full(len(inputs), a)), axis=0))
                   for a in world.action_space)
    return pool[0], dict(baseline=batch["baseline"], candidate=batch["candidate"],
                proposals=len(pool[0].roots), proposed_groups=distinct(pool[0]),
                accepted=len(batch["graph"]["roots"]), retained_groups=distinct(graph),
                roots=batch["graph"]["roots"])


def run_one(seed, layout, rule):
    cfg = RegisterConfig(second="adaptive", reinterpret=True, feedback="observe")
    m = build_reference_q_system(lambda i: CueControl(i, layout, rule),
                                 SystemConfig(seed=seed, epsilon=1., experience_tree=True,
                                              max_episode_steps=6), registers=cfg)
    history = m.collect_round(512*6)
    grown = deepcopy(m)
    train = m.fit(history)
    grown.world.concept_growth = True
    grown.fit(history)
    batch = grown.experience_tree.concept_rounds[-1]
    q_diff = float(np.max(np.abs(np.asarray(m.value.weights)-np.asarray(grown.value.weights))))
    tests, trace = [], []
    for model in (m, grown):
        tests.append(model.evaluate(256, seed+300000, details=True,
                                    register_trace=trace.append if model is m else None)["world_returns"])
    if len(trace) != 256*6:
        raise ValueError("unexpected evaluation length")
    access = {}
    for name, ix in (("first", 0), ("last", 4)):
        kept = np.array([ix in t.retained for t in trace[4::6]])
        read = np.array([ix in (t.source, t.second_source) for t in trace[5::6]])
        access[name] = dict(kept=int(kept.sum()), read=int(read.sum()),
                            wins_read=int(np.array(tests[0])[read].sum()))
    pool, window = temporal_growth(m.experience_tree, train, m.world, lag=5)
    later = m.collect_round(256*6)
    stream = history + later
    physical = hashlib.sha256()
    for r in stream:
        physical.update(np.r_[r.obs, r.action, r.next_obs].tobytes())
    return dict(seed=seed, layout=layout, rule=rule, physical=physical.hexdigest(),
                actions=[int(r.action) for r in stream],
                current=dict(baseline=batch["baseline"], candidate=batch["candidate"],
                             roots=batch["graph"]["roots"], accepted=len(batch["graph"]["roots"])),
                window=window, q_diff=q_diff, wins=[int(sum(w)) for w in tests],
                access=access, column=one_column(pool, history, later, m.value.ridge),
                changed=int(np.count_nonzero(np.array(tests[0]) != np.array(tests[1]))),
                **score(stream, 512, m.value.ridge))


def run(seed):
    results = [run_one(seed, *pair) for pair in [
        ("separate", "majority"), ("serial", "majority"),
        ("serial", "first"), ("serial", "last")]]
    actions = [r.pop("actions") for r in results]
    if not all(a == actions[0] for a in actions):
        raise ValueError("unmatched actions")
    if len({r["physical"] for r in results[1:]}) != 1:
        raise ValueError("unmatched serial transitions")
    for key in ("current", "window"):
        if any(r[key] != results[1][key] for r in results[2:]):
            raise ValueError("unchanged dynamics produced different world features")
    return results


def summarize(runs):
    result = {}
    for name, trials in runs.items():
        d = dict(wins=np.sum([r["wins"] for r in trials], axis=0).tolist(),
                 changed=sum(r["changed"] for r in trials),
                 max_weight_delta=max(r["q_diff"] for r in trials))
        d["access"] = {name: {k: sum(r["access"][name][k] for r in trials)
                              for k in trials[0]["access"][name]} for name in ("first", "last")}
        d["column"] = {k: float(np.mean([r["column"][k] for r in trials]))
                       for k in ("mse", "frequency")}
        for key in ("mse", "distinct"):
            d[key] = {k: float(np.mean([r[key][k] for r in trials])) for k in trials[0][key]}
        for key in ("current", "window"):
            d[key] = {k: float(np.mean([r[key][k] for r in trials]))
                      for k in trials[0][key] if k != "roots"}
            d[key]["accepted_runs"] = sum(bool(r[key]["accepted"]) for r in trials)
        result[name] = d
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = defaultdict(list)
    with ProcessPoolExecutor(args.jobs) as pool:
        for batch in pool.map(run, [args.start+i*1000 for i in range(args.seeds)]):
            for r in batch:
                runs[r["layout"]+"_"+r["rule"]].append(r)
            (args.output/f"{batch[0]['seed']}.json").write_text(json.dumps(batch, indent=2))
    summary = summarize(runs)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
