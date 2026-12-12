"""Chronological one-step comparison. Each observed action has one successor."""
import argparse
import json
from pathlib import Path

import numpy as np

from core.arch import ExperienceTree, Signal, State, Transition, WindowMemory
from core.arch.concepts import learn_concepts
from core.arch.reference import RidgeWorldModel
from core.arch.types import StateTransition, advance_action_history


def example(kind, seed):
    rng = np.random.default_rng(seed)
    tree = ExperienceTree()
    obs = np.zeros(4)
    previous = 0.
    for i in range(1024):
        a, b, c = obs[:3]
        y = {"xor": (a > 0) != (b > 0),
             "nested": ((a > 0) and (b > 0)) != (c > 0),
             "distance": abs(a - b),
             "lag": abs(a - previous),
             "linear": a - b}[kind]
        previous = a
        new = rng.choice([-1., 1.], 3) if kind in ("xor", "nested") else rng.uniform(-1., 1., 3)
        nxt = np.r_[new, float(y)]
        tree.append(Transition(obs, int(rng.integers(2)), nxt, Signal(), 0, i))
        obs = nxt
    return tree


def compare(tree, synthetic=False, lag=False):
    """Last quarter stays completely outside discovery and promotion."""
    cut = len(tree.frames) * 3 // 4
    prefix = ExperienceTree()
    rows = []
    memory = WindowMemory(len(tree.frames[0].before)) if lag else None
    for i, f in enumerate(tree.frames):
        if f.step == 0:
            hist = np.zeros(0)
            prefix.truncate()
            if memory:
                memory.reset()
                memory.update(f.before)
        signal = Signal(f.reward, f.pain, f.done)
        before, after = np.array(f.before), np.array(f.after)
        if i < cut:
            prefix.append(Transition(before, f.action, after, signal, f.episode, f.step))
        if memory:
            before = np.r_[before, memory.vector()]
            memory.update(after)
            after = np.r_[after, memory.vector()]
        rows.append(StateTransition(State(before), f.action, State(after), signal,
                                    f.episode, f.step, history=hist))
        hist = advance_action_history(hist, f.action, 4)
    train, test = rows[:cut], rows[cut:]
    actions = sorted({r.action for r in train})
    result = dict(train=cut, test=len(test))
    for name in ("baseline", "concepts"):
        model = RidgeWorldModel(len(before), actions, history_dim=4, robust_mad=8., drop_terminal=True,
                                obs_dim=memory.obs_dim if memory else None,
                                memory_step_fn=memory.advance_window if memory else None)
        model.concept_lag = lag
        if name == "concepts":
            model.concepts = learn_concepts(prefix, train, model)
        model.fit(train)
        pred = model.predict_batch(np.stack([r.state.as_array() for r in test]),
                                   [r.action for r in test], [r.history for r in test])
        err = pred - np.stack([r.next_state.as_array() for r in test])
        if memory:
            err = err[:, :memory.obs_dim]
        result[name] = float(np.mean((err[:, -1] if synthetic else err) ** 2))
    result["selection"] = prefix.concept_rounds[-1]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trees", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {name: compare(example(name, 42), True)
               for name in ("xor", "nested", "distance", "linear", "lag")}
    reports["lag_window"] = compare(example("lag", 42), True, lag=True)
    for path in args.trees:
        tree = ExperienceTree.load(path)
        reports[path.name] = compare(tree)
        reports["window_" + path.name] = compare(tree, lag=True)
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf8")
    for name, r in reports.items():
        print(name, r["baseline"], r["concepts"], len(r["selection"]["graph"]["roots"]))
