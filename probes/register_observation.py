"""Offline tests for register observability. No probe scores enter a policy.

Run from the repository root with python probes/register_observation.py.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import (MemoryContext, MemoryNode, MemoryRegisterBank, Node,
                       NodeBank, RegisterObservation, State, SystemConfig)
from core.arch.factory import build_reference_system
from core.arch.reference import FittedQ
from core.arch.toy import CueDelayWalk
from core.arch.types import StateTransition


def readout(x, labels, train):
    x = np.column_stack((x, np.ones(len(x))))
    weights = np.linalg.lstsq(x[:train], labels[:train], rcond=None)[0]
    return x[train:] @ weights > 0


def swap_probe(seed=7, pairs=512):
    """Match a random key to one of two anonymous, oppositely bound values."""
    rng = np.random.default_rng(seed)
    views, permuted, labels = [], [], []
    axes = [(i, 0) for i in range(9)]
    bank = NodeBank([Node(i, str(i), "observed", i, i+1, True) for i in range(9)])
    names = RegisterObservation.feature_names(axes)
    layout = bank.internal_input_layout(names)
    for _ in range(pairs):
        q = rng.normal(size=8)
        q /= np.linalg.norm(q)
        other = rng.normal(size=8)
        other /= np.linalg.norm(other)
        query = [(i, 0, x) for i, x in enumerate(q)]
        sign = int(rng.choice([-1, 1]))
        for target in (sign, -sign):
            nodes = []
            for k, (key, val) in enumerate(((q, target), (other, -target))):
                parts = [(i, 0, x) for i, x in enumerate(key)] + [(8, 0, val)]
                nodes.append(MemoryNode.from_key(
                    k, "sample", [1., 0.],
                    context=MemoryContext(episode=0, step=k, schema="anonymous",
                                          nodes={"observed": parts})))
            for records, bucket in ((nodes, views), (nodes[::-1], permuted)):
                slots = MemoryRegisterBank(2)
                slots.sync(records)
                view = RegisterObservation.capture(
                    slots, query, before=(0, 3), schema="anonymous")
                state = view.annotate(bank.annotate(State(np.r_[q, 0.])), layout, axes)
                values = layout.input_values(state)
                bucket.append([values[name] for name in names])
            labels.append(target)
    x, y = np.asarray(views), np.asarray(labels)
    cut = 2 * (pairs // 2)
    # Remove the within-record products. Query, occupancy, similarity and
    # every individual column's marginal are identical within each pair.
    marginal = x[:, [not name.endswith((".product", ".similarity_product")) for name in names]]
    np.testing.assert_array_equal(marginal[::2], marginal[1::2])
    predicted = readout(x, y, cut)
    return dict(held_out_pairs=(len(y)-cut)//2,
                marginal_accuracy=float(np.mean(readout(marginal, y, cut) == (y[cut:] > 0))),
                joint_accuracy=float(np.mean(predicted == (y[cut:] > 0))),
                content_swap_flips=int(np.sum(predicted[::2] != predicted[1::2])),
                slot_swap_projection_changes=int(np.sum(np.any(x != np.asarray(permuted), axis=1))))


def shadow_choices(rows, train, held, actions, axes, *, quadratic=False):
    """Fit only on the one action and signal actually observed at each step."""
    def features(view):
        raw = np.array([x for _, _, x in view.query])
        return State(raw if axes is None else np.r_[raw, view.project(axes)])

    states = [features(view) for view in train]
    transitions = []
    for i, row in enumerate(rows):
        assert train[i].before == (row.episode, row.step)
        if row.signal.done:
            successor = State(np.zeros(states[i].dim))  # no terminal bootstrap
        else:
            assert train[i+1].before == (row.episode, row.step+1)
            successor = states[i+1]
        transitions.append(StateTransition(states[i], row.action, successor,
                                           row.signal, row.episode, row.step))
    value = FittedQ(states[0].dim, actions, quadratic=quadratic)
    value.fit(transitions)
    return np.array([actions[np.argmax(value.q_values(features(v)))] for v in held])


def delay_probe(slots, delay=5, worlds=128, seed=7, seed_base=10000):
    """Decode a past observation from the last decision of actual episodes."""
    bank = NodeBank([Node(0, "input", "observed", 0, 4, True)])
    model = build_reference_system(
        lambda seed: CueDelayWalk(seed=seed, delay=delay),
        config=SystemConfig(max_episode_steps=delay+1, seed=seed), node_bank=bank)
    train, test = [], []
    rows = model.collect_round(worlds*(delay+1), register_observer=train.append,
                               register_slots=slots)
    model.fit(rows)
    reference = model.evaluate(worlds, seed_base=seed_base, details=True)
    measured = model.evaluate(worlds, seed_base=seed_base, details=True, register_observer=test.append,
                              register_slots=slots)
    assert reference == measured
    first = [v for v in train + test if v.before[1] == 0]
    last = [v for v in train + test if v.before[1] == delay]
    assert len(first) == len(last) == 2 * worlds
    # The initial cue is used exclusively for the offline decoding test.
    y = np.asarray([v.query[1][2] - v.query[0][2] for v in first])
    obs = np.asarray([[x for _, _, x in v.query] for v in last])
    axes = [(0, i) for i in range(4)]
    x = RegisterObservation.batch(last, axes)
    decisions = {}
    for name, quadratic in (("linear", False), ("quadratic", True)):
        raw, bound = [shadow_choices(rows, train, last[worlds:], model.action_space,
                                     features, quadratic=quadratic)
                      for features in (None, axes)]
        decisions[name] = dict(raw=float(np.mean(raw == (y[worlds:] > 0))),
                               binding=float(np.mean(bound == (y[worlds:] > 0))),
                               changes=int(np.sum(raw != bound)))
    return dict(slots=slots, delay=delay, seed=seed, seed_base=seed_base, held_out_worlds=worlds,
                immediate_accuracy=float(np.mean(readout(obs, y, worlds) == (y[worlds:] > 0))),
                binding_accuracy=float(np.mean(readout(x, y, worlds) == (y[worlds:] > 0))),
                shadow_q=decisions,
                unchanged_policy_success=measured["success_rate"])


if __name__ == "__main__":
    print(json.dumps(dict(swaps=swap_probe(), delay=[delay_probe(n) for n in (2, 8)],
                          check=[delay_probe(n, delay=d, seed=s, seed_base=s*1000)
                                 for d, s in ((3, 17), (7, 27)) for n in (2, 8)]),
                     indent=2))
