"""Read-only endpoint relay audit on frozen, factual trajectories.

Only completed nonterminal words enter this diagnostic. The separate
transition_shadow_ab probe retains interrupted words and terminal labels.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.arch.dyadic_transition import DyadicTransition
from core.arch.types import advance_action_history
from probes.stage_guidance_transfer import build_transfer_system
from probes.transition_shadow_ab import CASES, ROOT


def capture(system, seed, worlds):
    """Read the committed window and circuit *before* choosing each action."""
    episodes = []
    act = system.policy.act

    def select(state, history):
        first = state.as_array().copy(), state.info["circuit"].copy(), history.copy()
        a = act(state, history=history)
        episodes[-1].append((*first, int(a)))
        return a

    with patch.object(system.policy, "act", select):
        for i in range(worlds):
            episodes.append([])
            system.evaluate(1, seed_base=9_300_000 + seed + i)
    return episodes


def measure(system, model, episodes):
    from core.arch.dyadic_relay import DyadicRelay

    memory = system.memory
    dim = memory.obs_dim
    bank = system.value.shadow_readout()
    nodes = bank.feature_provider.feature_nodes
    rc = bank.feature_provider.node_bank.circuit_field
    coupling = rc.coupling_matrix(nodes, bank.feature_provider.edge_bank)
    start = perf_counter()
    relay = DyadicRelay(model, memory, rc, nodes, coupling)
    compile_seconds = perf_counter() - start
    results = {}

    def advance(state, previous, obs):
        shifted = memory.advance_window(state[:, dim:], obs)
        after = np.column_stack((obs, shifted))
        return after, rc.advance_batch(after, nodes, previous, coupling)

    for h in (4, 8, 16, 32):
        rows = []
        for i, episode in enumerate(episodes):
            for j in range(i % 4, len(episode) - h, 4):
                state, circuit, history, _ = episode[j]
                actions = tuple(r[3] for r in episode[j:j+h])
                if model.path(state[:dim], history, actions) is not None:
                    rows.append((state, circuit, history, actions, episode[j+h]))
        if not rows:
            results[h] = {"n": 0}
            continue
        state, circuit, histories, actions, end = zip(*rows)
        state, circuit = np.stack(state), np.stack(circuit)
        truth = np.stack([r[0] for r in end])
        truth_rc = np.stack([r[1] for r in end])

        def fast():
            return [relay.predict(x, hist, word, cap)
                    for x, cap, hist, word, _ in rows]

        start = perf_counter()
        jump = fast()
        cold = perf_counter() - start
        if any(p is None for p in jump):
            raise RuntimeError("unsupported relay in a supported comparison")
        start = perf_counter()
        fast()
        repeated = perf_counter() - start
        lifted, lifted_rc = map(np.stack, zip(*jump))

        # Paired reference under the same learned motion, same action word.
        start = perf_counter()
        path = np.stack([model.path(x[:dim], hist, word) for x, _, hist, word, _ in rows])
        step, step_rc = state, circuit
        for t in range(h):
            step, step_rc = advance(step, step_rc, path[:, t])
        batched = perf_counter() - start
        # Give the naive shortcut even the correct endpoint window.
        once = rc.advance_batch(step, nodes, circuit, coupling)
        np.testing.assert_allclose(lifted, step, atol=1.e-8, rtol=1.e-8)
        np.testing.assert_allclose(lifted_rc, step_rc, atol=1.e-8, rtol=1.e-8)

        # One more step of every action under identical latent conditions.
        # These counterfactuals never enter the tree or the real model.
        successors = []
        for x, _, hist, word, _ in rows:
            for a in word:
                hist = advance_action_history(hist, a, model.history_size)
            successors.append(hist)
        risk_errors, value_errors = [], []
        for a in system.action_space:
            next_obs = np.stack([model.path(x[:dim], hist, (a,))[0]
                                 for x, hist in zip(step, successors)])
            next_lifted = np.stack([model.path(x[:dim], hist, (a,))[0]
                                    for x, hist in zip(lifted, successors)])
            sx, sc = advance(step, step_rc, next_obs)
            lx, lc = advance(lifted, lifted_rc, next_lifted)
            _, oc = advance(step, once, next_obs)
            np.testing.assert_allclose(lx, sx, atol=1.e-8, rtol=1.e-8)
            np.testing.assert_allclose(lc, sc, atol=1.e-8, rtol=1.e-8)
            risk, value = bank.decision_batch(np.vstack((sx, lx, sx)),
                                              circuits=np.vstack((sc, lc, oc)))
            risk = risk.reshape(3, -1)
            value = value.reshape(3, -1)
            risk_errors.append(np.abs(risk[1:] - risk[0]))
            value_errors.append(np.abs(value[1:] - value[0]))

        def summary(arrays):
            errors = np.concatenate(arrays, axis=1)
            return {name: dict(mae=float(err.mean()), changed=int(np.sum(err > 1.e-8)))
                    for name, err in zip(("relay", "endpoint_only"), errors)}

        results[h] = dict(
            n=len(rows), actions=len(system.action_space),
            motion_mae=float(np.mean(np.abs(lifted[:, :dim] - truth[:, :dim]))),
            circuit_mae_against_truth=float(np.mean(np.abs(lifted_rc - truth_rc))),
            max_state_difference=float(np.max(np.abs(lifted - step))),
            max_circuit_difference=float(np.max(np.abs(lifted_rc - step_rc))),
            endpoint_only_circuit_mae=float(np.mean(np.abs(once - step_rc))),
            risk=summary(risk_errors), value=summary(value_errors),
            seconds=dict(relay=cold, repeated=repeated, step_batch=batched))
    return dict(compile_seconds=compile_seconds, relay=relay.report(), horizons=results)


def run(args):
    task, seed, worlds = args
    system = build_transfer_system(task, seed, "review", stage_value_mode="validated",
                                   stage_event_horizons=(6, 16, 32, 64),
                                   world_rule_quick_screen=True)
    cfg = system.config
    data = []
    for i in range(6):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        data.extend(system.collect_round())
        system.fit(data)
    model = DyadicTransition(history_size=cfg.max_history)
    model.fit(system.experience_tree)
    episodes = capture(system, seed, worlds)
    with system.evaluation_mode():
        report = measure(system, model, episodes)
    return dict(task=task, seed=seed, worlds=worlds, **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--output", type=Path, default=ROOT/"transition_relay.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        payload = list(pool.map(run, [(t, s, args.worlds) for t, s in CASES]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, allow_nan=False, indent=2), encoding="utf-8")
