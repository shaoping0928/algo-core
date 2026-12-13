"""Anonymous rule audit. Rules live only in test environments and offline scoring."""
import argparse
from copy import copy
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from core.arch import build_search_system, build_symbol_world, Signal, SystemConfig, WindowMemory
from core.arch.concepts import ConceptGraph, _expand
from core.arch.symbol_world import _softmax


SEEDS = (7, 23, 41)
BITS = np.array(list(product((0, 1), repeat=4)))
FILL = np.asarray(list(permutations((6, 7, 8))))
TRAIN_ORDER = FILL[[0, 3, 4]]
TEST_ORDER = FILL[[1, 2, 5]]
SYMBOL_TASKS = ("copy", "xor", "nested", "select", "delay", "recent", "distinct")


def rule(name, bits):
    a, b, c, query = bits.T
    return {"copy": a, "xor": a ^ b, "nested": (a & b) ^ c,
            "select": np.where(query, b, a), "delay": a, "recent": query, "distinct": a ^ b}[name]


def records(name, rng, blocks, held_out=False):
    # The first two values deliberately share symbols. The query occurs
    # after a distractor. Every combination is balanced separately per block.
    order = TEST_ORDER if held_out else TRAIN_ORDER
    bits = np.vstack([BITS[rng.permutation(len(BITS))] for _ in range(blocks)])
    repeats = 11 if name == "delay" else 1
    fill = order[rng.integers(3, size=(len(bits), repeats))].reshape(len(bits), -1)
    a, b, c, q = bits.T
    rows = np.column_stack((np.full(len(a), 1), a+2, b+(14 if name == "distinct" else 2), c+4, fill,
                            q+9, np.full(len(a), 11), rule(name, bits)+12))
    return rows, bits


def snapshots(model, rows):
    # Continuous real prefixes. The current answer has not been observed.
    result = []
    state = None
    for i in range(0, len(rows), 128):
        block = rows[i:i+128]
        x, state = model._rollout_circuit_window_cpu(block.reshape(1, -1), state)
        result.append(x[0, rows.shape[1]-2::rows.shape[1]])
    x = np.vstack(result)
    return x, model._hidden(x)[0], model._batch_logits(x)


def decode(train, test, labels, truth):
    # Diagnostic only. A linear decoder has no connection back into the model.
    x, z = train.astype(float), test.astype(float)
    center, scale = x.mean(axis=0), x.std(axis=0).clip(1.e-5)
    x, z = (x-center)/scale, (z-center)/scale
    w = np.linalg.solve(x.T @ x + .001*len(x)*np.eye(x.shape[1]), x.T @ (labels-.5))
    return ((z @ w > 0) == truth).mean(axis=0).tolist()


def symbol_run(name, seed):
    rng = np.random.default_rng(seed)
    # Changing physical IDs must preserve all input roles and both answers.
    ids = np.r_[0, rng.permutation(np.arange(1, 14))]
    if name == "distinct":
        ids = np.random.default_rng(seed+200).permutation(np.arange(1, 16))
        ids = np.r_[0, ids]
    train, bits = records(name, rng, 512)
    seen, _ = records(name, rng, 64)
    test, unknown = records(name, rng, 64, True)
    answers = ids[12:14]
    out = []
    for count in (512, 2048, 8192):
        model = build_symbol_world([str(i) for i in range(len(ids))], seed=seed,
                                   propagation="conditional", trace_scale=8.,
                                   hidden_dim=64, batch_size=64)
        stream = ids[train[:count]].ravel()
        model.fit_stream(stream, epochs=1, stream_chunks=8, window_steps=128)
        assert model.total_tokens_trained == len(stream)-1
        a, b, _ = snapshots(model, ids[train[:min(count, 2048)]])
        x, h, logits = snapshots(model, ids[test])
        _, _, familiar = snapshots(model, ids[seen])
        truth = np.column_stack((unknown, test[:, -1]-12))
        labels = np.column_stack((bits, train[:, -1]-12))[:len(a)]
        probs = _softmax(logits)
        # Paired queries at exactly the same pre-record state. Change one
        # cause only, and require the full-vocabulary top choice to flip.
        prefix = ids[test[:, :-1]]
        alternative = test[:, :-1].copy()
        which = np.ones(len(test), int)
        if name == "nested":
            which.fill(3)
        if name == "select":
            which += unknown[:, 3]
        if name == "recent":
            which.fill(4)
        alt_bits = unknown.copy()
        alt_bits[np.arange(len(test)), which-1] ^= 1
        pos = np.where(which == 4, test.shape[1]-3, which)
        alternative[np.arange(len(test)), pos] += 1-2*unknown[np.arange(len(test)), which-1]
        assert np.all(rule(name, alt_bits) != truth[:, -1])
        # Use each record's real preceding state, including previous answer.
        all_x = model._rollout_circuit_batch(ids[test].reshape(1, -1))[0]
        prior = all_x[len(test[0])-1::len(test[0])][:-1]
        v = model.vocab_size
        carry = (prior[:, v:5*v:4], prior[:, v+1:5*v:4], prior[:, 5*v:])
        def branch(values):
            return model._rollout_circuit_window_cpu(values[1:], carry)[0][:, -1]
        np.testing.assert_allclose(branch(prefix), x[1:], atol=1e-6)
        other = model._batch_logits(branch(ids[alternative]))
        real = logits.argmax(1) == ids[test[:, -1]]
        correct_both = real[1:] & (other.argmax(1) == answers[1-truth[1:, -1]])
        edge_free = h @ model.W2 + model.b2
        different = unknown[:, 0] != unknown[:, 1]
        match = ~different
        flipped = prefix.copy()
        flipped[:, -2] = ids[10-unknown[:, 3]]
        swapped_logits = model._batch_logits(branch(flipped))
        swapped = swapped_logits.argmax(1)
        selects = different[1:] & real[1:] & (swapped == answers[1-truth[1:, -1]])
        effect = (logits[1:, answers[0]] - logits[1:, answers[1]] -
                  other[:, answers[0]] + other[:, answers[1]]) * (1-2*truth[1:, -1])
        details = dict(answer_pair=float((logits[:, answers].argmax(1) == truth[:, -1]).mean()),
                       equal=float(real[match].mean()), different=float(real[different].mean()),
                       paired_direction=float(np.mean(effect > 0)),
                       query_pair=float(selects.sum()/different[1:].sum()) if name == "select" else None)
        if name == "select":
            j = int(np.flatnonzero(different[1:])[0])+1
            details["query_example"] = dict(bits=unknown[j].tolist(), expected=int(truth[j, -1]),
                                            before=probs[j, answers].tolist(),
                                            after=_softmax(swapped_logits[j-1])[answers].tolist())
            details["query_trials"] = int(different[1:].sum())
            details["query_success"] = int(selects.sum())
        def show(i):
            return dict(bits=unknown[i].tolist(), expected=int(truth[i, -1]),
                        probabilities=probs[i, answers].tolist(),
                        alternate=_softmax(other[i-1])[answers].tolist(),
                        edge_delta=(logits-edge_free)[i, answers].tolist())
        failed = np.flatnonzero(~correct_both)
        out.append(dict(**details, records=count, inputs=len(stream), familiar=float(np.mean(
                        familiar.argmax(1) == ids[seen[:, -1]])), held_out=float(real.mean()),
                        paired=float(correct_both.mean()), trace=show(1),
                        first_failure=show(1+int(failed[0])) if len(failed) else None,
                        nll=float(-np.log(probs[np.arange(len(test)), ids[test[:, -1]]]).mean()),
                        muted=float(np.mean(edge_free.argmax(1) == ids[test[:, -1]])),
                        state_decode=decode(a, x, labels, truth), hidden_decode=decode(b, h, labels, truth)))
    return dict(task=name, seed=seed, ids=ids.tolist(), rows=out)


def midpoint_view(value, encoded):
    """Rescore with a private copy. No target column or labels are supplied."""
    view = value.shadow_readout()
    assert view.field is not value.field
    features = np.stack([r.next_state.as_array() for r in value._transitions(encoded)])
    binary = {}
    for col in value.feature_provider.core_feature_indices:
        levels = np.unique(features[:, col])
        if len(levels) == 2:
            binary[col] = levels
    snapshots, changed = [], 0
    for cols, pain, pre, packed in value.field._snapshots:
        offsets, fs, ts, left, right, vs, depth = packed
        thresholds = ts.copy()
        for j, col in enumerate(cols):
            if col in binary:
                lo, hi = binary[col]
                mask = (fs == j) & (left != right) & (ts == lo)
                thresholds[mask] = .5*(lo+hi)
                changed += int(mask.sum())
        snapshots.append((cols, pain, pre, (offsets, fs, thresholds, left, right, vs, depth)))
    view.field._snapshots = snapshots
    before = value.field.predict_batch(features)
    after = view.field.predict_batch(features)
    np.testing.assert_array_equal(before, after)
    return view, changed


def decision_trace(system, state, target):
    # Read the deployed readout, keeping the same imagined circuits fixed.
    world, value = system.world, system.value
    states = np.repeat(state.as_array()[None], 2, axis=0)
    nxt = world.predict_batch(states, np.arange(2))
    provider = value.feature_provider
    circuit = provider.node_bank.circuit_field
    nodes = provider.feature_nodes
    coupling = circuit.coupling_matrix(nodes, provider.edge_bank)
    snapshots = np.repeat(state.info["circuit"][None], 2, axis=0)
    circuits = circuit.advance_batch(nxt, nodes, snapshots, coupling)
    results = {}
    for label, factor in (("actual", None), ("endpoint", 1.), ("inside", 1.-1e-8), ("outside", 1.+1e-8)):
        x = nxt.copy()
        if factor is not None:
            x[:, target] = np.sign(x[:, target])*factor
        risk, val = value.decision_batch(x, circuits=circuits)
        results[label] = dict(estimate=x[:, target].tolist(), risk=risk.tolist(), value=val.tolist())
    return results


def split_values(system, target):
    field = system.value.field
    provider = system.value.feature_provider
    feature = list(provider.core_feature_indices)[target]
    thresholds = []
    for cols, _, _, packed in field._snapshots:
        _, fs, ts, ls, rs, _, _ = packed
        if feature in cols:
            thresholds.extend(ts[(fs == list(cols).index(feature)) & (ls != rs)].tolist())
    return thresholds


CONTROL_TASKS = ("xor", "nested", "lag1", "lag2", "choice", "triple_choice", "reverse")


class BitsWorld:
    obs_dim = 4
    action_space = (0, 1)

    def __init__(self, seed, task, order, reverse=False):
        self.rng = np.random.default_rng(seed)
        self.task = task
        self.order = order
        self.reverse = reverse

    def reset(self):
        self.past = [0, 0]
        self.x = self.rng.integers(2, size=4)
        return (2.*self.x-1)[self.order]

    def step(self, action):
        a, b, c = self.x[:3]
        y = outcome(self.task, a, b, c, self.past, action, self.reverse)
        self.past = [a, self.past[0]]
        self.x = np.r_[self.rng.integers(2, size=3), int(y)]
        reward = float(y) if "choice" in self.task else 0.
        return (2.*self.x-1)[self.order], Signal(dopamine=reward), False


def outcome(task, a, b, c, past, action, reverse=False):
    return {"xor": a ^ b, "nested": (a & b) ^ c, "lag1": a ^ past[0],
            "lag2": a ^ past[1], "choice": a ^ action ^ int(reverse), "triple_choice": a ^ b ^ action,
            "reverse": a ^ b ^ int(reverse)}[task]


class RandomActions:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed+900)

    def act(self, state, history=None):
        return int(self.rng.integers(2))


def name_root(graph, key):
    node = graph.nodes[key]
    op = node["op"]
    if op in ("input", "action", "const"):
        return op+str(node["value"])
    return op+"("+",".join(name_root(graph, c) for c in node["children"])+")"


def exact_rules(graph, keys, values, truth):
    """A single column or its complement suffices on the full table."""
    hits = []
    pos, neg = np.flatnonzero(truth)[0], np.flatnonzero(~truth.astype(bool))[0]
    for k in keys:
        y = values[k]
        if y[pos] != y[neg] and np.array_equal(y, np.where(truth, y[pos], y[neg])):
            hits.append(name_root(graph, k))
    return hits


def table(task, order, reverse, scale=1.):
    # Exhaustive audit includes independent nuisance, history and action values.
    raw = np.array(list(product((0, 1), repeat=13 if task.startswith("lag") else 7)))
    a, b, c, z, d, e, actions = raw[:, :7].T
    truth = outcome(task, a, b, c, (d, e), actions, reverse)
    x = (2.*raw[:, :4]-1)[:, order]*scale
    if task.startswith("lag"):
        prev = (2.*raw[:, [4, 7, 8, 9]]-1)[:, order]*scale
        old = (2.*raw[:, [5, 10, 11, 12]]-1)[:, order]*scale
        x = np.column_stack((x, x, prev, old))
    return x, actions, truth


def control_run(task, seed, *, adaptive_replay=False, reversals=None):
    rng = np.random.default_rng(seed+300)
    order = rng.permutation(4)
    target = int(np.flatnonzero(order == 3)[0])
    lag = task.startswith("lag")
    reverse = False
    system = build_search_system(
        lambda s: BitsWorld(s, task, order, reverse),
        config=SystemConfig(seed=seed, horizon=1, max_episode_steps=256, max_history=0,
                            steps_per_round=256, gamma=.5),
        memory=WindowMemory(4, history=3) if lag else None,
        adaptive_replay=adaptive_replay, concept_growth=True, node_circuit_gpu=False,
        n_trees=8, step_stride=1)
    system.behavior = RandomActions(seed)
    tree, world = system.experience_tree, system.world
    rows, results = [], []
    if reversals is None:
        reversals = [False]*3 + [True]*6 if task == "reverse" else [False]*6
    for epoch, reverse in enumerate(reversals):
        system.begin_training_round()
        batch = system.collect_round()
        previous = tree.concept_rounds[-1]["graph"] if tree.concept_rounds else None
        rows.extend(batch)
        encoded = system.fit(rows)
        event = tree.concept_rounds[-1]
        assert event["count"] == len(batch) and event["stop"] == len(rows)
        x, actions, truth = table(task, order, reverse)
        # Regenerate exactly the same proposal pool before shortlisting.
        graph = ConceptGraph.restore(previous) if previous else ConceptGraph()
        start, cut = event["start"], event["validation_start"]
        features = np.asarray([tree.concept_input(i, world.concept_lag) for i in range(start, cut)])
        acts = np.array([r.action for r in batch[:cut-start]])
        pool, _, _ = _expand(graph, features, acts, start)
        values = graph.evaluate(world.concept_inputs(x), actions)
        exact = exact_rules(graph, pool, values, truth)
        deployed = world.concepts.roots if world.concepts else []
        selected = exact_rules(graph, deployed, values, truth)
        simple = copy(world)
        simple.concepts = None
        simple.fit(encoded)
        pred = world.predict_batch(x, actions)[:, target]
        recent = copy(world)
        recent.fit(encoded[-len(batch):])
        fresh = recent.predict_batch(x, actions)[:, target]
        ref = simple.predict_batch(x, actions)[:, target]
        new_x = table(task, order, reverse, .70)[0]
        shifted = world.predict_batch(new_x, actions)[:, target]
        witnessed = [f for f in tree.frames[start:event["stop"]] if f.prediction is not None]
        misses = [f.step for f in witnessed if (f.prediction[target] > 0) != (f.after[target] > 0)]
        result = dict(n=len(rows), pool=len(pool), proposed=exact, retained=selected,
                      recent_only=float(((fresh > 0) == truth).mean()),
                      expressions=[name_root(graph, k) for k in deployed],
                      validation=[event["baseline"], event["candidate"]],
                      baseline=float(((ref > 0) == truth).mean()),
                      accuracy=float(((pred > 0) == truth).mean()),
                      shifted=float(((shifted > 0) == truth).mean()),
                      mse=float(np.mean((pred-(2*truth-1))**2)),
                      real_before_fit=1.-len(misses)/len(witnessed) if witnessed else None,
                      recorded_predictions=len(witnessed), error_steps=misses,
                      example=dict(observation=x[0].tolist(), actions=actions[:2].tolist(),
                                   predicted=pred[:2].tolist(), expected=truth[:2].tolist()))
        if "choice" in task:
            chosen, expected, evidence, traces = [], [], [], []
            mid_actions = []
            system.planner.audit_sink = []
            with system.evaluation_mode():
                view, result["changed_thresholds"] = midpoint_view(system.value, encoded)
                for pos in range(0, len(x), 8):
                    obs = x[pos]
                    system._reset_node_circuit(obs)
                    state = system.state(obs, np.zeros(0))
                    chosen.append(int(system.policy.act(state, history=np.zeros(0))))
                    traces.append(decision_trace(system, state, target))
                    audit = system.planner.audit_sink[-1]
                    np.testing.assert_allclose(audit["term_spread"], np.ptp(traces[-1]["actual"]["value"]), atol=1e-10)
                    np.testing.assert_allclose(audit["term_mean"], np.mean(traces[-1]["actual"]["value"]), atol=1e-10)
                    mid_plan = system.planner.plan(state, world, view, system.objective,
                                                   system.action_space, np.zeros(0))
                    mid_actions.append(int(mid_plan.first_action))
                    expected.append(int(truth[pos+1]))
                    evidence.append([float(pred[pos]), float(pred[pos+1])])
            system.planner.audit_sink = None
            expected = np.asarray(expected)
            result["splits"] = split_values(system, target)
            result["decisions"] = traces
            for label in traces[0]:
                val = np.array([t[label]["value"] for t in traces])
                result[label+"_ties"] = int(np.sum(val[:, 0] == val[:, 1]))
                result[label+"_correct"] = float(np.mean(val.argmax(1) == expected))
            result.update(midpoint=float(np.mean(mid_actions == expected)),
                          planner=float(np.mean(chosen == expected)),
                          world_rank=float(np.mean(np.argmax(evidence, axis=1) == expected)),
                          plan_trace=dict(predictions=evidence, chosen=chosen, midpoint=mid_actions,
                                          expected=expected.tolist()))
            switched = epoch > 0 and reverse != reversals[epoch - 1]
            if switched or epoch == len(reversals) - 1:
                # Evaluate on fresh live streams. No imagined branch enters replay.
                original = system.value
                count = len(tree.frames)
                try:
                    for label, readout in (("frozen", original), ("shadow", view)):
                        system.value = system.policy.value = readout
                        run = system.evaluate(worlds=2, seed_base=10000+seed*10, details=True)
                        result[label+"_returns"] = run["world_returns"]
                        assert len(tree.frames) == count
                finally:
                    system.value = system.policy.value = original
        if adaptive_replay:
            result["replay"] = dict(world.replay_gate.report)
        results.append(result)
    return dict(task=task, seed=seed, columns=order.tolist(), rows=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/learning_quality_audit"))
    p.add_argument("--step", choices=("symbols", "control", "all"), default="all")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for group in ("symbols", "control"):
            if args.step not in (group, "all"):
                continue
            fn, tasks = (symbol_run, SYMBOL_TASKS) if group == "symbols" else (control_run, CONTROL_TASKS)
            jobs = [pool.submit(fn, name, seed) for seed in SEEDS for name in tasks]
            results = [job.result() for job in jobs]
            (args.out/f"{group}.json").write_text(json.dumps(results, indent=2, allow_nan=False))
            print(group, len(results), flush=True)


if __name__ == "__main__":
    main()
