"""Decompose action contrasts before the first lossy pruning of joint R6.

The two leading actions see the same prefix and the same trailing actions.
Only the real policy chooses the executed action. No alternative is labelled.
Requires the caches from probes.joint_cartpole_trace.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np

from probes.joint_cartpole_trace import OUT, SEEDS, TASK, TEST, reference, restore, training_state
from probes.joint_quality import build


def compare(seed, worlds=8):
    system = restore(OUT / "cache", seed, "full")
    system.transition_shadow = None
    value, plan = system.value, system.planner
    assert value.field.pain_horizon == 1 and plan.hop_steps == 2
    weight = value.fast_risk_head.weights.copy() * value.fast_risk_scale
    ordering, observed = {}, {}
    act = system.policy.act
    prune = plan._prune_indices
    predict = type(value)._predict_features
    slow = value.field.predict_batch
    result = {8: [], 16: []}
    before = training_state(system)
    traces = np.load(OUT / "cache" / f"{seed}_full.npz")
    lengths = traces["lengths"][:worlds]
    times = iter(np.concatenate([np.arange(n) for n in lengths]))
    actions = []

    def first_prune(cost, first_action, choices, **kwargs):
        keep = prune(cost, first_action, choices, **kwargs)
        if len(cost) == 4 and not ordering:
            assert np.array_equal(first_action, np.repeat(choices, 2))
            assert sorted(choices) == [0, 1] and len(keep) == 4
            ordering.update(undo=np.argsort(keep), flip=choices[0] == 1)
        return keep

    def slow_batch(features, *args, **kwargs):
        pred = slow(features, *args, **kwargs)
        if len(features) in result and len(features) not in observed:
            observed[len(features)] = (features.copy(), pred[0].copy())
        return pred

    def batch(bank, features, *, count):
        out = predict(bank, features, count=count)
        if bank is not value:
            return out
        n = len(features)
        if n in observed and len(observed[n]) == 2:
            assert np.array_equal(features, observed[n][0])
            observed[n] += (out[0].copy(),)
        return out

    def choose(state, history):
        step = next(times)
        ordering.clear()
        observed.clear()
        action = act(state, history=history)
        assert action == traces["actions"][len(actions)]
        actions.append(action)
        if step < 50:
            for n in result:
                features, base, total = observed[n]
                # The first pruning reorders four pairs, discarding none.
                # Depths 3 and 4 then tile each pair with all action suffixes.
                ids = np.arange(n).reshape(4, -1)[ordering["undo"]].reshape(2, -1)
                zero, one = ids[::-1] if ordering["flip"] else ids
                parts = (features[one] - features[zero]) * weight
                result[n].append((parts, base[one]-base[zero], total[one]-total[zero]))
        return action

    with patch.object(system.policy, "act", choose), patch.object(plan, "_prune_indices", first_prune), \
            patch.object(value.field, "predict_batch", slow_batch), patch.object(type(value), "_predict_features", batch):
        test = system.evaluate(worlds, seed_base=TEST+seed, details=True)
    assert test["world_steps"] == reference(seed, "full")["evaluation"]["world_steps"][:worlds]
    assert before == training_state(system)
    assert np.array_equal(weight, value.fast_risk_head.weights * value.fast_risk_scale)
    provider = value.feature_provider
    core = provider.core_feature_indices
    labels = dict(zip(core, [n.name for n in provider.feature_nodes]))
    columns = {}
    for n, samples in result.items():
        parts, base, total = [np.concatenate(a) for a in zip(*samples)]
        fast = parts.sum(axis=1)
        actual = total-base
        signed = parts.mean(axis=0)
        largest = np.argsort(-np.abs(signed))[:10]
        columns[str(int(np.log2(n)))] = dict(
            pairs=len(fast), mean_base=float(base.mean()), base_equal=int((base==0).sum()),
            mean_raw=float(fast.mean()), mean_effective=float(actual.mean()),
            risk_cost_delta=float(plan.risk_weight*actual.mean()),
            negative=int((actual<0).sum()), positive=int((actual>0).sum()),
            top=[dict(index=int(k), channel=labels.get(k, "derived"), raw=float(signed[k]))
                 for k in largest])
    return dict(seed=seed, worlds=worlds, steps=len(actions), contrast=columns)


def sensitivity(seed, mode):
    row = json.loads((OUT / f"{seed}_contrast.json").read_text(encoding="utf8"))
    selected = row["contrast"]["4"]["top"][:6]
    indices = [k["index"] for k in selected]
    # Check how much of the final direction was already present at cold start.
    original = reference(seed, "full")
    first, _ = build(TASK, seed, "full", 6)
    first.begin_training_round()
    first.behavior.epsilon = first.config.epsilon
    batch = first.collect_round()
    h = sha256()
    for r in batch:
        h.update(repr((r.episode, r.step, tuple(r.obs), r.action,
                       tuple(r.next_obs), r.signal)).encode())
    assert h.hexdigest() == original["train"][0]["digest"]
    first.fit(batch)
    initial = first.value.fast_risk_head.weights[indices]
    system = restore(OUT / "cache", seed, "full")
    system.transition_shadow = None
    head = system.value.fast_risk_head
    final = head.weights[indices]
    if mode == "knockout":
        head.weights[indices] = 0.
    elif mode == "only":
        head.weights.fill(0.)
        head.weights[indices] = final
    elif mode == "scale":
        system.value.fast_risk_scale *= .01
    else:
        raise ValueError(mode)
    before = training_state(system)
    # Exclude the eight trajectories used for the feature ranking.
    start = row["worlds"]
    choices = []
    act = system.policy.act

    def choose(state, history):
        choices.append(float(state.as_array()[2]))
        return act(state, history=history)

    with patch.object(system.policy, "act", choose):
        test = system.evaluate(24-start, seed_base=TEST+seed+start, details=True)
    assert before == training_state(system)
    old = original["evaluation"]["world_steps"][start:]
    new = test["world_steps"]
    diff = np.asarray(new) - np.asarray(old)
    angles = [choices[i+20] for i, n in zip(np.cumsum([0]+new[:-1]), new) if n > 20]
    return dict(seed=seed, mode=mode, indices=indices, r1=initial.tolist(), r6=final.tolist(), offset=start,
                negative_angle_20=sum(a < 0 for a in angles), measured=len(angles),
                original=old, ablated=new, wins=int((diff>0).sum()), ties=int((diff==0).sum()),
                old_mean=float(np.mean(old)), new_mean=float(np.mean(new)))


def learning(seed):
    """Replay actual updates and verify the exact trained direction against the frozen head."""
    from probes.joint_switch_diagnosis import system

    s = system(TASK, seed, "full")
    original = reference(seed, "full")
    columns = json.loads((OUT / f"{seed}_knockout.json").read_text(encoding="utf8"))["indices"]
    head = s.value.fast_risk_head
    clock = np.asarray(s.value.feature_provider.core_feature_indices)[4::5]
    update = head.update
    rows, report, samples = [], [], []
    digest = sha256()

    def record(state, error):
        before = head.weights[columns]
        norm = 1. + float(state @ state)
        rate = head.learning_rate / norm
        fraction = float(state[clock] @ state[clock]) / norm
        answer = update(state, error)
        samples.append((rate, fraction, head.weights[columns]-before))
        return answer

    with patch.object(head, "update", record):
        for i in range(6):
            samples.clear()
            s.begin_training_round()
            s.behavior.epsilon = max(s.config.min_epsilon, s.config.epsilon * s.config.epsilon_decay**i)
            batch = s.collect_round()
            assert len(samples) == len(batch)
            for r in batch:
                digest.update(repr((r.episode, r.step, tuple(r.obs), r.action,
                                    tuple(r.next_obs), r.signal)).encode())
            assert digest.hexdigest() == original["train"][i]["digest"]
            rows.extend(batch)
            s.fit(rows)
            rates, fractions, deltas = map(np.asarray, zip(*samples))
            terminal = np.array([bool(r.signal.done) for r in batch])
            report.append(dict(round=i+1, digest=digest.hexdigest(), terminal=int(terminal.sum()),
                               median_rate=float(np.median(rates)), clock_share=float(np.median(fractions)),
                               terminal_rate=float(np.median(rates[terminal])) if terminal.any() else None,
                               weight=head.weights[columns].tolist(),
                               terminal_change=deltas[terminal].sum(axis=0).tolist(),
                               other_change=deltas[~terminal].sum(axis=0).tolist()))
    trained = restore(OUT / "cache", seed, "full")
    np.testing.assert_array_equal(head.weights, trained.value.fast_risk_head.weights)
    return dict(seed=seed, columns=columns, clock=clock.tolist(), rounds=report)


def save(job):
    seed, mode = job
    if mode == "learning":
        row = learning(seed)
    else:
        row = compare(seed) if mode == "contrast" else sensitivity(seed, mode)
    (OUT / f"{seed}_{mode}.json").write_text(json.dumps(row, indent=2, allow_nan=False),
                                               encoding="utf8")
    print(seed, mode, row.get("new_mean", row.get("steps", "verified")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = ("contrast", "knockout", "only", "scale", "learning")
    parser.add_argument("--mode", choices=(*phases, "all"), default="contrast")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=2) as pool:
        modes = phases if args.mode == "all" else (args.mode,)
        for mode in modes:
            list(pool.map(save, [(seed, mode) for seed in SEEDS]))
