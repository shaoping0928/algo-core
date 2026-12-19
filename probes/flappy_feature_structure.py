"""Trace edge columns to their operators and splits on fixed factual paths.

The alternate forests receive the same arrivals and fitted targets. They never
choose actions, change the feature bank, or see the validation suffix at fit.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np

from probes.architecture_flow_audit import ROOT, build


OPS = ("related", "energy", "product", "mismatch", "incoming",
       "local_incoming", "incoming_energy")


def columns(provider):
    assert (provider.include_values and provider.include_input_edges and not provider.max_regions
            and not provider.normalize and provider.edge_features == len(OPS))
    result = {}
    offset = 0
    nodes = provider.feature_nodes
    for j, node in enumerate(nodes+provider.input_nodes):
        if j < len(nodes):
            offset += node.dim
        for op in OPS:
            result[offset] = (node.name, op)
            offset += 1
    return result


def split_use(packed, keep):
    offsets, fs, ts, ls, rs, _, _ = packed
    def column(i):
        assert fs[i] < 2*len(keep)
        return keep[fs[i] % len(keep)]
    ids = np.flatnonzero(ls != rs)
    return dict(counts=dict(Counter(column(i) for i in ids)),
                roots=[dict(col=column(i), absolute=bool(fs[i] >= len(keep)), threshold=ts[i])
                       for i in offsets if ls[i]!=rs[i]])


def unique_columns(x, ids):
    # Count numerically identical columns on the training arrivals.
    keep = []
    for i in ids:
        if not any(np.max(np.abs(x[:, i]-x[:, j])) < 1e-9 for j in keep):
            keep.append(i)
    return keep


def geometry(provider, states):
    _, center, scale, a, d = provider._edge_cache["layout"]
    x = np.stack([s.state.as_array() for s in states])
    assert x.shape[1] == 18 and np.array_equal(x[:, :6], x[:, 6:12])
    z = np.tanh((x-center)/scale)
    other = np.column_stack([z, np.zeros((len(z), 3))])
    near, incoming = z @ a, z @ d
    energy = (z**2) @ np.abs(a)
    block = np.stack([near, energy, near*other,
                      energy - 2*near*other + other**2*np.abs(a).sum(axis=0),
                      incoming, other*incoming, (z**2)@np.abs(d)], axis=2)
    np.testing.assert_allclose(block, provider._edge_block(x, provider.feature_nodes), atol=1e-12)
    ids = np.arange(18)
    off = a[:,:18][~np.eye(18,dtype=bool)]
    # Nearest/second horizontal pipe offsets and their memory slots.
    horizontal = [2,4,8,10,14,16]
    same_step = {}
    for r in states:
        same_step.setdefault(r.step, []).append(r.state.as_array())
    shared = [np.ptp(y, axis=0) for y in same_step.values() if len(y)>1]
    return dict(center=center.tolist(), scale=scale.tolist(), association=a.tolist(), directed=d.tolist(),
                association_range=[off.min(), off.max()], self_loops=bool(
                    np.allclose(d[:,:18], np.eye(18)) and not d[:,18:].any()),
                association_at_inputs=np.count_nonzero(a[:,18:], axis=0).tolist(),
                input_names=[n.name for n in provider.input_nodes],
                positions=horizontal, direct=np.flatnonzero(np.ptp(x, axis=0)>0).tolist(),
                shared_steps=len(shared),
                same_at_all_shared_steps=ids[np.max(shared, axis=0)<1e-7].tolist() if shared else [])


def describe(s, encoded, built):
    readout = s.value
    p, field = readout.feature_provider, readout.field
    keep = list(field.keep_cols)
    edges = columns(p)
    chosen = [k for k in keep if k in edges]
    heads = {name: split_use(packed, keep) for name, packed in (
        ("risk", field._pain_packed), ("value", field._val_packed))}
    x = built.xs
    unique = unique_columns(x, chosen)
    a = x[:, chosen]
    scale = np.maximum(a.std(axis=0), 1e-12)
    z = (a - a.mean(axis=0))/scale
    corr = z.T@z/len(z)
    np.fill_diagonal(corr, 0.)
    spectra = np.linalg.svd(z, compute_uv=False)**2
    co = {k: v[0]+"."+v[1] for k,v in edges.items() if k in chosen}
    return dict(layout=geometry(p, encoded), selected=co, unique=unique,
                kept=len(keep), ops=dict(Counter(edges[k][1] for k in chosen)),
                correlated_99=int((np.max(np.abs(corr), axis=1) >= .99).sum()),
                rank99=int(1+np.searchsorted(np.cumsum(spectra), .99*spectra.sum())),
                heads=heads)


def shadow(s, rows, built, excluded, preserve_slots):
    field = copy(s.value.field)
    assert (field.ensemble_rounds == 1 and field.value_model == "forest" and
            field.risk_model == "forest" and not field.use_boundary_rules and
            field.risk_target == "horizon" and field.pain_horizon == 1)
    field.features = copy(field.features)
    field._snapshots = []
    field._gpu_cache = {}
    if preserve_slots:
        def remove(x):
            x = x.copy()
            x[:, list(excluded)] = 0.
            return x
        built = replace(built, xs=remove(built.xs), current_xs=remove(built.current_xs),
                        next_xs=remove(built.next_xs))
    else:
        field.keep_cols = [c for c in field.keep_cols if c not in excluded]
    field.fit(rows, targets=built, fit_features=False)
    return field


def train(s, rows):
    batches = []
    field = s.value.field
    original = type(field).fit
    def capture(f, encoded, **kwargs):
        assert f is field and not kwargs["fit_features"]
        batches.append((encoded, kwargs["targets"]))
        return original(f, encoded, **kwargs)
    with patch.object(type(field), "fit", capture):
        encoded = s.fit(rows)
    (mapped, built), = batches
    summary = describe(s, encoded, built)
    selected = set(summary["selected"])
    shadows = dict(full=field,
                   remove=shadow(s, mapped, built, selected, False),
                   zero=shadow(s, mapped, built, selected, True),
                   dedup=shadow(s, mapped, built, selected-set(summary["unique"]), True))
    return summary, shadows


def evaluate(shadows, x, signals, sizes):
    # Each recorded arrival includes its incoming reward. The risk target
    # needs one observed pain. Open tails have no complete MC target.
    assert len(x) == len(signals) == sum(sizes)
    pain = np.array([signal.pain for signal in signals])
    truth = np.full(len(signals), np.nan)
    gamma = shadows["full"].value_gamma
    start = 0
    episodes = []
    for n in sizes:
        end = start+n
        assert not any(f.done for f in signals[start:end-1])
        if signals[end-1].done:
            target = 0.
            for i in range(end-1, start-1, -1):
                target = signals[i].dopamine + gamma*target
                truth[i] = target
            episodes.append(slice(start, end))
        start = end
    valid = np.isfinite(truth)
    scores = {}
    for name, model in shadows.items():
        p, v = model.predict_batch(x)
        loss = (p-pain)**2
        error = np.abs(v-truth)
        scores[name] = dict(pain_brier=loss.mean(), pain_sum=loss.sum(),
                            value_mae=error[valid].mean() if valid.any() else None,
                            value_sum=error[valid].sum(),
                            terminal_risk=p[pain>.5].mean() if (pain>.5).any() else None,
                            nonterminal_risk=p[pain<=.5].mean(),
                            per_episode=[dict(value_mae=error[sl].mean(), pain_brier=loss[sl].mean())
                                         for sl in episodes])
    return dict(frames=len(x), complete=int(valid.sum()), terminals=int((pain>.5).sum()), scores=scores)


def follow(s, rows, shadows):
    view = s._stage_review_view()
    encoded = view.encode_transitions(rows, observe_edges=False, observe_regions=False)
    states = [e.next_state for e in encoded]
    provider = view.value.feature_provider
    x = provider.transform_batch(np.stack([a.as_array() for a in states]),
                                 circuits=provider.snapshot_batch(states))
    return evaluate(shadows, x, [r.signal for r in rows], list(Counter(r.episode for r in rows).values()))


def risk_paths(s, seed, shadows, x, signals, lengths):
    """Resolve positive tree votes on painless arrivals to exact predicates."""
    field = shadows["full"]
    keep = list(field.keep_cols)
    names = {k: name+"."+op for k,(name,op) in columns(s.value.feature_provider).items()}
    offsets, fs, ts, left, right, values, _ = field._pain_packed
    X = field._augment(x)
    full = field.predict_batch(x)[0]
    zero = shadows["zero"].predict_batch(x)[0]
    false = (full > 0) & np.array([sig.pain == 0 for sig in signals])
    by_path = {}
    pos = 0
    for episode, n in enumerate(lengths):
        for i in np.flatnonzero(false[pos:pos+n])+pos:
            votes = 0.
            for j, root in enumerate(offsets):
                branch, at = [], root
                while left[at] != right[at]:
                    f = fs[at]
                    c = keep[f % len(keep)]
                    low = bool(X[i,f] <= ts[at])
                    branch.append(dict(col=c, name=names.get(c), absolute=bool(f>=len(keep)),
                                       threshold=ts[at], le=low, value=X[i,f]))
                    at = left[at] if low else right[at]
                votes += values[at]
                if values[at] <= 0:
                    continue
                path = by_path.setdefault(int(at), dict(
                    tree=j, leaf=at, risk=values[at], count=0, worlds=set(), branch=branch,
                    first=dict(seed=9_300_000+seed+episode, step=i-pos, full=full[i], zero=zero[i])))
                path["count"] += 1
                path["worlds"].add(episode)
            np.testing.assert_allclose(votes/len(offsets), full[i])
        pos += n
    for row in by_path.values():
        row["worlds"] = len(row["worlds"])
    return dict(positive_on_painless=int(false.sum()),
                paths=sorted(by_path.values(), key=lambda row: -row["count"]))


def frozen(s, seed, shadows):
    signals, states = [], []
    bridge = s.stage_bridge
    step, advance = bridge.observe_step, s._step_node_circuit
    def record_signal(x, y, signal, done, **kwargs):
        signals.append(signal)
        return step(x, y, signal, done, **kwargs)
    def arrival(x):
        advance(x)
        state = s._compose(x)
        state.info["circuit"] = s.node_bank.circuit_snapshot().copy()
        states.append(state)
    with patch.object(bridge, "observe_step", record_signal), patch.object(s, "_step_node_circuit", arrival):
        result = s.evaluate(24, seed_base=9_300_000+seed, details=True)
    lengths = result["world_steps"]
    provider = s.value.feature_provider
    x = provider.transform_batch(np.stack([a.as_array() for a in states]),
                                 circuits=provider.snapshot_batch(states))
    return dict(lengths=lengths, risk_paths=risk_paths(s, seed, shadows, x, signals, lengths),
                **evaluate(shadows, x, signals, lengths))


def run(seed):
    s = build("Flappy", seed, "current")
    cfg, data, logs, digest = s.config, [], [], sha256()
    for i in range(6):
        s.begin_training_round()
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows = s.collect_round()
        if i:
            logs[-1]["next"] = follow(s, rows, shadows)
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        data.extend(rows)
        detail, shadows = train(s, data)
        logs.append(dict(round=i+1, digest=digest.hexdigest(), **detail))
    held = frozen(s, seed, shadows)
    reference = ROOT/"architecture_repair_ablation.json"
    if reference.exists():
        for r in json.loads(reference.read_text(encoding="utf8")):
            if r["task"] == "Flappy" and r["seed"] == seed and r["edges"] and r["bootstrap"]:
                assert held["lengths"] == r["steps"]
    return dict(seed=seed, rounds=logs, heldout=held)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(run, (18701, 22101)))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/"flappy_feature_structure.json").write_text(
        json.dumps(result, indent=2, default=lambda v: v.item(), allow_nan=False), encoding="utf8")
    for record in result:
        print(record["seed"], record["rounds"][-1]["digest"], record["heldout"]["frames"])
