"""Check first-fit decision predicates on later factual arrivals, with frozen columns.

Run flappy_feature_trace first. Later rounds keep their normal policies. This
measures predictive reuse, never the outcome of an action that was not taken.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from unittest.mock import Mock, patch

import numpy as np

from probes.flappy_feature_trace import OUTPUT, PREFIX, ROOT, SEEDS, make_system, names


def neighbors(provider, trace, split):
    """Rebuild the exact state window on both simulated paths; expose each addend."""
    nodes = [n.name for n in provider.feature_nodes]
    target = nodes.index(split["feature"].split(".")[-1])
    steps, ix = trace["steps"], split["depth"] - 1
    current = np.asarray(steps[ix]["predicted"])
    prev = steps[ix-1]["predicted"] if ix else [trace["obs"][:6]]*2
    states = np.hstack([current, current, prev])
    reduce, center, scale, assoc, _ = provider._edge_cache["layout"]
    parts = np.tanh((states @ reduce-center)/scale) * assoc[:, target]
    total = parts.sum(axis=1)
    np.testing.assert_allclose(abs(total) if split["absolute"] else total,
                               split["inputs"], atol=1e-10)
    return dict(depth=ix+1, node=split["node"], signed=total.tolist(),
                links={name: dict(weight=assoc[i, target], inputs=parts[:, i].tolist(),
                                  delta=parts[1, i]-parts[0, i])
                       for i, name in enumerate(nodes) if assoc[i, target]})


def first_fit(system, data):
    """Keep the training matrix and actual resamples. Forward every RNG call once."""
    field = system.value.field
    fit = field._fit_value_packed
    samples, matrices = [], []

    def record(x, z, y, dops, done, has_next, x_next, z_next, rng, raw):
        forwarded = Mock(wraps=rng)

        def draw(*args, **kwargs):
            indices = rng.randint(*args, **kwargs)
            samples.append(indices.copy())
            return indices

        forwarded.randint.side_effect = draw
        matrices.append((x.copy(), y.copy()))
        return fit(x, z, y, dops, done, has_next, x_next, z_next, forwarded, raw)

    with patch.object(field, "_fit_value_packed", record):
        encoded = system.fit(data)
    (x, y), = matrices
    assert len(samples) == len(field._val_packed[0])
    return encoded, x, y, samples


def check_splits(packed, x, episodes, train, valid, target, changed, wanted, *, fit=None):
    """Compare the saved parent and its two immediate children, not a new fit."""
    roots, feats, thresh, left, right, means, _ = packed
    reports = {}

    def visit(node, ids, tree):
        if left[node] == right[node]:
            return
        low = x[ids, feats[node]] <= thresh[node]
        branches = (ids[low], ids[~low])
        if node in wanted:
            later = ids[valid[ids]]
            child = np.where(x[later, feats[node]] <= thresh[node], left[node], right[node])
            gain = abs(target[later]-means[node]) - abs(target[later]-means[child])
            by_episode = [gain[episodes[later] == ep].mean() for ep in np.unique(episodes[later])]
            stats = []
            for branch, next_node in zip(branches, [left[node], right[node]]):
                early = branch[train[branch]]
                late = branch[valid[branch]]
                stats.append(dict(estimate=means[next_node], leaf=left[next_node]==right[next_node],
                                  train=len(early), train_episodes=len(np.unique(episodes[early])),
                                  changed=int(changed[early].sum()), later=len(late),
                                  later_episodes=len(np.unique(episodes[late])),
                                  actual=target[late].mean() if len(late) else None))
                if fit is not None:
                    y, samples = fit
                    draw = samples[tree]
                    bag = draw[np.isin(draw, early)]
                    np.testing.assert_allclose(y[bag].mean(), means[next_node], atol=1e-10)
                    stats[-1].update(draws=len(bag), distinct=len(np.unique(bag)),
                                     episodes=len(np.unique(episodes[bag])),
                                     resampled_tail=int(changed[bag].sum()))
            reports[int(node)] = dict(parent=means[node], threshold=thresh[node],
                                      sides=stats, later_episodes=len(by_episode),
                                      mae_gain=gain.mean() if len(later) else None,
                                      episode_mae_gain=np.mean(by_episode) if by_episode else None)
        visit(left[node], branches[0], tree)
        visit(right[node], branches[1], tree)

    for tree, root in enumerate(roots):
        visit(root, np.arange(len(x)), tree)
    assert reports.keys() == wanted
    return reports


def run(seed):
    traced = json.loads(OUTPUT.read_text("utf8"))["traces"][f"{seed}/both"]
    starts = {k: t for k, t in traced.items() if k.startswith("train/")}
    tests = [s for t in starts.values() for s in t["tests"]]
    assert all(s["head"] == "value" for s in tests)
    reference, = [r for r in json.loads(PREFIX.read_text("utf8"))
                  if r["seed"] == seed and r["arm"] == "both"]
    s = make_system(seed, "both")
    cfg, data, digest = s.config, [], sha256()
    for i in range(6):
        s.begin_training_round()
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows = s.collect_round()
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        data.extend(rows)
        if i == 0:
            encoded, fit_x, fit_y, samples = first_fit(s, data)
            first = len(data)
            provider = deepcopy(s.value.feature_provider)
            field = s.value.field
            features, packed = deepcopy(field.features), deepcopy(field._val_packed)
            labels = s.value.target_builder.build(encoded)
            before = labels.values.copy()
            boot = labels.bootstrap_open_mc(field.value_gamma)
            assert boot == field.mc_tails
            np.testing.assert_array_equal(labels.values, fit_y)
            changed = labels.values != before
            for test in tests:
                col = packed[1][test["node"]] % len(features.keep_cols)
                assert names(provider)[features.keep_cols[col]] == test["feature"]
                assert packed[2][test["node"]] == test["threshold"]
        else:
            encoded = s.fit(data)
    assert digest.hexdigest() == reference["digest"]
    assert [(r.episode, r.step) for r in encoded] == [(r.episode, r.step) for r in data]
    targets = s.value.target_builder.build(encoded)
    episodes = np.array([r.episode for r in data])
    train = np.arange(len(data)) < first
    complete = np.isin(episodes, episodes[targets.done.astype(bool)])
    valid = complete & ~np.isin(episodes, episodes[train])
    # Reuse the scalar arrival transform used when the forest was fitted.
    raw = np.stack([provider.transform(r.next_state) for r in encoded])
    x = features.transform(raw)
    np.testing.assert_array_equal(fit_x, x[train])
    checked = check_splits(packed, x, episodes, train, valid, targets.values, changed,
                           {t["node"] for t in tests}, fit=(fit_y, samples))
    parts = {k: [neighbors(provider, t, test) for test in t["tests"]
                 if test["feature"].startswith("edge.related.")] for k, t in starts.items()}
    return dict(seed=seed, train=first, changed=changed.sum(), later=valid.sum(),
                later_episodes=len(np.unique(episodes[valid])), bootstrap=boot, splits=checked,
                parts=parts, digest=digest.hexdigest())


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
        result = list(pool.map(run, SEEDS))
    (ROOT/"flappy_split_validation.json").write_text(
        json.dumps(result, allow_nan=False, default=lambda x: x.item()), encoding="utf8")
    for report in result:
        print(report["seed"], report["changed"], report["later"], report["later_episodes"])
