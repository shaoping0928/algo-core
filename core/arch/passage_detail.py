"""Online shadow predictions of return *after* an observed stage crossing.

Only information through the crossing is a feature. A prior reward is usable
when its entire window has already closed, not when its passage ends.
"""
from __future__ import annotations

import numpy as np


def _features(tree, passage):
    first = tree.frames[passage.first]
    last = tree.frames[passage.stop - 1]
    entry = np.asarray(first.before)
    arrival = np.asarray(last.after)
    return np.concatenate(([passage.count], entry, passage.mean, passage.motion,
                           arrival, arrival - entry))


def _single_name(i, width):
    if not i:
        return "duration"
    group, col = divmod(i - 1, width)
    return f"{('entry', 'mean', 'motion', 'arrival', 'change')[group]}[{col}]"


def _split(samples, query, returns, prior, name):
    # One threshold per feature, chosen without the incoming observation.
    cuts = np.median(samples, axis=0)
    high = samples > cuts
    n = high.sum(axis=0)
    valid = (n >= 2) & (len(samples) - n >= 2)
    if not valid.any():
        return None
    # Reduction in squared error from splitting a constant predictor.
    contrast = (returns - returns.mean()) @ high
    gain = np.zeros(samples.shape[1])
    gain[valid] = contrast[valid] ** 2 * (
        1. / n[valid] + 1. / (len(samples) - n[valid])
    )
    i = int(gain.argmax())
    if gain[i] <= 0.:
        return None
    if query is None:
        sides = [returns[high[:, i] == flag] for flag in (False, True)]
        return dict(feature=name(i), column=i, threshold=float(cuts[i]),
                    predictions=[float((side.sum() + 4 * prior) / (len(side) + 4))
                                 for side in sides])
    above = bool(query[i] > cuts[i])
    group = returns[high[:, i] == above]
    # Treat the existing route prior as four observations. This is a
    # proposal only; its value must be tested on subsequent real outcomes.
    estimate = (group.sum() + 4 * prior) / (len(group) + 4)
    return dict(feature=name(i), threshold=float(cuts[i]), above=above,
                support=len(group), prediction=float(estimate), gain=float(gain[i]))


def predict_detail(tree, passage, history):
    eligible = [tree.passages[i] for i in history
                if tree.passages[i].tail_end in ("terminal", "horizon")
                and tree.passages[i].stop + tree.passages[i].tail_steps <= passage.stop]
    return _fit(tree, eligible, passage.expected_tail, _features(tree, passage))


def _fit(tree, eligible, prior, q=None):
    result = dict(support=len(eligible), single=None, pair=None)
    if len(eligible) < 4 or prior is None:
        return result
    x = np.stack([_features(tree, p) for p in eligible])
    y = np.asarray([p.tail_net for p in eligible])
    width = len(eligible[0].mean)
    result["single"] = _split(x, q, y, prior, lambda i: _single_name(i, width))
    if width < 2:
        return result

    # Bound pair work for wide inputs. Select varying channels using only
    # settled samples, then compare within-channel normalized readings.
    start = 1 + 3 * width
    arrival = x[:, start:start + width]
    scale = arrival.std(axis=0)
    cols = np.flatnonzero(scale > 1e-10)
    if len(cols) < 2:
        return result
    if len(cols) > 16:
        # Screen by historical absolute correlation, ignoring constant columns.
        z = arrival[:, cols] - arrival[:, cols].mean(axis=0)
        score = np.abs((y - y.mean()) @ z) / scale[cols]
        cols = cols[np.argsort(-score, kind="stable")[:16]]
    mean = arrival[:, cols].mean(axis=0)
    z = (arrival[:, cols] - mean) / scale[cols]
    a, b = np.triu_indices(len(cols), 1)
    paired = np.column_stack((np.abs(z[:, a] - z[:, b]), z[:, a] * z[:, b]))
    current_pair = None
    if q is not None:
        current = (q[start + cols] - mean) / scale[cols]
        current_pair = np.concatenate((np.abs(current[a] - current[b]), current[a] * current[b]))

    def pair_name(i):
        kind, j = divmod(i, len(a))
        return f"{('distance', 'product')[kind]}({cols[a[j]]},{cols[b[j]]})"

    result["pair"] = _split(paired, current_pair, y, prior, pair_name)
    if result["pair"]:
        rule = result["pair"]
        if q is None:
            kind, j = divmod(rule.pop("column"), len(a))
            cols = cols[[a[j], b[j]]]
            mean = mean[[a[j], b[j]]]
            rule["product"] = bool(kind)
        rule.update(columns=cols.tolist(), mean=mean.tolist(), scale=scale[cols].tolist())
    return result


def forecast_trial(tree, p):
    """Read only the rule fitted at a previous episode close."""
    route = tree.trial_routes.get(p.schema, {}).get(p.source, {}).get(p.target)
    if not route or route["active"] is None:
        return
    trial = tree.trials[route["active"]]
    p.trial = dict(trial=route["active"], parent=trial["parent"], **apply_trial(tree, p, trial))


def apply_trial(tree, p, trial):
    """Use only the observed passage and a previously frozen split."""
    result = {}
    if trial["single"]:
        rule = trial["single"]
        value = _features(tree, p)[rule["column"]]
        result["single"] = rule["predictions"][int(value > rule["threshold"])]
    if trial["pair"]:
        rule = trial["pair"]
        arrival = tree.frames[p.stop - 1].after
        x, y = [(arrival[i] - m) / s for i, m, s in
                zip(rule["columns"], rule["mean"], rule["scale"])]
        value = x * y if rule["product"] else abs(x - y)
        result["pair"] = rule["predictions"][int(value > rule["threshold"])]
    return result


def close_trials(tree, _, episode):
    """One vote per route per episode. Never train on pending/censored returns."""
    groups = {}
    for idx in range(episode.first, episode.stop):
        p = tree.passages[idx]
        if p.end != "cut":
            continue
        if p.trial is None:  # old checkpoint, before updating any route
            forecast_trial(tree, p)
        if p.tail_end in ("terminal", "horizon"):
            groups.setdefault((p.schema, p.source, p.target), []).append(idx)

    for (schema, source, target), indices in groups.items():
        routes = tree.trial_routes.setdefault(schema, {}).setdefault(source, {})
        route = routes.setdefault(target, dict(active=None, history=[]))
        history = route["history"]
        history.extend(indices)
        del history[:-64]
        if route["active"] is not None:
            trial = tree.trials[route["active"]]
            rows = [tree.passages[i] for i in indices]
            gains = {}
            for kind in ("single", "pair"):
                if trial[kind]:
                    gains[kind] = sum(abs(trial["parent"] - p.tail_net)
                                      - abs(p.trial[kind] - p.tail_net) for p in rows) / len(rows)
            trial["votes"].append(dict(episode=episode.episode, count=len(rows), gains=gains))
            if len(trial["votes"]) < 3:
                continue
            route["active"] = None
        if len(history) < 4:
            continue
        samples = [tree.passages[i] for i in history]
        parent = sum(p.tail_net for p in samples) / len(samples)
        trial = _fit(tree, samples, parent)
        if trial["single"] or trial["pair"]:
            trial.update(schema=schema, source=source, target=target,
                         through=episode.episode, parent=parent, votes=[])
            route["active"] = len(tree.trials)
            tree.trials.append(trial)
