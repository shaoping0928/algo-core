"""Observation-only stage discovery and empirical next-exit distributions."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations

from .conditional_transition import ConditionalTransition

import numpy as np


def exit_counts(segments):
    counts = defaultdict(Counter)
    for segment in segments:
        counts[segment.source][segment.key_signal] += 1
    return {src: dict(row) for src, row in counts.items()}


# Backwards-compatible import for existing diagnostics.
ExitCondition = ConditionalTransition


def _conjunction(predicates, masks, gain, y, min_support):
    """Pick a pair on the prefix only. Both terms must contribute evidence."""
    best = float(gain.max())
    pair = None
    diverse = {}
    for i in np.argsort(-gain, kind="stable"):
        diverse.setdefault(predicates[i][0], i)
        if len(diverse) == 8:
            break
    for a, b in combinations(diverse.values(), 2):
        for up in (True, False):
            for right in (True, False):
                on = (masks[a] == up) & (masks[b] == right)
                n = int(on.sum())
                if min(n, len(y) - n) < min_support:
                    continue
                present, absent = y[on].mean(), y[~on].mean()
                score = n * (len(y) - n) * (present - absent)**2
                if present <= absent or score <= best + 1e-10:
                    continue
                best = score
                i, mag, bound = predicates[a]
                j, mag2, bound2 = predicates[b]
                pair = ConditionalTransition(i, up, mag, bound, float(present), float(absent),
                                             0., 0, ((j, right, mag2, bound2),))
    return pair


def exit_conditions(segments, trajectories, width, excluded, min_support, *, alternatives=None, features=None):
    """Read the final *pre-action* state of each passage, never its outcome features.

    Compare alternative exits from the same source. Select on earlier episodes,
    then require a lower Brier loss than the source prior on later episodes.
    A prediction of the next crossing alone is not evidence of control.
    """
    groups = defaultdict(list)
    for p in segments:
        obs = dict(trajectories[p.trajectory_index].steps[p.stop - 1].readings)
        groups[p.source].append((p.trajectory_index, p.key_signal,
                                 [obs[i] for i in range(width)]))
    result = {}
    for source, rows in groups.items():
        episodes = sorted({r[0] for r in rows})
        if len(episodes) < 2:
            continue
        first_valid = episodes[int(.7 * len(episodes))]
        train = np.array([ep < first_valid for ep, _, _ in rows])
        if train.sum() < 2 * min_support or (~train).sum() < 2:
            continue
        x = np.array([r[2] for r in rows])
        if features is not None:
            x = np.column_stack((x, features.columns(x)))
        # Candidate thresholds depend only on observations in the fitting prefix.
        predicates, masks = [], []
        for col in range(x.shape[1]):
            if col in excluded:
                continue
            for magnitude in (False, True):
                v = abs(x[:, col]) if magnitude else x[:, col]
                values = np.unique(v[train])
                if len(values) < 2:
                    continue
                mids = values[:-1] + .5 * np.diff(values)
                indices = np.linspace(0, len(mids) - 1, min(17, len(mids)), dtype=int)
                for threshold in mids[indices]:
                    high = v >= threshold
                    n = int(high[train].sum())
                    if min(n, train.sum() - n) < min_support:
                        continue
                    predicates.append((col, magnitude, float(threshold)))
                    masks.append(high)
        if not masks:
            continue
        masks = np.stack(masks)
        left = masks[:, train]
        n = left.sum(axis=1)
        for dst in sorted({r[1] for r in rows}):
            y = np.array([r[1] == dst for r in rows], dtype=float)
            prior = y[train].mean()
            if prior == 0. or prior == 1.:
                continue
            hits = left @ y[train]
            high, low = hits / n, (y[train].sum() - hits) / (train.sum() - n)
            gain = n * (train.sum() - n) * (high - low)**2
            winner = int(gain.argmax())
            candidates = [winner]
            if alternatives is not None:
                # Select at most one threshold per column on the fitting
                # prefix. Planning may prefer an already credited predicate.
                seen = {predicates[winner][0]}
                for idx in np.argsort(-gain, kind="stable"):
                    col = predicates[idx][0]
                    if col not in seen:
                        candidates.append(idx)
                        seen.add(col)
            single_gain = 0.
            for k in candidates:
                col, magnitude, threshold = predicates[k]
                # Use exactly the same inclusive comparator as factor_satisfied.
                above = bool(high[k] > low[k])
                v = abs(x[:, col]) if magnitude else x[:, col]
                on = v >= threshold if above else v <= threshold
                if (min((train & on).sum(), (train & ~on).sum()) < min_support
                        or not on[~train].any() or on[~train].all()):
                    continue
                present, absent = y[train & on].mean(), y[train & ~on].mean()
                predicted = np.where(on[~train], present, absent)
                improvement = np.mean((y[~train] - prior)**2 - (y[~train] - predicted)**2)
                if improvement > 0 and present > absent and y[~train & on].mean() > y[~train & ~on].mean():
                    rule = ExitCondition(
                        col, above, magnitude, threshold, float(present), float(absent),
                        float(improvement), len(predicted))
                    if k == winner:
                        single_gain = improvement
                        result[source, dst] = rule
                    if alternatives is not None:
                        alternatives.setdefault((source, dst), []).append(rule)
            pair = _conjunction(predicates, left, gain, y[train], min_support)
            if pair is not None:
                held = pair.match(x[~train])
                if not held.any() or held.all():
                    continue
                valid = y[~train]
                improvement = np.mean((valid-prior)**2 - (valid-pair.probability(x[~train]))**2)
                if improvement > single_gain and valid[held].mean() > valid[~held].mean():
                    result[source, dst] = replace(pair, validation_gain=float(improvement),
                                                  validation_size=len(valid))
    return result


def motion_split(before, after, delta, actions, split, drift, min_support):
    """Select one crossing on earlier motion and validate on later motion.

    Predict the standardized change left unexplained by the action alone.
    The training partition selects both the column and the threshold. Never
    search the validation suffix for another predicate if this one fails.
    """
    if split < 2 * min_support or split >= len(delta):
        return None
    residual = delta.astype(float, copy=True)
    for action in np.unique(actions):
        mask = actions == action
        rows = delta[:split][mask[:split]]
        if not len(rows):
            return None
        residual[mask] -= rows.mean(axis=0)
    scale = residual[:split].std(axis=0)
    varying = scale > 1e-8
    varying[list(drift)] = False
    if not varying.any():
        return None
    y = residual[:, varying] / scale[varying]
    best, gain = None, 0.
    for col in range(before.shape[1]):
        if col % delta.shape[1] in drift:
            continue
        for magnitude in (False, True):
            x, z = before[:, col], after[:, col]
            if magnitude:
                x, z = abs(x), abs(z)
            cuts = np.unique(np.quantile(x[:split], np.linspace(.1, .9, 17)))
            high = x[:split, None] > cuts
            count = high.sum(axis=0)
            valid = ((count >= min_support) & (split - count >= min_support)
                     & (high != (z[:split, None] > cuts)).any(axis=0))
            if not valid.any():
                continue
            n = count[valid]
            sums = high[:, valid].T @ y[:split]
            gains = (sums * sums).sum(axis=1) * split / (n * (split - n))
            j = int(gains.argmax())
            if gains[j] > gain:
                gain = gains[j]
                best = col, magnitude, float(cuts[valid][j])
    if best is None:
        return None
    col, magnitude, threshold = best
    x = before[:, col]
    mask = (abs(x) if magnitude else x) > threshold
    means = np.stack([y[:split][mask[:split] == side].mean(axis=0) for side in (False, True)])
    predicted = means[mask[split:].astype(int)]
    if np.sum((y[split:] - predicted) ** 2) >= np.sum(y[split:] ** 2):
        return None
    return best


def forecast_duration(passages, history, current, replay=()):
    """Predict the next passage length from the just-closed passage.

    History is bounded by the route index. Prefer episode holdout. For long
    trajectories use a later contiguous block with disjoint passage spans.
    """
    examples = []
    for i in history:
        p = passages[i]
        if i + 1 >= len(passages):
            continue
        nxt = passages[i + 1]
        if (nxt.episode == p.episode and nxt.end in ("cut", "terminal")
                and nxt.stop <= current.first):
            examples.append((p, nxt.count, nxt.stop))
    starts = {p.first for p, _, _ in examples}
    if len(examples) < 12:
        # A frame can occur in both the online route and the refit window.
        # Keep its original observation once, even after repeated refits.
        examples.extend(item for item in replay if item[0].first not in starts)
        examples.sort(key=lambda e: e[0].first)
    if len(examples) < 12:
        return None
    episodes = sorted({p.episode for p, _, _ in examples})
    if len(episodes) >= 12:
        first_valid = episodes[int(.7 * len(episodes))]
        split = sum(p.episode < first_valid for p, _, _ in examples)
    else:
        split = int(.7 * len(examples))
        end = examples[split - 1][2]
        examples = examples[:split] + [e for e in examples[split:] if e[0].first >= end]
    if min(split, len(examples) - split) < 3:
        return None

    def features(p):
        return p.mean + p.motion + [p.count]

    x = np.array([features(p) for p, _, _ in examples] + [features(current)])
    y = np.array([n for _, n, _ in examples], dtype=float)
    thresholds = np.median(x[:split], axis=0)
    bits = x > thresholds
    support = bits[:split].sum(axis=0)
    # Bound pair enumeration and prefer well-supported predicates.
    balance = np.minimum(support, split - support)
    cols = [int(i) for i in np.argsort(-balance, kind="stable")[:16] if balance[i] >= 2]
    if not cols:
        return None
    rules = [("single", [i]) for i in cols]
    masks = [bits[:, i] for i in cols]
    for pos, i in enumerate(cols):
        for j in cols[:pos]:
            for name, op in (("and", np.logical_and), ("or", np.logical_or),
                             ("xor", np.logical_xor)):
                rules.append((name, [i, j]))
                masks.append(op(bits[:, i], bits[:, j]))
    masks = np.stack(masks)
    train = masks[:, :split]
    n = train.sum(axis=1)
    total = train @ y[:split]
    hi = total / np.maximum(n, 1)
    lo = (y[:split].sum() - total) / np.maximum(split - n, 1)
    mse = np.mean((np.where(train, hi[:, None], lo[:, None]) - y[:split]) ** 2, axis=1)
    mse[(n < 2) | (split - n < 2)] = np.inf
    base = float(y[:split].mean())
    loss = float(np.mean((y[split:] - base) ** 2))
    result = dict(operator="mean", prediction=base, support=len(y), validation_mse=loss,
                  baseline=base, replayed=sum(p.first not in starts for p, _, _ in examples))
    # A pair must beat both the unconditional mean and the selected single.
    for k in (int(mse[:len(cols)].argmin()), int(mse.argmin())):
        valid = masks[k, split:-1]
        if not valid.any() or valid.all():
            continue
        error = float(np.mean((np.where(valid, hi[k], lo[k]) - y[split:]) ** 2))
        if error < loss:
            loss = error
            name, indices = rules[k]
            result.update(operator=name, columns=indices, thresholds=thresholds[indices].tolist(),
                          prediction=float(hi[k] if masks[k, -1] else lo[k]), validation_mse=loss)
    return result
