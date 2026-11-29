"""Causal stage descriptors and data-selected pooling of successor profiles."""

import numpy as np

from summarizer import _fit_deterministic_centroids


def stage_descriptors(observations, *, window=32, recent=8, stride=8):
    """Return window-end indices and observed slow state and recent displacement.

    Rows of observations belong to one episode each. Window statistics reset
    between rows. The result at time t uses observations through t inclusive.
    """
    observations = np.asarray(observations, dtype=np.float32)
    if not 2 * recent <= window or min(recent, stride) < 1:
        raise ValueError("require window >= 2 * recent and positive recent and stride")
    ends = np.arange(window, observations.shape[1] + 1, stride)
    cumulative = np.empty((observations.shape[0], observations.shape[1] + 1,
                           observations.shape[2]), dtype=np.float32)
    cumulative[:, 0] = 0
    np.cumsum(observations, axis=1, out=cumulative[:, 1:])
    fast = (cumulative[:, ends] - cumulative[:, ends - recent]) / recent
    before = (cumulative[:, ends - recent] - cumulative[:, ends - 2 * recent]) / recent
    slow = (cumulative[:, ends] - cumulative[:, ends - window]) / window
    return ends - 1, fast, np.concatenate((slow, fast - before), axis=-1)


class StageEncoder:
    def fit(self, examples, n_states=24):
        data = np.asarray(examples, dtype=np.float64)
        self.mean = data.mean(axis=0)
        self.scale = np.maximum(data.std(axis=0), 1e-6)
        self.centers = _fit_deterministic_centroids((data - self.mean) / self.scale, n_states)
        return self

    def _distances(self, summaries):
        flat = ((summaries - self.mean) / self.scale).reshape(-1, len(self.mean))
        return np.square(self.centers).sum(axis=1) - 2 * flat @ self.centers.T

    def encode(self, summaries):
        return self._distances(summaries).argmin(axis=1).reshape(summaries.shape[:-1])

    def nearest_pair(self, summaries):
        distances = self._distances(summaries)
        if distances.shape[-1] < 2:
            raise ValueError("a second nearest stage requires at least two centers")
        pair = np.argsort(distances, axis=-1, kind="stable")[:, :2]
        return pair.reshape(*summaries.shape[:-1], 2)


def transition_counts(labels, n_states, offsets, destinations=None):
    """Count realized edges at each distance on an episode-aligned label grid."""
    labels = np.asarray(labels, dtype=np.int64)
    destinations = labels if destinations is None else np.asarray(destinations, dtype=np.int64)
    return np.stack([
        np.bincount((labels[:, :-step] * n_states + destinations[:, step:]).ravel(),
                    minlength=n_states ** 2).reshape(n_states, n_states)
        for step in offsets
    ])


def duration_counts(labels, n_states, stride):
    """Count completed runs; the first and final runs of a block are censored."""
    counts = np.zeros((n_states, labels.shape[1] * stride + 1), dtype=np.int64)
    for row in labels:
        cuts = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, len(row)]
        starts = cuts[1:-2]
        widths = (cuts[2:-1] - starts) * stride
        np.add.at(counts, (row[starts], widths), 1)
    return counts


def _log_probs(counts):
    counts = counts + 0.5
    return np.log(counts / counts.sum(axis=-1, keepdims=True))


def pool_stage_successors(fit, calibration, *, max_extra_nll=0.01, min_support=100):
    """Merge sources only if pooling retains held-out fine-successor likelihood.

    Fit and calibration count arrays are [horizon, source, destination].
    Every merge is checked against separate leaves at every horizon, so small
    degradations cannot accumulate through repeated merges.
    """
    n_states = fit.shape[1]
    separate = _log_probs(fit)
    groups = [(i,) for i in range(n_states)]
    merges = []
    while len(groups) > 1:
        best = None
        for i, left in enumerate(groups):
            for j in range(i + 1, len(groups)):
                group = left + groups[j]
                held_out = calibration[:, group, :]
                support = held_out.sum(axis=(1, 2))
                if (held_out.sum(axis=2) < min_support).any():
                    continue
                pooled = _log_probs(fit[:, group, :].sum(axis=1))
                delta = (held_out * (separate[:, group, :] - pooled[:, None, :])).sum(axis=(1, 2)) / support
                worst = float(delta.max())
                if worst <= max_extra_nll and (best is None or worst < best[0]):
                    best = (worst, i, j, group, delta.tolist())
        if best is None:
            break
        _, i, j, group, delta = best
        merges.append({"children": list(group), "extra_nll": delta})
        groups[i] = group
        groups.pop(j)
    parent = np.empty(n_states, dtype=np.int64)
    for index, group in enumerate(groups):
        parent[list(group)] = index
    return parent, merges


def score_stage_successors(fit, held_out, parent):
    """Score all predictors against the same fine targets, and also score parent targets."""
    lift = np.eye(int(parent.max()) + 1)[parent]
    pooled = (lift.T @ fit)[..., parent, :]
    base = fit.sum(axis=1, keepdims=True)
    parent_fit = lift.T @ fit @ lift
    parent_dev = lift.T @ held_out @ lift

    def nll(actual, forecast):
        return (-(actual * _log_probs(forecast)).sum(axis=(1, 2)) / actual.sum(axis=(1, 2))).tolist()

    return {
        "fine_unconditional": nll(held_out, base),
        "fine_from_leaf": nll(held_out, fit),
        "fine_from_parent": nll(held_out, pooled),
        "parent_unconditional": nll(parent_dev, parent_fit.sum(axis=1, keepdims=True)),
        "parent_from_parent": nll(parent_dev, parent_fit),
        "support": held_out.sum(axis=(1, 2)).tolist(),
    }


class PersistentStageGoal:
    """Hold a parent target until an observed boundary, arrival or stronger evidence."""

    def __init__(self, evidence_ratio=2.0):
        self.evidence_ratio = evidence_ratio
        self.target = None
        self.source = None

    def advance(self, source, parent_probabilities):
        next_target = int(np.argmax(np.where(np.arange(len(parent_probabilities)) != source,
                                             parent_probabilities, -1.0)))
        if next_target == source or parent_probabilities[next_target] <= 0.0:
            self.source, self.target = source, None
            return None
        if self.target is None or self.source != source or self.target == source:
            self.target = next_target
        elif parent_probabilities[next_target] > self.evidence_ratio * parent_probabilities[self.target]:
            self.target = next_target
        self.source = source
        return self.target


class StageActionForecast:
    """Empirical future-state forecasts with support-based shrinkage.

    Actions are IDs supplied by the task adapter. The same equations apply to
    every domain. These probabilities describe recorded outcomes.
    """

    def __init__(self, state_counts, parent, action_counts):
        self.parent = np.asarray(parent)
        self.state_prob = np.exp(_log_probs(state_counts))
        self.action_counts = action_counts
        lift = np.eye(int(parent.max()) + 1)[parent]
        self.membership = lift
        self.parent_action_counts = np.einsum("sp,sav->pav", lift, action_counts)

    def probabilities(self, sources, actions, strength, parent_strength=None):
        base = self.state_prob[sources]
        if parent_strength is not None:
            pool = self.parent_action_counts[self.parent[sources], actions]
            base = (pool + parent_strength * base) / (pool.sum(axis=-1, keepdims=True) + parent_strength)
        counts = self.action_counts[sources, actions]
        return (counts + strength * base) / (counts.sum(axis=-1, keepdims=True) + strength)


class StageGoalScorer:
    """Select a parent goal from observed state and score possible next actions."""

    def __init__(self, forecast, strengths, *, stride=8, value_field=None):
        self.forecast = forecast
        self.strengths = strengths
        self.stride = stride
        self.value_field = value_field
        self.tracker = PersistentStageGoal()
        self.updated_at = None

    def _sync_goal(self, leaf, steps):
        forecast = self.forecast
        base = forecast.state_prob[leaf]
        current = int(forecast.parent[leaf])
        if (self.updated_at is None or steps - self.updated_at >= self.stride
                or current != self.tracker.source):
            self.tracker.advance(current, base @ forecast.membership)
            self.updated_at = steps
        return self.tracker.target, base

    def rewrite(self, leaf, local_values, features, steps):
        """Add the active parent's feature-value offset to short-range values.

        The local values are returned unchanged when the parent may not speak
        or the added offset does not change which candidate ranks first.
        """
        goal, _base = self._sync_goal(leaf, steps)
        local_values = np.asarray(local_values, dtype=float)
        if self.value_field is None:
            return local_values.copy(), {
                "active": False, "goal": None if goal is None else int(goal),
            }
        updated, info = self.value_field.apply(goal, local_values, features)
        info["goal"] = None if goal is None else int(goal)
        return updated, info

    def score(self, leaf, actions, steps):
        goal, base = self._sync_goal(leaf, steps)
        forecast = self.forecast
        ids = np.asarray(list(actions), dtype=np.int64)
        if goal is None or not len(ids):
            return {}, None
        children = np.flatnonzero(forecast.parent == goal)
        target = int(children[np.argmax(base[children])])
        updated = forecast.probabilities(np.full(len(ids), leaf), ids, *self.strengths)
        before, after = base[children].sum(), updated[:, children].sum(axis=1)
        coarse = np.log(after / before)
        fine = np.log((updated[:, target] / after) / (base[target] / before))
        return dict(zip(map(int, ids), np.clip(coarse + 0.5 * fine, -2, 2).tolist())), {
            "source": leaf, "target_parent": goal, "target_stage": target,
            "target_children": children.tolist(), "parent_probability": float(before),
        }
