"""Bounded, causal corrections to the current transition model."""
from collections import deque

import numpy as np


def _correction(x, error, ridge):
    """Prefer a single existing feature when it explains nearly all the error."""
    centered = x - x.mean(0)
    target = error - error.mean()
    cov = centered.T @ target
    scale = np.sum(centered**2, axis=0) + max(ridge, 1e-6)
    j = int(np.argmax(cov**2 / scale))
    slope = cov[j] / scale[j]
    if np.sum((target - slope * centered[:, j])**2) <= .01 * (error @ error):
        delta = np.zeros(x.shape[1])
        delta[j] = slope
        delta[-1] += error.mean() - slope * x[:, j].mean()
        return delta
    # Solve in the smaller space when the window is shorter than the basis.
    penalty = max(ridge, 1e-6)
    if x.shape[1] > len(x):
        return x.T @ np.linalg.solve(x @ x.T + penalty * np.eye(len(x)), error)
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ error)


class OnlineTransition:
    """Compare sustained innovations with a coordinate's preceding error scale.

    No reward, phase label or imagined outcome is a training target. A real
    passage boundary may advance the check, never bypass validation.
    """

    def __init__(self):
        self.count = 0
        self.mse = None
        self.low = self.high = None
        self.pending = {}
        self.samples = deque(maxlen=32)
        self.changes = {}
        self.events = deque(maxlen=64)
        self.checks = 0
        self.last = None

    def observe(self, frame, state, history, world):
        key = frame.episode, frame.step
        if self.last is not None and key <= self.last:
            return
        self.last = key
        if frame.prediction is None or (frame.done and world.drop_terminal):
            return
        y = np.asarray(frame.after)
        error = y - frame.prediction
        square = error**2
        if self.mse is None:
            self.mse = square.copy()
            self.low, self.high = y.copy(), y.copy()
        if self.count >= 32:
            floor = 1e-10 * np.maximum(y**2, 1e-12)
            for j in np.flatnonzero(square > 16 * self.mse + floor):
                self.pending.setdefault(int(j), (self.count, float(self.mse[j]), (self.low[j], self.high[j])))
        np.minimum(self.low, y, out=self.low)
        np.maximum(self.high, y, out=self.high)
        self.count += 1
        self.mse += (square - self.mse) / min(self.count, 32)
        if not self.pending:
            return
        self.samples.append((key, state.as_array().copy(), frame.action, history.copy(), error))
        for col, (start, prior, bounds) in list(self.pending.items()):
            n = self.count - start
            if n < 32 and not (n >= 24 and frame.cut is not None):
                continue
            del self.pending[col]
            self._check(world, col, n, prior, bounds, frame.cut is not None)
        if not self.pending:
            self.samples.clear()

    def _check(self, world, col, n, prior, bounds, boundary):
        self.checks += 1
        rows = list(self.samples)[-n:]
        error = np.array([r[4][col] for r in rows])
        cut = 2*n // 3
        if np.count_nonzero(error[:cut]**2 > 4*prior) < 4:
            return
        weights, index, basis = world.weights, col, None
        if world.retained is not None and col in world.retained[0]:
            cols, basis, weights = world.retained
            index = cols.index(col)
        x = world._features(np.stack([r[1] for r in rows]), np.array([r[2] for r in rows]),
                            [r[3] for r in rows], include_history=bool(world.active_history_dim),
                            basis=basis)
        if not world.active_history_dim and world.history_dim:
            x = np.column_stack((x[:, :-1], np.zeros((n, world.history_dim)), x[:, -1]))
        delta = _correction(x[:cut], error[:cut], world.ridge)
        # A constant residual on just one predicted level gives no evidence
        # for shifting every other level. Anchor the affine update at the
        # farther observed endpoint. No unexecuted action supplies a label.
        old = weights[:, index]
        fitted = x[:cut] @ old
        center = fitted.mean()
        anchor = max(bounds, key=lambda z: abs(z - center))
        distance = center - anchor
        anchored = (abs(distance) > 1e-8 and np.ptp(fitted) < .01 * abs(distance)
                    and np.std(error[:cut]) < .01 * abs(error[:cut].mean()))
        if anchored:
            slope = error[:cut].mean() / distance
            delta = slope * old
            delta[-1] -= anchor * slope
        before = error[cut:]**2
        after = (error[cut:] - x[cut:] @ delta)**2
        active = before > max(4 * prior, 1e-10 * before.mean())
        if active.sum() < 3:
            return
        for ix in np.array_split(np.arange(len(before)), 2):
            changed = ix[active[ix]]
            if not (len(changed) and after[ix].mean() < .3 * before[ix].mean()
                    and np.mean(after[changed] < before[changed]) >= .75):
                return
        weights[:, index] += delta
        self.changes[col] = rows[0][0]
        self.mse[col] = after.mean()
        self.events.append(dict(column=col, start=rows[0][0], accepted=rows[-1][0],
                                boundary=boundary, fit=cut, validation=n-cut, anchored=bool(anchored),
                                before=float(before.mean()), after=float(after.mean())))

    def refitting(self):
        # Pending errors belong to the previous prediction function.
        self.pending.clear()
        self.samples.clear()
        changes, self.changes = self.changes, {}
        return changes
