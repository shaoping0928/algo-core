"""Shadow forecasts of observable motion for specified action sequences.

A direct map is fitted independently at each time scale. For an exact
composition control, cache the effect of a word under the *one-step* map.
Neither the cache nor the regression contains terminal, value or stage labels.
The output omits the planner's circuit and phase cursor and cannot be used
as a substitute for an executable planning state.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .predictive_stages import _fit_map


@dataclass
class _Map:
    # Row-vector convention. The state includes a newest-first action queue.
    linear: np.ndarray
    bias: np.ndarray
    effects: np.ndarray
    seen: np.ndarray

    def apply(self, state, word):
        slots = np.arange(len(word))
        if not self.seen[slots, word].all():
            return None
        offset = self.effects[slots, word].sum(axis=0)
        return state @ self.linear + self.bias + offset


def _fit_map_at_horizon(x, y, controls, obs_dim, codes):
    """Learn only the displacement. Propagate the action queue exactly."""
    n, width = x.shape
    h, k = controls.shape[1], len(codes)
    design = np.column_stack((x, codes[controls].reshape(n, h*k)))
    displacement = y - x[:, :obs_dim]
    weights = _fit_map(design, displacement, 1e-7)
    linear = np.eye(width)
    linear[:, :obs_dim] += weights[:width]
    bias = np.zeros(width)
    bias[:obs_dim] = displacement.mean(axis=0) - design.mean(axis=0) @ weights
    effects = np.zeros((h, k, width))
    effects[:, :, :obs_dim] = weights[width:].reshape(h, k, obs_dim)

    # Old queue entries move right by h slots. The latest new action
    # (last in chronological order) occupies slot zero.
    linear[:, obs_dim:] = 0.
    keep = width - obs_dim - h*k
    if keep > 0:
        linear[obs_dim:obs_dim+keep, obs_dim+h*k:] = np.eye(keep)
    for j in range(min(h, (width-obs_dim)//k)):
        start = obs_dim + j*k
        effects[-1-j, :, start:start+k] = codes
    seen = np.zeros((h, k), dtype=bool)
    seen[np.arange(h), controls] = True
    return _Map(linear, bias, effects, seen)


def _starts(rows, offset, history):
    """Return all legal starting positions and nonterminal steps available.

    A clipped head can supply past actions only after its missing history
    has shifted out. A terminal arrival can be a reset observation.
    """
    starts, remaining = [], []
    base = 0
    for _, group in groupby(rows, key=lambda f: f.episode):
        ep = list(group)
        end = base + len(ep)
        if all(not a.done and b.step == a.step+1 and np.array_equal(a.after, b.before)
               for a, b in zip(ep, ep[1:])):
            first = max(base if ep[0].step == 0 else base + history, offset)
            stop = end - int(ep[-1].done)
            starts.extend(range(first, stop))
            remaining.extend(range(stop-first, 0, -1))
        base = end
    return np.asarray(starts, dtype=int), np.asarray(remaining, dtype=int)


class DyadicTransition:
    """Bounded, action-conditioned forecasts over a committed experience tree."""

    def __init__(self, horizons=(1, 2, 4, 8, 16, 32), history_size=5, *,
                 max_frames=8192, cache_size=512, max_features=512):
        self.horizons = tuple(horizons)
        if (not self.horizons or any(type(h) is not int or h <= 0 or h & (h-1)
                                     for h in self.horizons)
                or self.horizons != tuple(sorted(set(self.horizons)))):
            raise ValueError("expected increasing powers of two")
        if (type(history_size) is not int or history_size < 0
                or type(max_frames) is not int or max_frames < 1
                or type(cache_size) is not int or cache_size < 0
                or type(max_features) is not int or max_features < 1):
            raise ValueError("invalid history, training window or memory budget")
        self.history_size = history_size
        self.max_frames = max_frames
        self.cache_size = cache_size
        self.max_features = max_features
        self.version = 0
        self._clear()

    def _clear(self):
        self._maps = {}
        self._powers = {}
        self._codes = {}
        self._cache = OrderedDict()
        self._hits = self._misses = 0
        self._support = {}
        self._start = self._stop = self._dim = 0

    def fit(self, tree):
        """Refit from all overlapping eligible starts in the retained window."""
        self._clear()
        self.version += 1
        self._stop = len(tree.frames)
        self._start = max(0, self._stop-self.max_frames)
        read = max(0, self._start-self.history_size)
        rows = tree.frames[read:self._stop]
        if not rows:
            return
        self._dim = len(rows[0].before)
        ids, room = _starts(rows, self._start-read, self.history_size)
        # Include the preceding actions needed to recover a clipped history.
        # Only actions with nonterminal support may occur in future plans.
        eligible = {rows[i].action for i in ids}
        for i in ids[:self.history_size]:
            length = min(rows[i].step, self.history_size)
            eligible.update(f.action for f in rows[i-length:i])
        self._codes = {a: j for j, a in enumerate(sorted(eligible))}
        k = len(self._codes)
        acts = np.array([self._codes.get(r.action, -1) for r in rows], dtype=int)
        steps = np.array([r.step for r in rows])
        before = np.array([r.before for r in rows], dtype=float)
        after = np.array([r.after for r in rows], dtype=float)
        if not np.isfinite(before[ids]).all() or not np.isfinite(after[ids]).all():
            raise ValueError("nonfinite motion sample")
        # Require more examples than free features. Avoid fitting an
        # independent long map to a few surviving fragments.
        levels = {1, *self.horizons, *(h//2 for h in self.horizons if h > 1)}
        for h in sorted(levels):
            starts = ids[room >= h]
            self._support[h] = len(starts)
            width = self._dim + k*self.history_size
            if (not k or width + h*k > self.max_features or
                    len(starts) < max(4, 2*(width+h*(k-1)+1))):
                continue
            codes = np.eye(k)
            lag = np.arange(1, self.history_size+1)
            prev = starts[:, None] - lag
            history = codes[acts[prev.clip(min=0)]]
            history[lag > steps[starts, None]] = 0.
            controls = acts[starts[:, None] + np.arange(h)]
            x = np.column_stack((before[starts], history.reshape(len(starts), -1)))
            y = after[starts+h-1]
            self._maps[h] = _fit_map_at_horizon(x, y, controls, self._dim, codes)
        if 1 in self._maps:
            self._powers[1] = self._maps[1].linear
            h = 1
            while h < max(self.horizons):
                self._powers[2*h] = self._powers[h] @ self._powers[h]
                h *= 2

    def report(self):
        return dict(version=self.version, first=self._start, stop=self._stop,
                    support=dict(self._support), fitted=sorted(self._maps),
                    cached=len(self._cache), hits=self._hits, misses=self._misses)

    def frozen(self):
        """Share immutable fitted maps. Start evaluation with a cold private cache."""
        from copy import copy
        view = copy(self)
        view._cache = OrderedDict()
        view._hits = view._misses = 0
        return view

    def _inputs(self, before, history, actions):
        if 1 not in self._maps:
            return None
        x = np.asarray(before, dtype=float)
        hist = np.asarray(history)
        if (x.shape != (self._dim,) or hist.ndim != 1 or np.ndim(actions) != 1
                or not np.isfinite(x).all()):
            raise ValueError("invalid observation or history")
        try:
            word = tuple(self._codes[a] for a in actions)
            past = [self._codes[a] for a in hist[:self.history_size]]
        except KeyError:
            return None
        if not all(self._maps[1].seen[0, a] for a in word):
            return None
        state = np.zeros(len(self._powers[1]))
        state[:self._dim] = x
        for pos, a in enumerate(past):
            state[self._dim + pos*len(self._codes) + a] = 1.
        return state, word

    def _offset(self, word):
        # For a fixed length h all action words share the same linear part.
        # Cache only the affine offsets, never a state-specific forecast.
        cached = self._cache.get(word)
        if cached is not None:
            self._cache.move_to_end(word)
            self._hits += 1
            return cached
        self._misses += 1
        mid = len(word)//2
        if not mid:
            model = self._maps[1]
            offset = model.bias + model.effects[0, word[0]]
        else:
            offset = self._offset(word[:mid]) @ self._powers[mid] + self._offset(word[mid:])
        if self.cache_size:
            self._cache[word] = offset
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return offset

    def _roll(self, state, word):
        model = self._maps[1]
        for a in word:
            state = state @ model.linear + model.bias + model.effects[0, a]
            yield state[:self._dim]

    def path(self, before, history, actions):
        """One-step model trajectory. Supports arbitrary nonempty plan lengths."""
        inputs = self._inputs(before, history, actions)
        if inputs is None or not inputs[1]:
            return None
        path = np.array(list(self._roll(*inputs)))
        return path if np.isfinite(path).all() else None

    def prefix(self, before, history, actions):
        """Yield each supported prefix independent of later action availability."""
        inputs = self._inputs(before, history, ())
        if inputs is None:
            return
        state, _ = inputs
        model = self._maps[1]
        for action in actions:
            code = self._codes.get(action)
            if code is None or not model.seen[0, code]:
                break
            state = state @ model.linear + model.bias + model.effects[0, code]
            if not np.isfinite(state).all():
                break
            yield state[:self._dim]

    def predict(self, before, history, actions):
        """Compare endpoints at the same prefix under the same proposed actions."""
        h = len(actions)
        if h not in self.horizons:
            return {}
        inputs = self._inputs(before, history, actions)
        if inputs is None:
            return {}
        state, word = inputs
        result = {"step": deque(self._roll(state, word), maxlen=1)[0],
                  "composed": (state @ self._powers[h] + self._offset(word))[:self._dim]}
        if h in self._maps:
            direct = self._maps[h].apply(state, word)
            if direct is not None:
                result["direct"] = direct[:self._dim]
        half = self._maps.get(h//2)
        if half is not None:
            mid = half.apply(state, word[:h//2])
            if mid is not None:
                both = half.apply(mid, word[h//2:])
                if both is not None:
                    result["halves"] = both[:self._dim]
        return {key: value for key, value in result.items() if np.isfinite(value).all()}
