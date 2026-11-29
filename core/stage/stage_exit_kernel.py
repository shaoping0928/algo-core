"""Empirical first-exit predictions from realized, ordered action prefixes."""

from dataclasses import dataclass

import numpy as np


EXIT = 0
TERMINAL = 1
CENSORED = 2
STAY = -1


@dataclass(frozen=True)
class StageExitEstimate:
    # Destination -1 means observed to stay through this window.
    destination: dict
    terminal: float
    unknown: float
    episodes: int
    # Probability-weighted observed feedback through exits in the requested window.
    feedback_mass: float = 0.0
    feedback_sum: float = 0.0
    feedback_square: float = 0.0


class StageExitKernel:
    """Condition on an exact observed action prefix and marginalize later actions.

    The adapter supplies actions aligned to their effect, in temporal order.
    First exits, terminal events and right-censoring are separate observations.
    Support counts distinct episodes, even if windows within one episode overlap.
    """

    def __init__(self, n_states, n_actions, *, max_prefix=3, min_episodes=5, max_window=64):
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.max_prefix = int(max_prefix)
        self.min_episodes = int(min_episodes)
        self.max_window = int(max_window)
        if min(self.n_states, self.n_actions, self.max_prefix, self.min_episodes, self.max_window) < 1:
            raise ValueError("state, action, prefix, support and window sizes must be positive")
        self.outcome_width = (self.n_states + 2) * (self.max_window + 1)
        if self.n_states * self.n_actions ** self.max_prefix * self.outcome_width > np.iinfo(np.int64).max:
            raise ValueError("encoded transition key exceeds int64")
        self.tables = []

    def fit(self, source, actions, episodes, destination, duration, kind, *, feedback=None):
        source, actions, episodes, destination, duration, kind = (
            np.asarray(x, dtype=np.int64) for x in (source, actions, episodes, destination, duration, kind)
        )
        n = len(source)
        if actions.shape != (n, self.max_prefix) or any(x.shape != (n,) for x in
                                                        (source, episodes, destination, duration, kind)):
            raise ValueError("all columns must describe the same observations")
        if ((source < 0) | (source >= self.n_states)).any() or ((actions < 0) | (actions >= self.n_actions)).any():
            raise ValueError("state or action encoded outside the configured range")
        if (((kind < EXIT) | (kind > CENSORED)).any() or ((duration < 1) | (duration > self.max_window)).any()
                or ((kind == EXIT) & ((destination < 0) | (destination >= self.n_states)
                                      | (destination == source))).any()):
            raise ValueError("invalid event, duration or exit destination")
        observed = None if feedback is None else np.asarray(feedback, dtype=float)
        if observed is not None and observed.shape != (n,):
            raise ValueError("feedback must align with transition rows")
        category = np.where(kind == EXIT, destination, self.n_states + kind - TERMINAL)
        outcome = category * (self.max_window + 1) + duration
        _, ep_codes = np.unique(episodes, return_inverse=True)
        n_episodes = max(1, int(ep_codes.max()) + 1) if n else 1
        if self.n_states * self.n_actions ** self.max_prefix * n_episodes > np.iinfo(np.int64).max:
            raise ValueError("episode support key exceeds int64")
        self.tables = []
        self.first_recorded_stop = int(duration.min()) if n else self.max_window
        keys = source.copy()
        for length in range(self.max_prefix + 1):
            if length:
                keys = keys * self.n_actions + actions[:, length - 1]
            # Prefixes must finish before or at the recorded boundary. An
            # adapter using delayed controls supplies the actual acting prefix.
            mask = duration >= length
            key = keys[mask]
            distinct = np.unique(key * n_episodes + ep_codes[mask]) // n_episodes
            supported, support = np.unique(distinct, return_counts=True)
            threshold = 1 if length == 0 else self.min_episodes
            keep = support >= threshold
            supported, support = supported[keep], support[keep]
            valid = np.isin(key, supported)
            packed = key[valid] * self.outcome_width + outcome[mask][valid]
            encoded, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
            feedback_counts = feedback_sum = feedback_square = None
            if observed is not None:
                selected = observed[mask][valid]
                finite = np.isfinite(selected)
                observed_value = np.where(finite, selected, 0.0)
                feedback_counts = np.bincount(inverse, weights=finite, minlength=len(encoded))
                feedback_sum = np.bincount(inverse, weights=observed_value, minlength=len(encoded))
                feedback_square = np.bincount(inverse, weights=observed_value ** 2, minlength=len(encoded))
            self.tables.append((supported, support, encoded, counts, feedback_counts, feedback_sum,
                                feedback_square))
        return self

    def _lookup(self, source, actions):
        key = int(source)
        for action in actions:
            key = key * self.n_actions + action
        row = self.tables[len(actions)]
        keys, support, encoded, counts, fb_counts, fb_sum = row[:6]
        fb_square = row[6] if len(row) > 6 else None
        i = np.searchsorted(keys, key)
        if i == len(keys) or keys[i] != key:
            return None
        lo, hi = np.searchsorted(encoded, (key * self.outcome_width, (key + 1) * self.outcome_width))
        return int(support[i]), lo, hi, encoded, counts, fb_counts, fb_sum, fb_square

    def predict(self, source, actions, window):
        window = int(window)
        if not 1 <= window <= self.max_window:
            raise ValueError("requested window outside the fitted range")
        actions = tuple(int(x) for x in actions)[:window]
        if (not 0 <= source < self.n_states or len(actions) > self.max_prefix
                or any(not 0 <= action < self.n_actions for action in actions)):
            return StageExitEstimate({}, 0.0, 1.0, 0)
        destination = {}
        terminal = unknown = feedback_mass = feedback_sum = feedback_square = 0.0
        carry = 1.0
        episodes = None
        # A long observed prefix contains only survivors of earlier steps.
        # Retain early stops using their shorter causal prefix before querying
        # the longer one on the remaining mass.
        first_stop = min(len(actions), getattr(self, "first_recorded_stop", self.max_window))
        for length in range(first_stop, len(actions) + 1):
            if carry <= 0.0:
                break
            result = self._lookup(source, actions[:length])
            if result is None:
                unknown += carry
                break
            support, lo, hi, encoded, counts, fb_counts, fb_sum, fb_square = result
            episodes = support if episodes is None else min(episodes, support)
            weights = counts[lo:hi]
            total = float(weights.sum())
            category, time = np.divmod(encoded[lo:hi] % self.outcome_width, self.max_window + 1)
            next_carry = 0.0
            is_final = length == len(actions)
            for j, (target, stop, count) in enumerate(zip(category, time, weights), lo):
                mass = carry * float(count / total)
                if not is_final and stop > length:
                    next_carry += mass
                    continue
                if stop > window or (stop == window and target == self.n_states + 1):
                    destination[STAY] = destination.get(STAY, 0.0) + mass
                elif target == self.n_states + 1:
                    unknown += mass
                else:
                    if target == self.n_states:
                        terminal += mass
                    else:
                        destination[int(target)] = destination.get(int(target), 0.0) + mass
                    if fb_counts is not None:
                        feedback_mass += carry * float(fb_counts[j] / total)
                        feedback_sum += carry * float(fb_sum[j] / total)
                        if fb_square is not None:
                            feedback_square += carry * float(fb_square[j] / total)
            carry = next_carry
        return StageExitEstimate(destination, terminal, unknown, episodes or 0,
                                 feedback_mass, feedback_sum, feedback_square)
