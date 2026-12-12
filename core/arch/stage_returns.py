"""Bounded, action-conditioned return traces across real stage cuts."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ReturnEstimate:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def stderr(self):
        if self.count < 2:
            return float("inf")
        return (max(0., self.m2) / (self.count * (self.count - 1))) ** 0.5


@dataclass
class PendingReturn:
    key: tuple
    action: int
    predicted_hit: int | None
    steps: int = 0
    value: float = 0.0
    discount: float = 1.0


class StageReturns:
    """Estimate returns for executed alternatives, never for imagined branches.

    Repeating an action in the same passage supplies one sample. The first
    decision fixes the start of that sample. Its clock continues across cuts.
    """
    def __init__(self, horizon: int, gamma: float):
        if horizon < 1 or not 0 <= gamma <= 1:
            raise ValueError("invalid delayed stage horizon or discount")
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.estimates: dict[tuple, dict[int, ReturnEstimate]] = {}
        self.episode: dict[tuple, dict[int, ReturnEstimate]] = {}
        self.contrasts: dict[tuple, dict[tuple[int, int], ReturnEstimate]] = {}
        self.pending: list[PendingReturn] = []
        self.seen = set()
        self.censored = 0
        self.settled = 0
        self.intermediate_hits = 0

    def _close_episode(self):
        # Overlapping windows must not masquerade as independent evidence.
        for key, values in self.episode.items():
            for a, own in values.items():
                for b, peer in values.items():
                    if a < b:
                        pairs = self.contrasts.setdefault(key, {})
                        pairs.setdefault((a, b), ReturnEstimate()).update(own.mean - peer.mean)
        self.episode.clear()

    def reset_episode(self):
        self._close_episode()
        # A replay budget ending is not an observed terminal.
        self.censored += len(self.pending)
        self.pending.clear()
        self.seen.clear()

    def observe(self, key, action, hit, signal, cut, done):
        if key is not None and action is not None and (key, action) not in self.seen:
            self.seen.add((key, action))
            self.pending.append(PendingReturn(key, int(action), hit))
            self.intermediate_hits += int(hit is not None)
        reward = float(signal.dopamine) - float(signal.pain)
        tail = []
        for trace in self.pending:
            trace.value += trace.discount * reward
            trace.discount *= self.gamma
            trace.steps += 1
            if done or trace.steps >= self.horizon:
                actions = self.estimates.setdefault(trace.key, {})
                actions.setdefault(trace.action, ReturnEstimate()).update(trace.value)
                current = self.episode.setdefault(trace.key, {})
                current.setdefault(trace.action, ReturnEstimate()).update(trace.value)
                self.settled += 1
            else:
                tail.append(trace)
        self.pending = tail
        if done:
            self._close_episode()
        if cut or done:
            self.seen.clear()

    def supported(self, key, action, minimum, alternatives):
        """Conservative screening heuristic, not a causal effect estimate."""
        pairs = self.contrasts.get(key, {})
        compared = False
        for other in alternatives:
            if action == other:
                continue
            pair = pairs.get((min(action, other), max(action, other)))
            if pair is None or pair.count < minimum:
                return False
            advantage = pair.mean if action < other else -pair.mean
            if advantage <= 2 * pair.stderr:
                return False
            compared = True
        return compared

    def diagnostics(self):
        return dict(
            horizon=self.horizon, settled=self.settled, censored=self.censored,
            pending=len(self.pending), predicted_hits=self.intermediate_hits,
            contrasts=[
                dict(key=key, pair=pair, episodes=s.count, mean=s.mean,
                     stderr=s.stderr if s.count > 1 else None)
                for key, pairs in self.contrasts.items() for pair, s in pairs.items()
            ],
            estimates=[
                dict(key=key, action=action, count=estimate.count, mean=estimate.mean)
                for key, actions in self.estimates.items()
                for action, estimate in actions.items()
            ],
        )
