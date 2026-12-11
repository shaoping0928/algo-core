"""Transition-level prediction-failure memory (V1).

The memory stores transitions whose pre-fit value/world predictions were
surprising relative to their self-supervised targets.  It is deliberately
episode-insensitive: episodes are only used to build local context windows and
to deduplicate ``(episode, step)`` keys.  Failure is *not* defined by terminal
pain; a perfectly successful episode can contribute a high-value-error
transition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .types import StateTransition, Transition


class RunningScale:
    """Robust median/MAD scale for one prediction-error head."""

    def __init__(self, window: int = 2000, min_count: int = 64) -> None:
        self.window = max(int(window), 8)
        self.min_count = max(int(min_count), 1)
        self.values: list[float] = []

    def update(self, value: float) -> None:
        value = float(value)
        if not np.isfinite(value):
            return
        self.values.append(value)
        if len(self.values) > self.window:
            self.values = self.values[-self.window:]

    @property
    def ready(self) -> bool:
        return len(self.values) >= self.min_count

    def summary(self) -> tuple[float, float]:
        if not self.values:
            return 0.0, 1.0
        arr = np.asarray(self.values, dtype=float)
        median = float(np.median(arr))
        mad = float(np.median(np.abs(arr - median))) * 1.4826
        return median, max(mad, 1e-9)

    def score(self, value: float) -> float:
        if not self.ready or not np.isfinite(value):
            return 0.0
        median, scale = self.summary()
        return abs(float(value) - median) / scale


@dataclass
class FailureRecord:
    transition: Transition | StateTransition
    head: str
    scores: dict[str, float]
    raw_errors: dict[str, float]
    round_index: int
    context: list[Transition | StateTransition] = field(default_factory=list)

    @property
    def score(self) -> float:
        return float(max(self.scores.values(), default=0.0))


class PredictionFailureMemory:
    """Recent replay plus a bounded set of high-surprise transitions."""

    def __init__(
        self,
        replay_size: int = 4000,
        *,
        surprise_fraction: float = 0.25,
        threshold: float = 2.5,
        warmup: int = 64,
        context_steps: int = 2,
    ) -> None:
        self.replay_size = max(int(replay_size), 1)
        self.surprise_fraction = float(np.clip(surprise_fraction, 0.0, 0.9))
        self.surprise_capacity = max(
            int(round(self.replay_size * self.surprise_fraction)), 1,
        )
        self.threshold = float(threshold)
        self.context_steps = max(int(context_steps), 0)
        self.scales = {
            "value": RunningScale(min_count=warmup),
            "world": RunningScale(min_count=warmup),
        }
        self.records: dict[tuple[int, int], FailureRecord] = {}
        self.last_round = -1

    @staticmethod
    def _key(transition: StateTransition) -> tuple[int, int]:
        return int(transition.episode), int(transition.step)

    def _value_errors(
        self, transitions: Sequence[StateTransition], system,
    ) -> dict[tuple[int, int], float]:
        if not transitions:
            return {}
        states = np.vstack([row.state.as_array() for row in transitions])
        next_states = np.vstack([row.next_state.as_array() for row in transitions])
        _, values = system.value.predict_batch(states)
        _, next_values = system.value.predict_batch(next_states)
        gamma = float(
            getattr(
                system.value,
                "value_gamma",
                getattr(system.config, "gamma", 0.98),
            )
        )
        errors: dict[tuple[int, int], float] = {}
        for index, row in enumerate(transitions):
            done = bool(
                getattr(row.signal, "done", False)
                or float(row.signal.pain) > 0.5
            )
            target = float(row.signal.dopamine) + gamma * (
                0.0 if done else float(next_values[index])
            )
            errors[self._key(row)] = abs(target - float(values[index]))
        return errors

    def _world_errors(
        self, transitions: Sequence[StateTransition], system,
    ) -> dict[tuple[int, int], float]:
        world = getattr(system, "world", None)
        if world is None:
            return {}
        errors: dict[tuple[int, int], float] = {}
        for row in transitions:
            try:
                prediction = world.predict(row.state, row.action, row.history)
                pv = np.asarray(prediction.as_array(), dtype=float).reshape(-1)
                nv = np.asarray(row.next_state.as_array(), dtype=float).reshape(-1)
                if pv.shape != nv.shape or pv.size == 0:
                    continue
                errors[self._key(row)] = float(np.mean((pv - nv) ** 2))
            except Exception:
                continue
        return errors

    def observe(
        self,
        transitions: Sequence[Transition | StateTransition],
        system,
        round_index: int,
    ) -> None:
        """Record pre-fit prediction failures for the incoming transitions.

        Training rows are usually raw ``Transition`` objects.  They carry
        observations, not encoded states, so the system's own encoder is used
        once to obtain the state/next-state pair for prediction.  The original
        row is kept for replay; the encoded copy is only used to score errors.
        """
        rows = list(transitions)
        if not rows:
            return
        if hasattr(rows[0], "state"):
            encoded = rows
        else:
            encode = getattr(system, "encode_transitions", None)
            if encode is None:
                return
            encoded = encode(
                rows,
                observe_regions=False,
                observe_edges=False,
                track_candidates=False,
            )
        original = {self._key(row): row for row in rows}
        if not encoded:
            return
        self.last_round = int(round_index)
        value_errors = self._value_errors(encoded, system)
        world_errors = self._world_errors(encoded, system)

        # Build local context inside each episode; episode ids never decide
        # whether a transition is a failure.
        by_episode: dict[int, list[Transition | StateTransition]] = {}
        for row in rows:
            by_episode.setdefault(int(row.episode), []).append(row)
        context: dict[
            tuple[int, int], list[Transition | StateTransition],
        ] = {}
        if self.context_steps > 0:
            for items in by_episode.values():
                items = sorted(items, key=lambda r: int(r.step))
                for index, row in enumerate(items):
                    lo = max(0, index - self.context_steps)
                    hi = min(len(items), index + self.context_steps + 1)
                    context[self._key(row)] = items[lo:hi]

        for row in encoded:
            key = self._key(row)
            raw: dict[str, float] = {}
            scores: dict[str, float] = {}
            if key in value_errors:
                raw["value"] = value_errors[key]
                self.scales["value"].update(value_errors[key])
                scores["value"] = self.scales["value"].score(value_errors[key])
            if key in world_errors:
                raw["world"] = world_errors[key]
                self.scales["world"].update(world_errors[key])
                scores["world"] = self.scales["world"].score(world_errors[key])
            if not scores:
                continue
            head = max(scores, key=scores.get)
            if scores[head] < self.threshold:
                continue
            record = FailureRecord(
                transition=original.get(key, row),
                head=head,
                scores=scores,
                raw_errors=raw,
                round_index=int(round_index),
                context=context.get(key, []),
            )
            previous = self.records.get(key)
            if previous is None or record.score > previous.score:
                self.records[key] = record

        if len(self.records) > self.surprise_capacity:
            kept = sorted(
                self.records.values(),
                key=lambda record: record.score,
                reverse=True,
            )[: self.surprise_capacity]
            self.records = {self._key(record.transition): record for record in kept}

    def compose(
        self, recent_rows: Sequence[Transition | StateTransition],
    ) -> list[Transition | StateTransition]:
        """Return surprise transitions plus the remaining recent budget."""
        surprise = [record.transition for record in self.records.values()]
        surprise_keys = {self._key(row) for row in surprise}
        recent = [
            row for row in recent_rows
            if self._key(row) not in surprise_keys
        ]
        recent_budget = max(self.replay_size - len(surprise), 0)
        if recent_budget and len(recent) > recent_budget:
            recent = recent[-recent_budget:]
        return surprise + recent

    def stats(self) -> dict:
        counts: dict[str, int] = {}
        for record in self.records.values():
            counts[record.head] = counts.get(record.head, 0) + 1
        return {
            "records": len(self.records),
            "capacity": self.surprise_capacity,
            "by_head": counts,
            "last_round": self.last_round,
        }
