"""Generic event/context features for predictive state.

Callers provide event channels discovered by any self-supervised mechanism
(prediction-error spikes, change points, cuts, ...).  The adapter adds current
event values, time since the last event, and optional event-state/event-action
interactions.  It has no task-specific event names or semantics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EventContextConfig:
    include_states: bool = True
    include_events: bool = True
    include_time_since: bool = True
    include_interactions: bool = True
    include_action_interactions: bool = True
    max_time: float = 50.0


class EventContext:
    """Turn generic event channels into optional context features."""

    def __init__(self, config: EventContextConfig | None = None):
        self.config = config or EventContextConfig()
        if self.config.max_time <= 0:
            raise ValueError("max_time must be positive")
        self.state_dim_: int | None = None
        self.action_dim_: int | None = None
        self.event_dim_: int | None = None

    def fit(self, states, actions=None, events=None, episodes=None):
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        self.state_dim_ = int(states.shape[1])
        if actions is None:
            self.action_dim_ = 0
        else:
            actions = np.asarray(actions, dtype=float)
            if actions.ndim == 1:
                actions = actions[:, None]
            if actions.ndim != 2:
                raise ValueError("actions must be 1D or 2D")
            self.action_dim_ = int(actions.shape[1])
        events = np.asarray(events, dtype=float)
        if events.ndim == 1:
            events = events[:, None]
        if events.ndim != 2:
            raise ValueError("events must be 1D or 2D")
        self.event_dim_ = int(events.shape[1])
        if episodes is not None and len(episodes) != len(states):
            raise ValueError("episodes and states must have the same length")
        return self

    def _time_since(self, events, episodes):
        events = np.asarray(events, dtype=float)
        episodes = (
            np.zeros(len(events), dtype=int)
            if episodes is None else np.asarray(episodes)
        )
        output = np.ones_like(events, dtype=float)
        grouped: dict[int, list[int]] = {}
        for index, episode in enumerate(episodes):
            grouped.setdefault(int(episode), []).append(index)
        for indices in grouped.values():
            last = [-1] * events.shape[1]
            for position, index in enumerate(indices):
                for channel in range(events.shape[1]):
                    if events[index, channel] > 0.5:
                        last[channel] = position
                        output[index, channel] = 0.0
                    elif last[channel] >= 0:
                        output[index, channel] = min(
                            float(position - last[channel]),
                            float(self.config.max_time),
                        ) / float(self.config.max_time)
                    else:
                        output[index, channel] = 1.0
        return output

    @property
    def dim(self) -> int:
        if self.state_dim_ is None:
            raise RuntimeError("fit must be called first")
        total = 0
        if self.config.include_states:
            total += self.state_dim_
        if self.config.include_events:
            total += self.event_dim_
        if self.config.include_time_since:
            total += self.event_dim_
        if self.config.include_interactions:
            total += self.event_dim_ * self.state_dim_
        if self.config.include_action_interactions and self.action_dim_:
            total += self.event_dim_ * self.action_dim_
        return total

    def feature_names(self):
        if self.state_dim_ is None:
            raise RuntimeError("fit must be called first")
        names = []
        if self.config.include_states:
            names.extend("state_%d" % index for index in range(self.state_dim_))
        if self.config.include_events:
            names.extend("event_%d" % index for index in range(self.event_dim_))
        if self.config.include_time_since:
            names.extend("event_age_%d" % index for index in range(self.event_dim_))
        if self.config.include_interactions:
            for event in range(self.event_dim_):
                names.extend(
                    "event_%d_state_%d" % (event, index)
                    for index in range(self.state_dim_)
                )
        if self.config.include_action_interactions and self.action_dim_:
            for event in range(self.event_dim_):
                names.extend(
                    "event_%d_action_%d" % (event, index)
                    for index in range(self.action_dim_)
                )
        return names

    def transform(self, states, actions=None, events=None, episodes=None):
        states = np.asarray(states, dtype=float)
        if states.ndim != 2:
            raise ValueError("states must be a 2D array")
        if self.state_dim_ is None:
            self.fit(states, actions, events, episodes)
        if states.shape[1] != self.state_dim_:
            raise ValueError("state dimension changed after fit")
        if actions is None:
            action_matrix = np.zeros((len(states), 0), dtype=float)
        else:
            action_matrix = np.asarray(actions, dtype=float)
            if action_matrix.ndim == 1:
                action_matrix = action_matrix[:, None]
            if action_matrix.ndim != 2:
                raise ValueError("actions must be 1D or 2D")
            if action_matrix.shape[1] != self.action_dim_:
                raise ValueError("action dimension changed after fit")
        events = np.asarray(events, dtype=float)
        if events.ndim == 1:
            events = events[:, None]
        if events.ndim != 2 or events.shape[1] != self.event_dim_:
            raise ValueError("event dimension changed after fit")
        if episodes is None:
            episodes = np.zeros(len(states), dtype=int)
        columns = []
        if self.config.include_states:
            columns.append(states)
        if self.config.include_events:
            columns.append(events)
        if self.config.include_time_since:
            columns.append(self._time_since(events, episodes))
        if self.config.include_interactions:
            columns.append(np.column_stack([
                states * events[:, [channel]]
                for channel in range(events.shape[1])
            ]))
        if self.config.include_action_interactions and action_matrix.shape[1]:
            columns.append(np.column_stack([
                action_matrix * events[:, [channel]]
                for channel in range(events.shape[1])
            ]))
        return np.column_stack(columns)
