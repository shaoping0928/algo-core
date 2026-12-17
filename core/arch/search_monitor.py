"""Prequential self-observation of the two feedback heads used by search.

There is one label per executed transition. The reference, the action mean,
and the chosen action's forecast all predict that same label. No counterfactual
action receives a label. Simulations only query the last closed evidence.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from .beam_trace import BeamTrace

if TYPE_CHECKING:
    from .search_reflection import RoutingProposal

from .transition_kernel import (
    FunctionTransition, TransitionKernel, TransitionResult, TransitionSpec, TransitionState,
)


@dataclass(frozen=True)
class SearchMonitorConfig:
    control: bool = False
    window: int = 24
    min_episodes: int = 4
    confidence: float = 1.
    reflection: bool = False
    reflection_incremental: bool = False
    reflection_budget: int | None = None

    def __post_init__(self):
        if type(self.control) is not bool:
            raise TypeError("control must be a bool")
        if type(self.reflection) is not bool:
            raise TypeError("reflection must be a bool")
        if self.control and self.reflection:
            raise ValueError("reflection and legacy control are mutually exclusive")
        if type(self.reflection_incremental) is not bool:
            raise TypeError("reflection_incremental must be a bool")
        if self.reflection_budget is not None and (
                type(self.reflection_budget) is not int or not 1 <= self.reflection_budget <= 2 * len(HEADS)):
            raise ValueError("reflection_budget must be a positive number of available targets")
        if not self.reflection and (self.reflection_incremental or self.reflection_budget is not None):
            raise ValueError("enable reflection before configuring its targets or discovery budget")
        if (type(self.window) is not int or type(self.min_episodes) is not int
                or not 2 <= self.min_episodes <= self.window):
            raise ValueError("expected 2 <= min_episodes <= window")
        if not isfinite(self.confidence) or self.confidence < 0:
            raise ValueError("confidence must be finite and nonnegative")


HEADS = ("reward", "done")
OFF, STATE, ACTION = range(3)


@dataclass(frozen=True)
class HeadObservation:
    predictions: tuple[float, ...]
    reference: float
    mean: float
    spread: float
    episodes: int
    # Lower bounds on reference -> state, state -> action and reference -> action.
    state_gain: float
    action_gain: float
    total_gain: float
    residual: float

    @property
    def above(self):
        return self.mean > self.reference

    def inputs(self):
        return {k: float(v) for k, v in vars(self).items() if k != "predictions"}


@dataclass(frozen=True)
class SearchObservation:
    """Frozen at the root, before pruning, exploration and external feedback."""

    version: int
    actions: tuple[int, ...]
    heads: tuple[HeadObservation, HeadObservation]
    modes: tuple[int, int]
    trace: BeamTrace | None = None
    proposal: RoutingProposal | None = None

    def feedback(self, action, signal, *, planned, controlled, tied_actions=0):
        idx = self.actions.index(action)
        record = dict(version=self.version, action=int(action), planned=planned,
                      controlled=planned and controlled, tied_actions=int(tied_actions) if planned else 0)
        if self.proposal is not None:
            record["reflection"] = {key: values for key, values in vars(self.proposal).items() if values}
        for name, head, mode, target in zip(
                HEADS, self.heads, self.modes, (signal.dopamine, signal.done)):
            y = float(target)
            prediction = head.predictions[idx]
            error = y - prediction
            state_loss = (y - head.mean)**2
            record[name] = dict(
                **head.inputs(), mode=mode, prediction=prediction, actual=y, error=error,
                state_improvement=(y - head.reference)**2 - state_loss,
                action_improvement=state_loss - error**2,
            )
        return record


def _choose_forecast(state):
    """An internal decision, with no access to the outcome being forecast."""
    x = state.values
    mode = OFF
    if x["episodes"] >= x["min_episodes"]:
        if x["action_gain"] > 0 and x["total_gain"] > 0:
            mode = ACTION
        elif x["state_gain"] > 0:
            mode = STATE
    return TransitionResult(True, state.with_values({"mode": mode}), outputs={"mode": mode})


class SearchMonitor:
    """Learn reliability by head and forecast context, with one vote per episode."""

    def __init__(self, config, bank):
        self.config = config
        self.control = config.control
        self.operations = False
        self.collecting = False
        self._head_layout = bank.internal_input_layout(
            f"search.{name}.{field}" for name in HEADS
            for field in HeadObservation.__dataclass_fields__ if field != "predictions")
        self.reset()

    def reset(self):
        self.collecting = False
        self.kernel = TransitionKernel(max_episodes=512, max_feedback=512)
        self.layout = self._head_layout
        self.reflection = None
        if self.config.reflection:
            from .search_reflection import SearchReflection
            self.reflection = SearchReflection(self.kernel, incremental=self.config.reflection_incremental,
                                               budget=self.config.reflection_budget)
            self.layout = self.layout.internal_input_layout(self.reflection.nodes())
        for name in HEADS:
            self.kernel.register(FunctionTransition(
                TransitionSpec(f"search.{name}", inputs=("episodes", "min_episodes", "state_gain",
                                                       "action_gain", "total_gain"), outputs=("mode",)),
                _choose_forecast))
        self._history = deque(maxlen=self.config.window)
        self._current = {}
        self._evidence = {}
        self._last = None
        self.settled = 0
        self.planned = 0
        self.controlled = 0
        self.tied = 0
        self._losses = {name: np.zeros(4) for name in HEADS}

    def _choose(self, inputs, name):
        prefix = f"search.{name}."
        features = {key[len(prefix):]: v for key, v in inputs.items() if key.startswith(prefix)}
        features["min_episodes"] = self.config.min_episodes
        # Pure application. Only commit the internal transition after the
        # corresponding external action has actually returned a label.
        op = self.kernel.get(f"search.{name}")
        return op.apply(TransitionState(features)).outputs["mode"]

    def preview(self, world, state, actions, history):
        """Pure query. Candidate comparisons use identical pre-action information."""
        if world.signal_weights is None or world.signal_reference is None:
            return None
        actions = tuple(sorted(map(int, actions)))
        count = len(actions)
        raw = world.predict_signal_batch(
            np.repeat(state.as_array()[None], count, axis=0), np.asarray(actions),
            [history] * count)
        heads = []
        values = {}
        for name, series, prior in zip(HEADS, raw, world.signal_reference):
            avg = float(np.mean(series))
            stats = self._evidence.get((name, avg > prior), (0, 0., 0., 0., 0.))
            head = HeadObservation(tuple(map(float, series)), prior, avg, float(np.ptp(series)), *stats)
            heads.append(head)
            values.update({f"search.{name}.{k}": v for k, v in head.inputs().items()})
        # Input nodes live on a detached view. Do not widen the world state
        # or feed learned value back into the physical transition features.
        if self.reflection is not None:
            values.update(self.reflection.nodes())
        inputs = self.layout.input_values(self.layout.annotate_inputs(state, values))
        modes = tuple(self._choose(inputs, name) for name in HEADS)
        proposal = self.reflection.preview(inputs) if self.reflection is not None else None
        if proposal is not None and self.can_control(world.signal_version):
            modes = proposal.modes
        return SearchObservation(world.signal_version, actions, tuple(heads), modes, proposal=proposal)

    def can_control(self, version):
        if self.reflection is not None:
            return not self.collecting and self.reflection.allowed(version)
        return self.control

    @staticmethod
    def signals(view, world, states, actions, histories, *, root=False):
        """Apply one root decision to every sibling and depth of this search."""
        if view.modes == (OFF, OFF):
            return np.zeros(len(actions)), np.zeros(len(actions))
        if root:
            return tuple(
                np.array([head.predictions[view.actions.index(a)] for a in actions])
                if mode == ACTION else np.full(len(actions), head.mean if mode == STATE else 0.)
                for head, mode in zip(view.heads, view.modes))
        if STATE not in view.modes:
            raw = world.predict_signal_batch(states, actions, histories)
            return tuple(x if mode == ACTION else np.zeros_like(x)
                         for x, mode in zip(raw, view.modes))
        # Recompute the action mean at each simulated predecessor, including
        # inside multi-frame strides, without reading a future observation.
        width = len(view.actions)
        if isinstance(histories, np.ndarray):
            expanded_histories = np.repeat(histories, width, axis=0)
        elif histories is None:
            expanded_histories = None
        else:
            # Python rows can have different lengths or be absent. Keep each
            # row with its predecessor for all actions before moving on.
            expanded_histories = [row for row in histories for _ in range(width)]
        raw = world.predict_signal_batch(
            np.repeat(states, width, axis=0), np.tile(view.actions, len(states)),
            expanded_histories)
        result = []
        for series, mode in zip(raw, view.modes):
            matrix = series.reshape(len(states), width)
            if mode == STATE:
                result.append(matrix.mean(axis=1))
            elif mode == ACTION:
                result.append(matrix[np.arange(len(states)), np.searchsorted(view.actions, actions)])
            else:
                result.append(np.zeros(len(states)))
        return tuple(result)

    def observe(self, episode, step, record, *, close):
        """Commit after a successful external step. Replay and fit never call this."""
        position = (int(episode), int(step))
        if self._last is not None and position <= self._last:
            return False
        if self._last is not None and self._last[0] != episode:
            self._current.clear()
        if self.reflection is not None:
            self.reflection.observe(position, record)
        self._last = position
        self.settled += 1
        self.planned += int(record["planned"])
        self.controlled += int(record["controlled"])
        self.tied += int(record["tied_actions"] > 1)
        for name in HEADS:
            row = record[name]
            key = (name, row["mean"] > row["reference"])
            state_gain, action_gain = row["state_improvement"], row["action_improvement"]
            total = state_gain + action_gain
            sums = self._current.setdefault(key, np.zeros(5))
            sums += (1., state_gain, action_gain, total, row["error"])
            # Only the prediction on the executed action earns this feedback.
            # No reward is attributed to the unexecuted alternatives.
            inputs = {k: v for k, v in row.items() if k in HeadObservation.__dataclass_fields__}
            inputs["min_episodes"] = self.config.min_episodes
            self.kernel.run(f"search.{name}", TransitionState(inputs),
                            metadata=dict(episode=position[0], step=position[1],
                                          action=record["action"], model=record["version"],
                                          planned=record["planned"], controlled=record["controlled"],
                                          tied_actions=record["tied_actions"]))
            # Abstention gets zero incremental predictive credit. Use the
            # historical reference for its loss, not a made-up zero label.
            reference_loss = (row["actual"] - row["reference"])**2
            selected_gain = (0., state_gain, total)[row["mode"]]
            self._losses[name] += (reference_loss, reference_loss - state_gain,
                                   row["error"]**2, reference_loss - selected_gain)
            self.kernel.observe_feedback(
                self.kernel.episodes[-1].episode_id, selected_gain,
                metadata=dict(actual=row["actual"], prediction=row["prediction"], error=row["error"],
                              state_gain=state_gain, action_gain=action_gain, raw_gain=total))
        if close:
            self._history.append({k: x[1:] / x[0] for k, x in self._current.items()})
            self._current.clear()
            self._refresh()
        return True

    def _refresh(self):
        self._evidence.clear()
        for name in HEADS:
            for above in (False, True):
                key = (name, above)
                rows = np.asarray([e[key] for e in self._history if key in e])
                n = len(rows)
                if not n:
                    continue
                lower = rows[:, :3].mean(axis=0)
                if n > 1:
                    lower -= self.config.confidence * rows[:, :3].std(axis=0, ddof=1) / np.sqrt(n)
                self._evidence[key] = (n, *map(float, lower), float(rows[:, 3].mean()))

    def report(self):
        return dict(settled=self.settled, planned=self.planned, episodes=len(self._history),
                    controlled=self.controlled, tied=self.tied,
                    mse={name: dict(zip(("reference", "state", "action", "selected"),
                                        (loss / self.settled).tolist()))
                         for name, loss in self._losses.items()} if self.settled else {},
                    evidence={f"{name}.{'above' if above else 'below_or_equal'}":
                              dict(zip(("episodes", "state_gain", "action_gain", "total_gain", "residual"), values))
                              for (name, above), values in self._evidence.items()})
