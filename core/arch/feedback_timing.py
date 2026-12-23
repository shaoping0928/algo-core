"""Learn when a paired outcome is informative about later observations.

Each stopping decision sees only its own prefix. Continue means using the
next issued decision, not the best later answer in hindsight. The common
validation tail is outside every selectable prefix.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from math import isfinite

from .decision_improvement import Decision, DecisionImprover


@dataclass(frozen=True)
class EvaluationConfig:
    mode: str = "shadow"
    ages: tuple[int, ...] = (2, 4, 8, 16)
    followup: int = 8
    background: bool = True

    def __post_init__(self):
        if self.mode not in ("shadow", "live") or type(self.background) is not bool:
            raise ValueError("invalid evaluation mode")
        if (not isinstance(self.ages, tuple) or len(self.ages) < 2
                or any(type(t) is not int or t < 1 for t in self.ages)
                or any(a >= b for a, b in zip(self.ages, self.ages[1:]))
                or type(self.followup) is not int or self.followup < 1):
            raise ValueError("expected increasing positive ages and a separate follow-up")

    @property
    def deadline(self):
        return self.ages[-1] + self.followup


@dataclass(frozen=True)
class Observation:
    age: int
    gain: float
    inputs: tuple
    decision: Decision | None

    @property
    def stop(self):
        return self.decision is None or self.decision.suggested


@dataclass(frozen=True)
class Assessment:
    revision: int
    observations: tuple[Observation, ...] = ()
    selected: int | None = None


def _sign(value):
    return int(value > 0) - int(value < 0)


class FeedbackTiming:
    """One stop/continue policy per opportunity, with a fixed resource limit."""

    def __init__(self, names, config, *, horizon, window, capacity):
        if horizon not in config.ages:
            raise ValueError("the original evaluation must be among the available ages")
        self.config, self.horizon = config, horizon
        self.names = tuple(names) + ("gain",)
        self.policies = {age: DecisionImprover(self.names, window=window, capacity=capacity)
                         for age in config.ages[:-1]}
        self.count = 0

    def start(self):
        return Assessment(self.count)

    def observe(self, assessment, age, gain, readings):
        """Freeze a vote now, including unchosen continuations for later comparison."""
        index = len(assessment.observations)
        if (assessment.revision != self.count or index >= len(self.config.ages)
                or age != self.config.ages[index]):
            raise ValueError("unexpected evaluation age or stale assessment")
        inputs = tuple(map(float, readings)) + (float(gain),)
        if len(inputs) != len(self.names) or not all(map(isfinite, inputs)):
            raise ValueError("invalid evaluation inputs")
        policy = self.policies.get(age)
        decision = policy.decide(inputs, age == self.horizon) if policy else None
        observation = Observation(age, inputs[-1], inputs, decision)
        selected = assessment.selected
        if selected is None and observation.stop:
            selected = age
        return Assessment(self.count, (*assessment.observations, observation), selected)

    def updated(self, assessment, *, elapsed, cumulative_gain):
        """Validate stopping against the frozen continuation on the same unseen tail."""
        observations = assessment.observations
        if (assessment.revision != self.count or elapsed != self.config.deadline
                or tuple(o.age for o in observations) != self.config.ages
                or not isfinite(cumulative_gain)):
            raise ValueError("incomplete or stale evaluation")
        late = cumulative_gain - observations[-1].gain
        if not isfinite(late):
            raise ValueError("invalid follow-up")
        result = copy(self)
        result.count += 1
        result.policies = self.policies.copy()
        continuation = observations[-1]
        ages = {}
        for point in reversed(observations):
            decision = point.decision
            policy = self.policies.get(point.age)
            if (len(point.inputs) != len(self.names) or not all(map(isfinite, point.inputs))
                    or point.inputs[-1] != point.gain
                    or (policy is None) != (decision is None)
                    or (decision is not None and (decision.readings != point.inputs
                                                  or decision.initial != (point.age == self.horizon)))):
                raise ValueError("assessment does not match issued inputs")
            # A zero prefix expresses no preference. A tied tail cannot
            # supply positive or negative evidence for either timing.
            advantage = (_sign(point.gain) - _sign(continuation.gain)) * late
            if decision is not None:
                result.policies[point.age] = policy.updated(decision, advantage)
            ages[point.age] = dict(gain=point.gain, stop=point.stop, advantage=advantage,
                                   rule=decision.rule if decision else None,
                                   inputs=dict(zip(self.names, point.inputs)))
            if point.stop:
                continuation = point
        if continuation.age != assessment.selected:
            raise ValueError("issued evaluation changed during follow-up")
        # Keep units comparable to the initial policy's window. Only the
        # selected prefix supplies credit, never the held-back tail.
        report = dict(ages={age: ages[age] for age in self.config.ages},
                      selected=continuation.age, late=late,
                      baseline=ages[self.horizon]["gain"],
                      credit=continuation.gain * self.horizon / continuation.age)
        return result, report
