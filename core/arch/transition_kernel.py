"""Opt-in unified transition kernel for self/content transitions.

The kernel is intentionally task-agnostic and opt-in.  Existing subsystems keep
their default behaviour; this module defines a small state/transition/outcome
protocol that base-layer operations (rules, memory, feature computations) and
meta-layer operations (propose, validate, compose, promote, retire) can share.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Callable, Mapping, Protocol, runtime_checkable


def _string_key_mapping(value, name: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    result = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} keys must be nonempty strings")
        result[key] = item
    return result


def _string_tuple(value, name: str, *, distinct=False) -> tuple[str, ...]:
    items = tuple(value or ())
    if any(not isinstance(item, str) or not item for item in items):
        raise ValueError(f"{name} entries must be nonempty strings")
    if distinct and len(set(items)) != len(items):
        raise ValueError(f"{name} entries must be distinct")
    return items


@dataclass(frozen=True)
class TransitionState:
    """Immutable outer snapshot of values, context, artifacts and metadata."""

    values: Mapping[str, object] = field(default_factory=dict)
    context: object = None
    artifacts: Mapping[str, object] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("values", "artifacts", "metadata"):
            object.__setattr__(
                self, name, _string_key_mapping(getattr(self, name), name),
            )

    def with_values(self, updates=None, *, clear: bool = False):
        base = {} if clear else dict(self.values)
        if updates:
            base.update(_string_key_mapping(updates, "values"))
        return replace(self, values=base)

    def with_context(self, context):
        return replace(self, context=context)

    def with_artifacts(self, updates=None, *, clear: bool = False):
        base = {} if clear else dict(self.artifacts)
        if updates:
            base.update(_string_key_mapping(updates, "artifacts"))
        return replace(self, artifacts=base)

    def with_metadata(self, updates=None, *, clear: bool = False):
        base = {} if clear else dict(self.metadata)
        if updates:
            base.update(_string_key_mapping(updates, "metadata"))
        return replace(self, metadata=base)


@dataclass(frozen=True)
class TransitionSpec:
    transition_id: str
    version: int = 1
    level: int = 0
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    input_kinds: tuple[str, ...] = ()
    output_kinds: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.transition_id, str) or not self.transition_id:
            raise ValueError("transition_id must be a nonempty string")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")
        if type(self.level) is not int or self.level < 0:
            raise ValueError("level must be a nonnegative integer")
        inputs = _string_tuple(self.inputs, "inputs", distinct=True)
        outputs = _string_tuple(self.outputs, "outputs", distinct=True)
        input_kinds = _string_tuple(self.input_kinds, "input_kinds")
        output_kinds = _string_tuple(self.output_kinds, "output_kinds")
        if len(input_kinds) not in (0, len(inputs)):
            raise ValueError("input_kinds must match inputs length")
        if len(output_kinds) not in (0, len(outputs)):
            raise ValueError("output_kinds must match outputs length")
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "input_kinds", input_kinds)
        object.__setattr__(self, "output_kinds", output_kinds)
        object.__setattr__(
            self, "metadata",
            _string_key_mapping(self.metadata, "metadata"),
        )


@dataclass(frozen=True)
class TransitionTrace:
    transition_id: str
    version: int = 1
    success: bool = True
    reason: str = "ok"
    step_id: str | None = None
    failed_step: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.transition_id, str) or not self.transition_id:
            raise ValueError("transition_id must be a nonempty string")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")
        if type(self.success) is not bool:
            raise ValueError("success must be a boolean")
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")
        if (self.step_id is not None
                and (not isinstance(self.step_id, str) or not self.step_id)):
            raise ValueError("step_id must be a nonempty string or None")
        if (self.failed_step is not None
                and (not isinstance(self.failed_step, str)
                     or not self.failed_step)):
            raise ValueError(
                "failed_step must be a nonempty string or None"
            )
        object.__setattr__(
            self, "metadata",
            _string_key_mapping(self.metadata, "metadata"),
        )


@dataclass(frozen=True)
class ArtifactChange:
    key: str
    before: object
    after: object
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("artifact key must be a nonempty string")
        object.__setattr__(
            self, "metadata",
            _string_key_mapping(self.metadata, "metadata"),
        )


@dataclass(frozen=True)
class TransitionResult:
    success: bool
    state: TransitionState
    outputs: Mapping[str, object] = field(default_factory=dict)
    reason: str = "ok"
    confidence: float = 1.0
    failure_kind: str | None = None
    failed_step: str | None = None
    trace: tuple[TransitionTrace, ...] = ()
    artifact_changes: tuple[ArtifactChange, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if type(self.success) is not bool:
            raise ValueError("success must be a boolean")
        if not isinstance(self.state, TransitionState):
            raise TypeError("state must be TransitionState")
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")
        if (isinstance(self.confidence, bool)
                or not isinstance(self.confidence, (int, float))
                or not isfinite(self.confidence)
                or not 0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be in [0, 1]")
        if self.failure_kind is not None and (
            not isinstance(self.failure_kind, str) or not self.failure_kind
        ):
            raise ValueError(
                "failure_kind must be a nonempty string or None"
            )
        if self.failed_step is not None and (
            not isinstance(self.failed_step, str) or not self.failed_step
        ):
            raise ValueError(
                "failed_step must be a nonempty string or None"
            )
        trace = tuple(self.trace)
        if any(not isinstance(item, TransitionTrace) for item in trace):
            raise TypeError("trace must contain TransitionTrace entries")
        changes = tuple(self.artifact_changes)
        if any(not isinstance(item, ArtifactChange) for item in changes):
            raise TypeError(
                "artifact_changes must contain ArtifactChange entries"
            )
        object.__setattr__(
            self, "outputs",
            _string_key_mapping(self.outputs, "outputs"),
        )
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "trace", trace)
        object.__setattr__(self, "artifact_changes", changes)
        object.__setattr__(
            self, "metadata",
            _string_key_mapping(self.metadata, "metadata"),
        )


@runtime_checkable
class TransitionOperator(Protocol):
    spec: TransitionSpec

    def apply(self, state: TransitionState) -> TransitionResult:
        ...


@dataclass(frozen=True)
class FunctionTransition:
    spec: TransitionSpec
    fn: Callable[[TransitionState], TransitionResult]

    def __post_init__(self):
        if not isinstance(self.spec, TransitionSpec):
            raise TypeError("spec must be TransitionSpec")
        if not callable(self.fn):
            raise TypeError("fn must be callable")

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        result = self.fn(state)
        if not isinstance(result, TransitionResult):
            raise TypeError("transition fn must return TransitionResult")
        return result


@dataclass(frozen=True)
class SequenceTransition:
    """Sequential composition whose result is itself a transition atom."""

    spec: TransitionSpec
    steps: tuple[TransitionOperator, ...]

    def __post_init__(self):
        if not isinstance(self.spec, TransitionSpec):
            raise TypeError("spec must be TransitionSpec")
        steps = tuple(self.steps)
        if not steps:
            raise ValueError("sequence transition requires at least one step")
        for step in steps:
            if not isinstance(step, TransitionOperator):
                raise TypeError("steps must satisfy TransitionOperator")
            validate_transition(step)
        object.__setattr__(self, "steps", steps)

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        current = state
        outputs = {}
        trace = []
        changes = []
        confidence = 1.0
        for step in self.steps:
            spec = step.spec
            result = step.apply(current)
            if not isinstance(result, TransitionResult):
                raise TypeError(
                    "transition apply must return TransitionResult"
                )
            confidence = min(confidence, result.confidence)
            if result.trace:
                trace.extend(result.trace)
            else:
                trace.append(TransitionTrace(
                    spec.transition_id,
                    spec.version,
                    result.success,
                    result.reason,
                    failed_step=result.failed_step,
                ))
            outputs.update(result.outputs)
            changes.extend(result.artifact_changes)
            current = result.state
            if not result.success:
                return TransitionResult(
                    False,
                    current,
                    outputs=outputs,
                    reason=result.reason or "step_failed",
                    confidence=confidence,
                    failure_kind=result.failure_kind or "execution",
                    failed_step=(
                        result.failed_step or spec.transition_id
                    ),
                    trace=tuple(trace),
                    artifact_changes=tuple(changes),
                    metadata={
                        "operator": "sequence",
                        "failed_transition": spec.transition_id,
                        "failed_version": spec.version,
                    },
                )
        return TransitionResult(
            True,
            current,
            outputs=outputs,
            reason="ok",
            confidence=confidence,
            trace=tuple(trace),
            artifact_changes=tuple(changes),
            metadata={"operator": "sequence"},
        )


def validate_transition(transition) -> TransitionSpec:
    if not isinstance(transition, TransitionOperator):
        raise TypeError("expected a TransitionOperator")
    spec = transition.spec
    if not isinstance(spec, TransitionSpec):
        raise TypeError("transition.spec must be TransitionSpec")
    return spec


def compose_transitions(
    steps, *, transition_id: str | None = None, version: int = 1,
    metadata: Mapping[str, object] | None = None,
) -> SequenceTransition:
    items = tuple(steps)
    if not items:
        raise ValueError("compose_transitions requires at least one step")
    specs = tuple(validate_transition(step) for step in items)
    if transition_id is None:
        transition_id = "sequence_" + "_".join(
            f"{spec.transition_id}@{spec.version}" for spec in specs
        )
    merged_metadata = {
        "operator": "sequence",
        "sources": tuple(
            (spec.transition_id, spec.version) for spec in specs
        ),
    }
    if metadata:
        merged_metadata.update(_string_key_mapping(metadata, "metadata"))
    spec = TransitionSpec(
        transition_id=transition_id,
        version=version,
        level=max(item.level for item in specs) + 1,
        inputs=specs[0].inputs,
        outputs=specs[-1].outputs,
        input_kinds=specs[0].input_kinds,
        output_kinds=specs[-1].output_kinds,
        metadata=merged_metadata,
    )
    return SequenceTransition(spec, items)


@dataclass(frozen=True)
class TransitionEpisode:
    episode_id: int
    transition_id: str
    version: int
    state_before: TransitionState
    result: TransitionResult
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitionFeedback:
    episode_id: int
    transition_id: str
    version: int
    gain: float
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.gain, bool) or not isinstance(
            self.gain, (int, float),
        ) or not isfinite(self.gain):
            raise ValueError("gain must be finite")
        object.__setattr__(self, "gain", float(self.gain))
        object.__setattr__(
            self, "metadata",
            _string_key_mapping(self.metadata, "metadata"),
        )


@dataclass
class TransitionStats:
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    feedback_count: int = 0
    gain_sum: float = 0.0
    positive: int = 0
    negative: int = 0
    zero: int = 0

    def observe_result(self, success: bool):
        self.attempts += 1
        if success:
            self.successes += 1
        else:
            self.failures += 1

    def observe_feedback(self, gain: float):
        self.feedback_count += 1
        self.gain_sum += float(gain)
        if gain > 0.0:
            self.positive += 1
        elif gain < 0.0:
            self.negative += 1
        else:
            self.zero += 1

    @property
    def mean_gain(self) -> float:
        return (
            self.gain_sum / self.feedback_count
            if self.feedback_count else 0.0
        )

    @property
    def positive_rate(self) -> float:
        decisive = self.positive + self.negative
        return self.positive / decisive if decisive else 0.0


class TransitionKernel:
    """Bounded opt-in registry, execution loop and episode/feedback log."""

    def __init__(
        self, *, max_transitions: int = 256,
        max_episodes: int = 1024, max_feedback: int = 1024,
    ):
        for name, value in (
            ("max_transitions", max_transitions),
            ("max_episodes", max_episodes),
            ("max_feedback", max_feedback),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.max_transitions = max_transitions
        self.max_episodes = max_episodes
        self.max_feedback = max_feedback
        self._transitions: dict[tuple[str, int], TransitionOperator] = {}
        self._specs: dict[tuple[str, int], TransitionSpec] = {}
        self._latest: dict[str, int] = {}
        self._observed: dict[str, int] = {}
        self.episodes: list[TransitionEpisode] = []
        self.feedback: list[TransitionFeedback] = []
        self._stats: dict[tuple[str, int], TransitionStats] = {}
        self._next_episode_id = 1

    def register(self, transition, *, replace: bool = False):
        spec = validate_transition(transition)
        key = (spec.transition_id, spec.version)
        if key in self._transitions and not replace:
            raise ValueError(f"duplicate transition version: {key}")
        if key not in self._transitions and (
            len(self._transitions) >= self.max_transitions
        ):
            raise ValueError("transition registry capacity exceeded")
        self._transitions[key] = transition
        self._specs[key] = spec
        self._latest[spec.transition_id] = max(
            spec.version, self._latest.get(spec.transition_id, 0),
        )
        self._stats.setdefault(key, TransitionStats())
        return transition

    def get(self, transition_id: str, version: int | None = None):
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        version = (
            self._latest.get(transition_id)
            if version is None else version
        )
        key = (transition_id, version)
        if key not in self._transitions:
            raise KeyError(key)
        return self._transitions[key]

    def transitions(self):
        return tuple(
            self._transitions[key] for key in sorted(self._transitions)
        )

    def get_spec(self, transition_id: str, version: int | None = None):
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        version = (
            self._latest.get(transition_id)
            if version is None else version
        )
        key = (transition_id, version if version is not None else self._observed.get(transition_id))
        if key not in self._specs:
            raise KeyError(key)
        return self._specs[key]

    def resolve(self, transition, version: int | None = None):
        if isinstance(transition, str):
            return self.get(transition, version)
        validate_transition(transition)
        if version is not None:
            raise ValueError("version can only be used with transition id")
        return transition

    def compose(
        self, steps, *, transition_id: str | None = None,
        version: int = 1, register: bool = True,
        metadata: Mapping[str, object] | None = None,
    ) -> SequenceTransition:
        resolved = tuple(self.resolve(step) for step in steps)
        composite = compose_transitions(
            resolved, transition_id=transition_id, version=version,
            metadata=metadata,
        )
        if register:
            self.register(composite)
        return composite

    def run(
        self, transition, state: TransitionState, *,
        version: int | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        operator = self.resolve(transition, version)
        spec = validate_transition(operator)
        spec_key = (spec.transition_id, spec.version)
        # Ad hoc versions must never change default registered dispatch.
        # Capture mutable artifacts before apply, not when the log is read.
        before = deepcopy(state)
        episode_metadata = deepcopy(_string_key_mapping(metadata, "metadata"))
        result = operator.apply(state)
        if not isinstance(result, TransitionResult):
            raise TypeError("transition apply must return TransitionResult")
        self._specs.setdefault(spec_key, spec)
        self._observed[spec.transition_id] = max(
            spec.version, self._observed.get(spec.transition_id, 0))
        stats = self._stats.setdefault(spec_key, TransitionStats())
        stats.observe_result(result.success)
        episode = TransitionEpisode(
            episode_id=self._next_episode_id,
            transition_id=spec.transition_id,
            version=spec.version,
            state_before=before,
            result=deepcopy(result),
            metadata=episode_metadata,
        )
        self._next_episode_id += 1
        self.episodes.append(episode)
        if len(self.episodes) > self.max_episodes:
            del self.episodes[:len(self.episodes) - self.max_episodes]
        if result.success and "observed_gain" in result.metadata:
            self.observe_feedback(episode.episode_id, result.metadata["observed_gain"],
                                  metadata=result.metadata.get("feedback_context"))
        return result

    def observe_feedback(
        self, episode_id: int, gain: float, *,
        metadata: Mapping[str, object] | None = None,
    ) -> TransitionFeedback:
        if type(episode_id) is not int or episode_id < 1:
            raise ValueError("episode_id must be a positive integer")
        episode = next(
            (item for item in reversed(self.episodes)
             if item.episode_id == episode_id),
            None,
        )
        if episode is None:
            raise KeyError(episode_id)
        feedback = TransitionFeedback(
            episode_id=episode_id,
            transition_id=episode.transition_id,
            version=episode.version,
            gain=gain,
            metadata=deepcopy(_string_key_mapping(metadata, "metadata")),
        )
        key = (feedback.transition_id, feedback.version)
        stats = self._stats.setdefault(key, TransitionStats())
        stats.observe_feedback(feedback.gain)
        self.feedback.append(feedback)
        if len(self.feedback) > self.max_feedback:
            del self.feedback[:len(self.feedback) - self.max_feedback]
        return feedback

    def stats(self, transition_id: str,
              version: int | None = None) -> TransitionStats:
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        version = (
            self._latest.get(transition_id, self._observed.get(transition_id))
            if version is None else version
        )
        return self._stats.setdefault(
            (transition_id, version), TransitionStats(),
        )
