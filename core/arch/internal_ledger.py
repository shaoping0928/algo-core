"""Bounded, append-only observations of a learner's internal operations."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from math import isfinite

from .provenance import OperationRecord
from .transition_kernel import TransitionKernel, TransitionResult, TransitionSpec, TransitionState


def operation_record(fact, step, event, phase, parents=()):
    """Project one real decision without running a transition or paying credit again."""
    return OperationRecord(
        fact.op("pointer", event.index), event.action, phase=phase, parents=parents,
        reason=event.reason, work=event.work, cost=event.cost,
        details=dict(step=step, context=event.context, expected=event.expected,
                     scores=event.scores, objects=event.objects, gain=event.gain,
                     prediction_gain=event.prediction_gain))


def credit_records(fact, resolve, control, answer):
    """A delayed payment consumes this answer and cites the original operation."""
    for index, credit in enumerate(control.credits):
        source = resolve(credit.step)
        parents = (answer,) if source is None else (answer, source.op("pointer", credit.index))
        yield OperationRecord(
            fact.op("pointer.credit", index), "credit", phase="feedback", parents=parents,
            details=dict(step=control.clock, source_step=credit.step, source_index=credit.index,
                         source_action=credit.action, source_unavailable=source is None,
                         gain=credit.gain))


@dataclass(frozen=True)
class _Recorded:
    """Publish the outcome of an operation that has already run exactly once."""
    spec: TransitionSpec
    outputs: dict
    reason: str

    def apply(self, state):
        after = TransitionState(self.outputs, context=state.context)
        return TransitionResult(True, after, outputs=self.outputs, reason=self.reason)


_CREDIT = _Recorded(
    TransitionSpec("internal.credit", inputs=("source_step", "source_index")),
    {}, "source_evicted",
)


def _stage(kernel):
    # Kernel.run snapshots each operation. Share those immutable history entries
    # while detaching the ring buffers, registry and mutable per-action counters.
    staged = copy(kernel)
    staged.episodes = kernel.episodes.copy()
    staged.feedback = kernel.feedback.copy()
    staged._transitions = kernel._transitions.copy()
    staged._latest = kernel._latest.copy()
    staged._specs = kernel._specs.copy()
    staged._observed = kernel._observed.copy()
    staged._stats = {key: copy(stats) for key, stats in kernel._stats.items()}
    return staged


class InternalLedger:
    """Append a complete settled step and return its new snapshot.

    Read the kernel as an audit log. The caller owns allocation and deduplication
    of gains. Delayed feedback always carries its source position, even after
    the source operation has left the log.
    """

    # Historical checkpoints only have the per-operation log.
    facts: tuple = ()

    def __init__(self, capacity: int):
        self.kernel = TransitionKernel(max_episodes=capacity, max_feedback=capacity)
        self._step = -1

    def append(self, step: int, events, credits, *, fact=None) -> InternalLedger:
        if type(step) is not int or step <= self._step:
            raise ValueError("ledger steps must be nonnegative and strictly increasing")
        kernel = _stage(self.kernel)
        for index, event in enumerate(events):
            if type(event.index) is not int or event.index != index:
                raise ValueError("expected consecutive operation indices starting at zero")
            if not isinstance(event.action, str) or not event.action or event.action == "credit":
                raise ValueError("invalid operation name")
            if (type(event.work) is not int or event.work < 0
                    or not isfinite(event.cost) or event.cost < 0
                    or not isfinite(event.expected)):
                raise ValueError("invalid operation measurements")
            name = "internal." + event.action
            inputs = dict(expected=event.expected, scores=event.scores)
            outputs = dict(work=event.work, cost=event.cost, objects=event.objects)
            spec = kernel._specs.get((name, 1))
            if spec is None:
                # Ad hoc operators bypass register(). Reserve a slot for credit.
                if len(kernel._specs.keys() | {("internal.credit", 1)}) >= kernel.max_transitions:
                    raise ValueError("internal operation capacity exceeded")
                spec = TransitionSpec(name, inputs=tuple(inputs), outputs=tuple(outputs))
            kernel.run(_Recorded(spec, outputs, event.reason),
                       TransitionState(inputs, context=event.context),
                       metadata=dict(step=step, index=index))
            metadata = dict(kind="immediate", step=step, index=index)
            if fact is not None:
                metadata["phase"] = "forecast" if index < fact.forecast_events else "review"
                if index + 1 == fact.forecast_events:
                    metadata.update(loss=fact.loss, baseline_loss=fact.baseline_loss)
            if getattr(event, "prediction_gain", None) is not None:
                if event.action != "recall" or not isfinite(event.prediction_gain):
                    raise ValueError("invalid factual read gain")
                metadata["prediction_gain"] = event.prediction_gain
            kernel.observe_feedback(kernel.episodes[-1].episode_id, event.gain, metadata=metadata)

        for credit in credits:
            if (type(credit.step) is not int or not 0 <= credit.step < step
                    or type(credit.index) is not int or credit.index < 0):
                raise ValueError("delayed credit must refer to an earlier operation")
            source = dict(source_step=credit.step, source_index=credit.index)
            action = getattr(credit, "action", None)
            if action is not None:
                source["source_action"] = action
            episode = next((row for row in reversed(kernel.episodes)
                            if row.metadata["step"] == credit.step
                            and row.metadata.get("index") == credit.index), None)
            if episode is None:
                kernel.run(_CREDIT, TransitionState(source), metadata=dict(step=step, **source))
                episode = kernel.episodes[-1]
            elif action is not None and episode.transition_id != "internal." + action:
                raise ValueError("delayed credit does not match source action")
            kernel.observe_feedback(episode.episode_id, credit.gain,
                                    metadata=dict(kind="delayed", step=step, **source))

        updated = copy(self)
        updated.kernel = kernel
        if fact is not None:
            updated.facts = (*self.facts, fact)[-kernel.max_episodes:]
        updated._step = step
        return updated
