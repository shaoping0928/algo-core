"""A bounded decision loop over existing transitions, with a provisional output.

Only the chosen operator runs. Providers must confine writes to the supplied
snapshot. External side effects cannot be undone by cancellation. The host
owns actual I/O and supplies its outcome once, after issue.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

from .provenance import FactRef, OperationRecord
from .runtime_routines import RoutineLibrary
from .sequential_decision import DecisionTrace, SequentialDecisionPolicy
from .transition_kernel import TransitionResult, TransitionState, validate_transition
from .transition_runtime import TransitionSession
from .types import State


@dataclass(frozen=True)
class RuntimeRun:
    state: TransitionState
    output: object
    trace: DecisionTrace
    attention: tuple[dict, ...] = ()


@dataclass(frozen=True)
class RuntimeFeedback:
    """One past observation, accessible only to explicitly enabled providers."""
    inputs: dict
    output: object
    operations: tuple[str, ...]
    cost: float
    utility: float
    observation: object
    fact: FactRef | None = None


@dataclass
class _Staged:
    inputs: dict
    outputs: list
    artifacts: dict
    key: tuple
    path: tuple


def _receipt(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and isfinite(value):
        return float(value)
    if isinstance(value, (tuple, list)):
        return [_receipt(v) for v in value]
    return {"type": type(value).__name__}


def _bound(op, state):
    return all(name in state.values or name in state.artifacts for name in op.spec.inputs)


class DecisionRuntime:
    """Select, execute and re-observe until stop. All learning is opt-in.

    Numeric readings and their presence bits key the policy. Numeric outputs
    are observed on internal nodes even when excluded from the discrete key.
    Only named artifacts survive settlement. With feedback=True, the next
    request can read the previous settled outcome via 'runtime.feedback'.
    Its utility and cost are also available as optional discrete readings.
    """

    def __init__(self, readings, operations, *, budget, output="output", work=None,
                 cost=.05, exploration=.15, seed=0, capacity=4096, window=64,
                 repeatable=(), retain=(), routines=None, feedback=False):
        if (type(budget) is not int or budget < 0 or not isinstance(output, str)
                or not output or output == "runtime.feedback"):
            raise ValueError("expected a nonnegative budget and a named output")
        if any(isinstance(group, str) for group in (readings, repeatable, retain)):
            raise TypeError("expected collections of names")
        self.budget, self.output, self.readings = budget, output, tuple(readings)
        self.repeatable, self.retain = frozenset(repeatable), frozenset(retain)
        if (any(not isinstance(k, str) or not k for k in (*self.readings, *self.retain))
                or "runtime.feedback" in self.retain or type(feedback) is not bool):
            raise ValueError("invalid observation or retention configuration")
        self.operations = {}
        for op in operations:
            name = validate_transition(op).transition_id
            if name in self.operations or name in ("stop", "routine"):
                raise ValueError("duplicate or reserved operation name")
            self.operations[name] = op
        if not self.operations or not self.repeatable.issubset(self.operations):
            raise ValueError("expected known operations")
        if routines is not None and (not isinstance(routines, RoutineLibrary)
                                     or not routines.portable.issubset(self.operations)):
            raise ValueError("expected a routine library over known operations")
        if routines is not None and routines.step:
            raise ValueError("expected a fresh routine library for a new decision stream")
        self.routines = routines
        self.feedback = feedback
        self._previous = None
        self._memory = {}
        self.pending = self._staged = None
        names = (*self.readings, *("present." + k for k in self.readings),
                 "runtime.last", "runtime.success")
        kinds = tuple(self.operations)
        if routines is not None:
            names += ("runtime.routine",)
            kinds = ("routine",) + kinds
        self.policy = SequentialDecisionPolicy(
            names, kinds, cost=cost, exploration=exploration, seed=seed,
            capacity=capacity, window=window, work=work)
        if work and "routine" in work:
            raise ValueError("routine work is the sum of its constituents")
        self.policy.bank.register_internal_inputs(
            ("runtime.initial", "runtime.output", "runtime.spent", "runtime.cost"))
        self._work = {k: (work or {}).get(k, 1) for k in self.operations}

    def _read(self, state):
        values = state.values
        if self.feedback:
            values = dict(values)
            for name in ("utility", "cost"):
                key = "runtime.feedback." + name
                if key in values:
                    raise ValueError("input shadows a runtime feedback reading")
                if self._previous is not None:
                    values[key] = getattr(self._previous, name)
        return (tuple(float(values.get(k, 0)) for k in self.readings)
                + tuple(float(k in values) for k in self.readings))

    def issue(self, state, *, learn=True):
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous request")
        if not isinstance(state, TransitionState) or self.output not in state.values:
            raise ValueError("expected a state with a provisional output")
        if ({"runtime.feedback"} | self._memory.keys()) & (state.artifacts.keys() | state.values.keys()):
            raise ValueError("input shadows a runtime artifact")
        if "runtime.status" in state.metadata:
            raise ValueError("runtime.status is reserved")
        extra = dict(self._memory)
        if self._previous is not None:
            extra["runtime.feedback"] = self._previous
        current = deepcopy(state.with_artifacts(extra))
        initial = current.values[self.output]
        session = TransitionSession(state=current)
        outputs, path, used = [initial], [], set()
        spent, last, success, portable = 0, 0, -1, True
        key = self._read(current) + (self.budget,) + tuple(
            _bound(op, current) for op in self.operations.values())
        routine = self.routines.lookup(key) if self.routines is not None else None
        work = dict(self._work)
        if routine is not None:
            if not _bound(routine, current) or any(
                    self.operations.get(op.spec.transition_id) is not op for op in routine.steps):
                routine = None
            else:
                work["routine"] = sum(work[op.spec.transition_id] for op in routine.steps)

        def observe():
            readings = self._read(current) + (last, success)
            bindings = {k: (op.spec.version,) for k, op in self.operations.items()
                        if (k not in used or k in self.repeatable) and _bound(op, current)}
            if self.routines is not None:
                version = routine.spec.version if routine is not None and not spent else 0
                readings += (version,)
                if version:
                    bindings["routine"] = (version,)
            nodes = {"runtime.spent": spent, "runtime.cost": spent * self.policy.cost}
            for name, value in (("runtime.initial", initial), ("runtime.output", outputs[-1])):
                if isinstance(value, Real) and isfinite(value):
                    nodes[name] = value
            return self.policy.bank.annotate_inputs(State(readings), nodes), bindings

        def execute(action):
            nonlocal current, spent, last, success, portable
            name = action.kind
            steps = routine.steps if name == "routine" else (self.operations[name],)
            # A recalled sequence is a single decision. Expand it here to keep
            # child input checks and feedback metadata, with all-or-none writes.
            tentative = deepcopy(current)
            sources = []
            remaining = self.budget - spent
            previous = self.policy.actions[last] if last else None
            succeeded = bool(success) if last else None
            for child in steps:
                if not _bound(child, tentative):
                    result = TransitionResult(False, tentative, reason="missing input")
                    break
                status = dict(operation=child.spec.transition_id, remaining=remaining,
                              previous=previous, success=succeeded)
                tentative = tentative.with_metadata({"runtime.status": status})
                result = session.run(child, tentative, advance=False)
                sources.append((child.spec.transition_id, child.spec.version))
                if (result.artifact_changes or "observed_gain" in result.metadata
                        or "feedback_context" in result.metadata):
                    portable = False
                    if name == "routine":
                        result = TransitionResult(False, tentative, reason="nonportable child")
                if not result.success:
                    break
                previous, succeeded = child.spec.transition_id, True
                remaining -= work[previous]
                tentative = result.state
                if self.output not in tentative.values:
                    raise ValueError("operation discarded the current output")
            if result.success:
                meta = dict(tentative.metadata)
                meta.pop("runtime.status", None)
                current = tentative.with_metadata(meta, clear=True)
            # A failed operation consumes work but publishes none of its writes.
            spent += work[name]
            success, last = int(result.success), self.policy.actions.index(name)
            used.update(child.spec.transition_id for child in steps)
            path.extend(steps)
            outputs.append(current.values[self.output])
            if not success:
                portable = False
            return (result.success, result.reason, tuple(sources))

        trace = self.policy.run(observe, execute, budget=self.budget, learn=learn,
                                work_override={"routine": work["routine"]} if routine else None)
        run = RuntimeRun(current, outputs[-1], trace)
        if learn:
            try:
                saved = {k: current.artifacts[k] for k in self.retain if k in current.artifacts}
                self._staged = _Staged(deepcopy(state.values) if self.feedback else {},
                                       deepcopy(outputs), deepcopy(saved), key,
                                       tuple(path) if portable else ())
            except Exception:
                self.policy.cancel(trace)
                raise
            self.pending = run
        return run

    def _check(self, run):
        if self.pending is None or run is not self.pending:
            raise ValueError("expected the pending runtime request")

    def cancel(self, run):
        self._check(run)
        self.policy.cancel(run.trace)
        self.pending = self._staged = None

    def _records(self, batch, trace, utility):
        if any(r.ref.lane == "runtime" for r in batch.operations):
            raise ValueError("runtime already recorded for this fact")
        outputs = self._staged.outputs
        bank = getattr(self._staged, "bank", self.policy.bank)
        input_names = {i: name for name, i in bank.input_ids.items()}
        for i, step in enumerate(trace.steps):
            action = step.action
            stop = action.kind == "stop"
            units = 0 if stop else step.remaining - trace.steps[i + 1].remaining
            success, result, sources = step.result or (True, "stop", ())
            ref = batch.fact.op("runtime", i)
            reads = ()
            if self._previous is not None and self._previous.fact is not None:
                origin = self._previous.fact
                feedback_names = {"runtime.feedback.utility", "runtime.feedback.cost"}
                uses_feedback = (feedback_names.intersection(self.readings)
                                 or any(input_names[n] in feedback_names for n, _ in step.inputs)
                                 or any("runtime.feedback" in self.operations[k].spec.inputs
                                        for k, _ in sources if k in self.operations))
                if uses_feedback and origin.stream == ref.fact.stream and origin.index < ref.fact.index:
                    reads = ((origin.index, origin.index + 1),)
            details = dict(readings=dict(zip(self.policy.names, action.readings)), objects=action.objects,
                           inputs={input_names[i]: v for i, v in step.inputs}, remaining=step.remaining,
                           options=[dict(kind=o.kind, objects=o.objects, value=o.value,
                                         support=o.support, rule=getattr(o, "rule", None))
                                    for o in step.options],
                           initial=_receipt(outputs[0]), output_before=_receipt(outputs[i]),
                           output_after=_receipt(outputs[i if stop else i + 1]),
                           result=result, sources=sources)
            if stop:
                details["utility"] = utility
            version = next((v for k, v in sources if k == action.kind), None)
            if action.kind == "call" and sources:
                version = sources[0][1]
            if action.kind == "routine" and action.objects:
                version = action.objects[0]
            yield OperationRecord(
                ref, action.kind, status="executed" if success else "failed", reads=reads,
                parents=(batch.fact.op("runtime", i - 1),) if i else (),
                layout="decision_runtime", target=self.output, reason=step.reason,
                version=version,
                work=units, cost=units * self.policy.cost, details=details)

    def settle(self, run, utility, *, provenance=None, reference_utility=None, observation=None):
        """Use measured output utility before costs. A paired score of the initial
        output, when actually available, permits evidence for reusable paths.
        """
        self._check(run)
        if self.routines is not None and self.routines.step != self.policy.count:
            raise ValueError("routine library belongs to another decision stream")
        utility = float(utility)
        gain = None
        if reference_utility is not None:
            gain = utility - float(reference_utility) - run.trace.cost
            if not isfinite(gain):
                raise ValueError("expected finite paired gain")
        staged = self._staged
        records = tuple(self._records(provenance, run.trace, utility)) if provenance is not None else ()
        if self.feedback:
            previous = RuntimeFeedback(staged.inputs, staged.outputs[-1],
                                       tuple(s.action.kind for s in run.trace.steps),
                                       run.trace.cost, utility, deepcopy(observation),
                                       provenance.fact if provenance is not None else None)
        rows = self.policy.settle(run.trace, utility)
        self._memory = staged.artifacts
        if self.feedback:
            self._previous = previous
        self.pending = self._staged = None
        if self.routines is not None:
            self.routines.observe(self.policy.count, staged.key, staged.path, gain)
        for record in records:
            provenance.add(record)
        return rows
