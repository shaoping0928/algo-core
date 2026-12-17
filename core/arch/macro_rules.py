"""Parameterized macro rules over atomic rules with profile-based recall.

The layer is opt-in and task-agnostic.  Cases and provenance live in the
existing memory tree; rule structure, usage profiles and validation evidence
live in a bounded ``RuleLibrary``.  Macro rules are templates: slots are bound
from the current inputs and atomic operations are replayed on every query.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isclose, isfinite
from typing import Any, Callable, Mapping

import numpy as np

from .fuzzy_pointer import default_loss
from .rationality import (
    CandidateScore,
    ContextProfile,
    ExperienceScore,
    StructuredScore,
    aggregate_profiles,
    profile_affinity,
)


def _values_equal(left, right) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(left), np.asarray(right)))
        except (TypeError, ValueError):
            return False
    try:
        result = left == right
        if isinstance(result, np.ndarray):
            return bool(result.all())
        return bool(result)
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class RuleSlot:
    name: str
    kind: str = "value"
    required: bool = True

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("slot name must be a nonempty string")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("slot kind must be a nonempty string")
        if type(self.required) is not bool:
            raise ValueError("required must be a boolean")


@dataclass(frozen=True)
class RuleBinding:
    values: Mapping[str, object] = field(default_factory=dict)
    sources: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        values = dict(self.values or {})
        sources = dict(self.sources or {})
        for key in values:
            if not isinstance(key, str) or not key:
                raise ValueError("binding names must be nonempty strings")
        for key, value in sources.items():
            if not isinstance(key, str) or not key:
                raise ValueError("binding source names must be nonempty strings")
            if not isinstance(value, str) or not value:
                raise ValueError("binding sources must be nonempty strings")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "sources", sources)

    def get(self, name: str, default=None):
        return self.values.get(name, default)


@dataclass(frozen=True)
class StepResult:
    bindings: RuleBinding = field(default_factory=RuleBinding)
    success: bool = True
    reason: str = ""
    trace: tuple = ()
    confidence: float = 1.0

    def __post_init__(self):
        if not isinstance(self.bindings, RuleBinding):
            object.__setattr__(self, "bindings", RuleBinding(self.bindings))
        if type(self.success) is not bool:
            raise ValueError("success must be a boolean")
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")
        confidence = self.confidence
        if (isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not isfinite(confidence)
                or not 0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", float(confidence))


@dataclass(frozen=True)
class RuleStep:
    step_id: str
    rule_id: str
    inputs: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)
    version: int | None = None

    def __post_init__(self):
        if not isinstance(self.step_id, str) or not self.step_id:
            raise ValueError("step_id must be a nonempty string")
        if not isinstance(self.rule_id, str) or not self.rule_id:
            raise ValueError("rule_id must be a nonempty string")
        for name, mapping in (("inputs", self.inputs), ("outputs", self.outputs)):
            mapping = dict(mapping or {})
            for key, value in mapping.items():
                if not isinstance(key, str) or not key:
                    raise ValueError(f"{name} keys must be nonempty strings")
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{name} values must be nonempty strings")
            object.__setattr__(self, name, mapping)
        if self.version is not None and (
            type(self.version) is not int or self.version < 1
        ):
            raise ValueError("version must be a positive integer or None")


@dataclass(frozen=True)
class AtomicRule:
    rule_id: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    apply: Callable[[RuleBinding, Any], StepResult]
    version: int = 1
    level: int = 0
    profile: RuleProfile | None = None
    metadata: dict = field(default_factory=dict)
    input_kinds: tuple[str, ...] = ()
    output_kinds: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.rule_id, str) or not self.rule_id:
            raise ValueError("rule_id must be a nonempty string")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")
        if type(self.level) is not int or self.level < 0:
            raise ValueError("level must be nonnegative")
        if not callable(self.apply):
            raise TypeError("apply must be callable")
        for name in ("inputs", "outputs"):
            values = tuple(str(item) for item in getattr(self, name))
            if any(not item for item in values):
                raise ValueError(f"{name} must be nonempty strings")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must be distinct")
            object.__setattr__(self, name, values)
        if not self.outputs:
            raise ValueError("atomic rule needs at least one output")
        for names_name, kinds_name in (
            ("inputs", "input_kinds"), ("outputs", "output_kinds"),
        ):
            names = getattr(self, names_name)
            kinds = tuple(str(item) for item in getattr(self, kinds_name))
            if not kinds:
                kinds = tuple("value" for _ in names)
            if len(kinds) != len(names) or any(not item for item in kinds):
                raise ValueError(
                    f"{kinds_name} must match {names_name} and be nonempty"
                )
            object.__setattr__(self, kinds_name, kinds)
        if self.profile is not None and not isinstance(self.profile, RuleProfile):
            raise TypeError("profile must be a RuleProfile or None")
        object.__setattr__(self, "metadata", dict(self.metadata or {}))


@dataclass
class RuleProfile:
    contexts: list[ContextProfile] = field(default_factory=list)
    capacity: int = 32

    def __post_init__(self):
        if type(self.capacity) is not int or self.capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.contexts = list(self.contexts)
        for context in self.contexts:
            if not isinstance(context, ContextProfile):
                raise TypeError("profile contexts must be ContextProfile")
        if len(self.contexts) > self.capacity:
            self.contexts = self.contexts[-self.capacity:]

    def add(self, profile: ContextProfile):
        if not isinstance(profile, ContextProfile):
            raise TypeError("profile must be a ContextProfile")
        if profile in self.contexts:
            self.contexts.remove(profile)
        self.contexts.append(profile)
        if len(self.contexts) > self.capacity:
            self.contexts = self.contexts[-self.capacity:]

    def affinity(self, query: ContextProfile) -> float:
        if not isinstance(query, ContextProfile) or not self.contexts:
            return 0.0
        return max(
            profile_affinity(query, context) for context in self.contexts
        )

    def summary(self) -> ContextProfile | None:
        return aggregate_profiles(self.contexts)


@dataclass
class RuleEvidence:
    tries: int = 0
    hits: int = 0
    misses: int = 0
    zero_gain: int = 0
    gain_sum: float = 0.0
    gain_square_sum: float = 0.0
    applicability_failures: int = 0
    execution_failures: int = 0
    conflicts: int = 0
    last_seen: int = 0

    def observe(self, gain: float):
        if not isfinite(gain):
            raise ValueError("gain must be finite")
        self.tries += 1
        self.hits += int(gain > 0.0)
        self.misses += int(gain < 0.0)
        self.zero_gain += int(gain == 0.0)
        self.gain_sum += float(gain)
        self.gain_square_sum += float(gain) * float(gain)
        self.last_seen = self.tries

    def observe_failure(self, kind: str):
        if kind == "applicability":
            self.applicability_failures += 1
        elif kind == "execution":
            self.execution_failures += 1
        elif kind == "conflict":
            self.conflicts += 1
        else:
            raise ValueError(f"unknown failure kind: {kind!r}")

    @property
    def validated(self) -> int:
        return self.hits + self.misses + self.zero_gain

    @property
    def mean_gain(self) -> float:
        return self.gain_sum / self.validated if self.validated else 0.0

    @property
    def positive_rate(self) -> float:
        decisive = self.hits + self.misses
        return self.hits / decisive if decisive else 0.0

    @property
    def failure_count(self) -> int:
        return (
            self.applicability_failures
            + self.execution_failures
            + self.conflicts
        )


@dataclass(frozen=True)
class MacroStepTrace:
    step_id: str
    rule_id: str
    version: int
    inputs: RuleBinding
    outputs: RuleBinding
    trace: tuple = ()
    success: bool = True
    reason: str = ""
    confidence: float = 1.0


@dataclass(frozen=True)
class MacroRuleResult:
    success: bool
    value: object = None
    bindings: RuleBinding = field(default_factory=RuleBinding)
    trace: tuple[MacroStepTrace, ...] = ()
    used_rules: tuple[tuple[str, int], ...] = ()
    reason: str = ""
    confidence: float = 1.0
    failed_step: str | None = None


@dataclass(frozen=True)
class RuleFailure:
    rule_id: str
    version: int
    reason: str
    kind: str
    failed_step: str | None = None
    query_profile: ContextProfile | None = None
    binding: RuleBinding = field(default_factory=RuleBinding)


@dataclass
class MacroRule:
    rule_id: str
    slots: tuple[RuleSlot, ...]
    steps: tuple[RuleStep, ...]
    outputs: tuple[str, ...]
    level: int = 1
    version: int = 1
    status: str = "candidate"
    condition: Callable[[RuleBinding], bool] | None = None
    profile: RuleProfile = field(default_factory=RuleProfile)
    metadata: dict = field(default_factory=dict)
    output_kinds: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.rule_id, str) or not self.rule_id:
            raise ValueError("rule_id must be a nonempty string")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")
        if type(self.level) is not int or self.level < 1:
            raise ValueError("macro level must be a positive integer")
        if self.status not in ("candidate", "active", "shadow", "retired"):
            raise ValueError("unknown macro rule status")
        if self.condition is not None and not callable(self.condition):
            raise TypeError("condition must be callable or None")
        slots = tuple(self.slots)
        if any(not isinstance(slot, RuleSlot) for slot in slots):
            raise TypeError("slots must be a tuple of RuleSlot")
        if len({slot.name for slot in slots}) != len(slots):
            raise ValueError("macro slot names must be distinct")
        steps = tuple(self.steps)
        if not steps or any(not isinstance(step, RuleStep) for step in steps):
            raise TypeError("steps must be a nonempty tuple of RuleStep")
        if len({step.step_id for step in steps}) != len(steps):
            raise ValueError("macro step ids must be distinct")
        outputs = tuple(str(item) for item in self.outputs)
        if not outputs or any(not item for item in outputs):
            raise ValueError("macro needs at least one nonempty output")
        if len(set(outputs)) != len(outputs):
            raise ValueError("macro outputs must be distinct")
        output_kinds = tuple(str(item) for item in self.output_kinds)
        if not output_kinds:
            output_kinds = tuple("value" for _ in outputs)
        if (len(output_kinds) != len(outputs)
                or any(not item for item in output_kinds)):
            raise ValueError("output_kinds must match outputs and be nonempty")
        if not isinstance(self.profile, RuleProfile):
            raise TypeError("profile must be a RuleProfile")
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "output_kinds", output_kinds)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))


@dataclass(frozen=True)
class RuleMatch:
    rule: MacroRule
    score: CandidateScore
    affinity: float


@dataclass(frozen=True)
class RuleExecution:
    rule: MacroRule
    match: RuleMatch
    result: MacroRuleResult


@dataclass(frozen=True)
class MacroRulePrediction:
    value: object = None
    rule: MacroRule | None = None
    result: MacroRuleResult | None = None
    score: CandidateScore | None = None
    reason: str = "no_rule"
    candidates: tuple[RuleExecution, ...] = ()
    confidence: float = 0.0


@dataclass(frozen=True)
class MacroObservation:
    settled: int = 0
    updated: bool = False
    reason: str = ""


class RuleLibrary:
    """Bounded registry of atomic/macro rules, profiles and evidence."""

    def __init__(
        self,
        *,
        min_confirmations: int = 2,
        max_rules: int = 1024,
    ):
        if type(min_confirmations) is not int or min_confirmations < 1:
            raise ValueError("min_confirmations must be a positive integer")
        if type(max_rules) is not int or max_rules < 1:
            raise ValueError("max_rules must be a positive integer")
        self.min_confirmations = min_confirmations
        self.max_rules = max_rules
        self._atomics: dict[tuple[str, int], AtomicRule] = {}
        self._macros: dict[tuple[str, int], MacroRule] = {}
        self._latest_atomic: dict[str, int] = {}
        self._latest_macro: dict[str, int] = {}
        self.evidence: dict[tuple[str, int], RuleEvidence] = {}
        self._names: set[str] = set()

    def _check_id(self, rule_id: str):
        if not isinstance(rule_id, str) or not rule_id:
            raise ValueError("rule_id must be a nonempty string")
        if len(self.evidence) >= self.max_rules:
            raise ValueError("rule library capacity exceeded")

    def register_atomic(self, rule: AtomicRule):
        if not isinstance(rule, AtomicRule):
            raise TypeError("expected AtomicRule")
        self._check_id(rule.rule_id)
        key = (rule.rule_id, rule.version)
        if key in self._atomics or key in self._macros:
            raise ValueError(f"duplicate rule version: {key}")
        if rule.rule_id in self._latest_macro:
            raise ValueError("atomic and macro rules cannot share an id")
        self._atomics[key] = rule
        self.evidence[key] = RuleEvidence()
        self._names.add(rule.rule_id)
        self._latest_atomic[rule.rule_id] = max(
            rule.version, self._latest_atomic.get(rule.rule_id, 0),
        )
        return rule

    def register_macro(self, rule: MacroRule):
        if not isinstance(rule, MacroRule):
            raise TypeError("expected MacroRule")
        self._check_id(rule.rule_id)
        key = (rule.rule_id, rule.version)
        if key in self._atomics or key in self._macros:
            raise ValueError(f"duplicate rule version: {key}")
        if rule.rule_id in self._latest_atomic:
            raise ValueError("atomic and macro rules cannot share an id")
        # Pin the computation that owns this version's evidence, including
        # implicit dependencies of manually constructed macros.
        rule.steps = tuple(
            replace(step, version=self.get_rule(step.rule_id, step.version).version)
            for step in rule.steps
        )
        self._macros[key] = rule
        self.evidence[key] = RuleEvidence()
        self._names.add(rule.rule_id)
        self._latest_macro[rule.rule_id] = max(
            rule.version, self._latest_macro.get(rule.rule_id, 0),
        )
        return rule

    def get_rule(self, rule_id: str, version: int | None = None):
        if not isinstance(rule_id, str) or not rule_id:
            raise KeyError(rule_id)
        if rule_id in self._latest_atomic:
            if version is None:
                version = self._latest_atomic[rule_id]
            key = (rule_id, version)
            if key in self._atomics:
                return self._atomics[key]
        if rule_id in self._latest_macro:
            if version is None:
                version = self._latest_macro[rule_id]
            key = (rule_id, version)
            if key in self._macros:
                return self._macros[key]
        raise KeyError((rule_id, version))

    def macro_rules(self) -> tuple[MacroRule, ...]:
        return tuple(
            self._macros[key] for key in sorted(self._macros)
        )

    def next_version(self, rule_id: str) -> int:
        if not isinstance(rule_id, str) or not rule_id:
            raise ValueError("rule_id must be a nonempty string")
        versions = [
            version for name, version in (
                *self._atomics.keys(), *self._macros.keys()
            ) if name == rule_id
        ]
        return max(versions, default=0) + 1

    def retire(self, rule_id: str, version: int | None = None):
        rule = self.get_rule(rule_id, version)
        if not isinstance(rule, MacroRule):
            raise TypeError("only macro rules can be retired")
        rule.status = "retired"
        return rule

    def discard_retired(self, rule: MacroRule) -> bool:
        """Reclaim a retired version only when no registered step references it."""
        key = (rule.rule_id, rule.version)
        if self._macros.get(key) is not rule or rule.status != "retired":
            return False
        if any((step.rule_id, step.version) == key
               for parent in self._macros.values() for step in parent.steps):
            return False
        del self._macros[key]
        del self.evidence[key]
        versions = [v for name, v in self._macros if name == rule.rule_id]
        if versions:
            self._latest_macro[rule.rule_id] = max(versions)
        else:
            del self._latest_macro[rule.rule_id]
            self._names.discard(rule.rule_id)
        return True

    def merge_into(
        self, keep: MacroRule, other: MacroRule, *,
        require_equivalent: bool = True,
    ):
        if not isinstance(keep, MacroRule) or not isinstance(other, MacroRule):
            raise TypeError("merge_into expects two MacroRule objects")
        if type(require_equivalent) is not bool:
            raise ValueError("require_equivalent must be a bool")
        if keep.rule_id == other.rule_id and keep.version == other.version:
            raise ValueError("cannot merge a rule with itself")
        keep_key = (keep.rule_id, keep.version)
        other_key = (other.rule_id, other.version)
        if keep_key not in self._macros or other_key not in self._macros:
            raise KeyError("both rules must be registered")
        if keep.status == "retired":
            raise ValueError("cannot merge into a retired rule")
        if other.status == "retired":
            raise ValueError("cannot merge a retired rule")
        if require_equivalent:
            try:
                same = rule_signature(self, keep) == rule_signature(
                    self, other,
                )
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    "cannot verify structural equivalence for merge"
                ) from exc
            if not same:
                raise ValueError("cannot merge structurally different rules")
        target = self.evidence[keep_key]
        source = self.evidence[other_key]
        target.tries += source.tries
        target.hits += source.hits
        target.misses += source.misses
        target.zero_gain += source.zero_gain
        target.gain_sum += source.gain_sum
        target.gain_square_sum += source.gain_square_sum
        target.applicability_failures += source.applicability_failures
        target.execution_failures += source.execution_failures
        target.conflicts += source.conflicts
        target.last_seen = max(target.last_seen, source.last_seen)
        for context in other.profile.contexts:
            keep.profile.add(context)
        other.status = "retired"
        if (
            keep.status == "candidate"
            and target.hits - target.misses >= self.min_confirmations
            and target.gain_sum > 0.0
        ):
            keep.status = "active"
        return keep

    def atomic_rules(self) -> tuple[AtomicRule, ...]:
        return tuple(
            self._atomics[(rule_id, version)]
            for rule_id, version in sorted(self._latest_atomic.items())
        )

    def evidence_for(self, rule_id: str, version: int | None = None):
        rule = self.get_rule(rule_id, version)
        return self.evidence[(rule.rule_id, rule.version)]

    def record_failure(
        self, rule_id: str, version: int, kind: str,
    ):
        rule = self.get_rule(rule_id, version)
        self.evidence[(rule.rule_id, rule.version)].observe_failure(kind)
        return rule

    def record_outcome(
        self, rule_id: str, version: int, gain: float,
    ):
        rule = self.get_rule(rule_id, version)
        if isinstance(rule, MacroRule) and rule.status in ("shadow", "retired"):
            raise ValueError("inactive rule cannot receive outcome credit")
        key = (rule.rule_id, rule.version)
        evidence = self.evidence[key]
        evidence.observe(gain)
        if (isinstance(rule, MacroRule) and rule.status == "candidate"
                and evidence.hits - evidence.misses >= self.min_confirmations
                and evidence.gain_sum > 0.0):
            rule.status = "active"
        return rule

    def rollback_registration(self, rule: MacroRule):
        """Remove a freshly registered macro rule with no observed evidence."""
        if not isinstance(rule, MacroRule):
            raise TypeError("rollback_registration expects MacroRule")
        key = (rule.rule_id, rule.version)
        if key not in self._macros:
            raise KeyError(key)
        if self._macros[key] is not rule:
            raise ValueError("rule object does not match registration")
        evidence = self.evidence.get(key)
        if evidence is not None and any((
            evidence.tries,
            evidence.hits,
            evidence.misses,
            evidence.zero_gain,
            evidence.applicability_failures,
            evidence.execution_failures,
            evidence.conflicts,
        )):
            raise ValueError("cannot rollback a rule with observed evidence")
        del self._macros[key]
        self.evidence.pop(key, None)
        versions = [
            version for name, version in self._macros
            if name == rule.rule_id
        ]
        if versions:
            self._latest_macro[rule.rule_id] = max(versions)
        else:
            self._latest_macro.pop(rule.rule_id, None)
            if rule.rule_id not in self._latest_atomic:
                self._names.discard(rule.rule_id)
        return rule


class MacroRuleExecutor:
    """Expand a macro rule into atomic operations with bounded recursion."""

    def __init__(self, library: RuleLibrary, *, max_depth: int = 8):
        if not isinstance(library, RuleLibrary):
            raise TypeError("library must be a RuleLibrary")
        if type(max_depth) is not int or max_depth < 1:
            raise ValueError("max_depth must be a positive integer")
        self.library = library
        self.max_depth = max_depth

    def execute(
        self, rule: MacroRule | str, inputs: RuleBinding | Mapping[str, object],
        *, context=None,
    ) -> MacroRuleResult:
        if isinstance(rule, str):
            rule = self.library.get_rule(rule)
        if not isinstance(rule, MacroRule):
            raise TypeError("execute expects a MacroRule or macro rule id")
        binding = inputs if isinstance(inputs, RuleBinding) else RuleBinding(inputs)
        return self._execute(
            rule, binding, context, 0,
            frozenset(), (),
        )

    def _fail(
        self, reason, inputs, trace=(), bindings=None,
        failed_step=None,
    ):
        return MacroRuleResult(
            False, None,
            bindings if isinstance(bindings, RuleBinding) else RuleBinding(bindings or {}),
            tuple(trace), (), reason, 0.0, failed_step,
        )

    def _execute(
        self, rule: MacroRule, inputs: RuleBinding, context, depth: int,
        visiting: frozenset, prefix_trace: tuple,
    ) -> MacroRuleResult:
        key = (rule.rule_id, rule.version)
        if depth > self.max_depth:
            return self._fail("depth_exceeded", inputs, prefix_trace)
        if key in visiting:
            return self._fail("cycle", inputs, prefix_trace)
        for slot in rule.slots:
            if slot.required and slot.name not in inputs.values:
                return self._fail(
                    f"missing_binding:{slot.name}", inputs, prefix_trace,
                )
        if rule.condition is not None:
            try:
                allowed = bool(rule.condition(inputs))
            except Exception:
                return self._fail("condition_error", inputs, prefix_trace)
            if not allowed:
                return self._fail("condition_failed", inputs, prefix_trace)
        current = dict(inputs.values)
        sources = dict(inputs.sources)
        trace = list(prefix_trace)
        used = []
        confidence = 1.0
        visiting = visiting | {key}
        for step in rule.steps:
            child = self.library.get_rule(step.rule_id, step.version)
            # Retirement removes a standalone choice. A pinned subroutine
            # remains executable for parents with their own validation.
            if isinstance(child, MacroRule) and child.status == "shadow":
                return self._fail("inactive_dependency", inputs, trace, current,
                                  failed_step=step.step_id)
            child_values = {}
            child_sources = {}
            for child_name, parent_name in step.inputs.items():
                if parent_name not in current:
                    return self._fail(
                        f"missing_input:{step.step_id}:{parent_name}",
                        inputs, trace, current,
                        failed_step=step.step_id,
                    )
                child_values[child_name] = current[parent_name]
                child_sources[child_name] = (
                    sources.get(parent_name, step.step_id)
                )
            child_binding = RuleBinding(child_values, child_sources)
            if isinstance(child, MacroRule):
                child_result = self._execute(
                    child, child_binding, context, depth + 1,
                    visiting, (),
                )
                if not child_result.success:
                    return self._fail(
                        child_result.reason, inputs, trace, current,
                        failed_step=step.step_id,
                    )
                result_values = child_result.bindings.values
                result_trace = child_result.trace
                result_sources = child_result.bindings.sources
                step_confidence = float(child_result.confidence)
                step_used = child_result.used_rules + (
                    (child.rule_id, child.version),
                )
            else:
                try:
                    step_result = child.apply(child_binding, context)
                except Exception as exc:
                    return self._fail(
                        f"atomic_exception:{step.step_id}:"
                        f"{type(exc).__name__}",
                        inputs, trace, current,
                        failed_step=step.step_id,
                    )
                if not isinstance(step_result, StepResult):
                    return self._fail(
                        f"invalid_step_result:{step.step_id}",
                        inputs, trace, current,
                        failed_step=step.step_id,
                    )
                if not step_result.success:
                    return self._fail(
                        step_result.reason or f"atomic_failed:{step.step_id}",
                        inputs, trace, current,
                        failed_step=step.step_id,
                    )
                result_values = step_result.bindings.values
                result_sources = step_result.bindings.sources
                result_trace = step_result.trace
                step_confidence = float(step_result.confidence)
                step_used = ((child.rule_id, child.version),)
            confidence = min(confidence, step_confidence)
            outputs = {}
            output_sources = {}
            for child_name, parent_name in step.outputs.items():
                if child_name not in result_values:
                    return self._fail(
                        f"missing_output:{step.step_id}:{child_name}",
                        inputs, trace, current,
                        failed_step=step.step_id,
                    )
                outputs[parent_name] = result_values[child_name]
                output_sources[parent_name] = result_sources.get(
                    child_name, step.step_id,
                )
            current.update(outputs)
            sources.update(output_sources)
            trace.append(MacroStepTrace(
                step.step_id, child.rule_id, child.version,
                child_binding, RuleBinding(outputs, output_sources),
                tuple(result_trace), True, "", step_confidence,
            ))
            for item in step_used:
                if item not in used:
                    used.append(item)
        values = {}
        for output in rule.outputs:
            if output not in current:
                return self._fail(
                    f"missing_macro_output:{output}",
                    inputs, trace, current,
                )
            values[output] = current[output]
        if len(values) == 1:
            value = next(iter(values.values()))
        else:
            value = tuple(values[name] for name in rule.outputs)
        return MacroRuleResult(
            True, value, RuleBinding(current, sources),
            tuple(trace), tuple(used), "ok", confidence,
        )


class MacroRuleController:
    """Profile-based macro rule recall, execution, arbitration and validation."""

    def __init__(
        self,
        library: RuleLibrary,
        *,
        prior_strength: float = 1.0,
        adoption_threshold: float = 0.5,
        loss=None,
        max_depth: int = 8,
        min_confidence: float = 0.0,
        failure_penalty: float = 0.5,
        max_failures: int = 256,
    ):
        if not isinstance(library, RuleLibrary):
            raise TypeError("library must be a RuleLibrary")
        if (isinstance(prior_strength, bool)
                or not isinstance(prior_strength, (int, float))
                or not isfinite(prior_strength) or prior_strength <= 0):
            raise ValueError("prior_strength must be positive and finite")
        if (isinstance(adoption_threshold, bool)
                or not isinstance(adoption_threshold, (int, float))
                or not isfinite(adoption_threshold)
                or not 0.0 <= adoption_threshold <= 1.0):
            raise ValueError("adoption_threshold must be in [0, 1]")
        if (isinstance(min_confidence, bool)
                or not isinstance(min_confidence, (int, float))
                or not isfinite(min_confidence)
                or not 0.0 <= min_confidence <= 1.0):
            raise ValueError("min_confidence must be in [0, 1]")
        if (isinstance(failure_penalty, bool)
                or not isinstance(failure_penalty, (int, float))
                or not isfinite(failure_penalty)
                or not 0.0 <= failure_penalty <= 1.0):
            raise ValueError("failure_penalty must be in [0, 1]")
        if type(max_failures) is not int or max_failures < 1:
            raise ValueError("max_failures must be a positive integer")
        if loss is not None and not callable(loss):
            raise TypeError("loss must be callable")
        self.library = library
        self.prior_strength = float(prior_strength)
        self.adoption_threshold = float(adoption_threshold)
        self.min_confidence = float(min_confidence)
        self.failure_penalty = float(failure_penalty)
        self.max_failures = max_failures
        self.failures: list[RuleFailure] = []
        self.loss = default_loss if loss is None else loss
        self.executor = MacroRuleExecutor(library, max_depth=max_depth)
        self.pending = None

    def _score(self, rule: MacroRule, affinity: float) -> CandidateScore:
        evidence = self.library.evidence_for(rule.rule_id, rule.version)
        attempts = evidence.validated
        affinity = max(0.0, min(1.0, float(affinity)))
        if attempts:
            confidence = attempts / (attempts + self.prior_strength)
            positive_rate = (
                confidence * evidence.positive_rate
                + (1.0 - confidence) * affinity
            )
            mean_gain = confidence * evidence.mean_gain
        else:
            confidence = 0.0
            positive_rate = affinity
            mean_gain = 0.0
        factor = 1.0 + confidence * (2.0 * positive_rate - 1.0)
        failures = evidence.failure_count
        total_attempts = evidence.tries + failures
        reliability = 1.0 - self.failure_penalty * (
            failures / max(total_attempts, 1)
        )
        total = max(0.0, affinity * factor * reliability)
        structured = StructuredScore(content=affinity, total=affinity)
        experience = ExperienceScore(
            positive_rate=max(0.0, min(1.0, positive_rate)),
            mean_gain=float(mean_gain),
            support=attempts,
            confidence=confidence,
            node_support=0,
        )
        return CandidateScore(structured, experience, float(total))

    def retrieve(
        self, query_profile: ContextProfile, *,
        include_candidates: bool = False, limit: int | None = None,
    ) -> tuple[RuleMatch, ...]:
        if not isinstance(query_profile, ContextProfile):
            raise TypeError("query_profile must be a ContextProfile")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("limit must be a positive integer or None")
        allowed = {"active"}
        if include_candidates:
            allowed.update({"candidate", "shadow"})
        matches = []
        for rule in self.library.macro_rules():
            if rule.status not in allowed:
                continue
            affinity = rule.profile.affinity(query_profile)
            score = self._score(rule, affinity)
            matches.append(RuleMatch(rule, score, affinity))
        matches.sort(
            key=lambda item: (
                item.score.total,
                item.score.experience.mean_gain,
                item.affinity,
            ),
            reverse=True,
        )
        if limit is not None:
            matches = matches[:limit]
        return tuple(matches)

    def predict(
        self,
        query_profile: ContextProfile,
        inputs: RuleBinding | Mapping[str, object],
        *,
        baseline=None,
        learn: bool = False,
        context=None,
    ) -> MacroRulePrediction:
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous prediction first")
        if not isinstance(query_profile, ContextProfile):
            raise TypeError("query_profile must be a ContextProfile")
        binding = inputs if isinstance(inputs, RuleBinding) else RuleBinding(inputs)
        matches = self.retrieve(query_profile, include_candidates=learn)
        executions = []
        for match in matches:
            result = self.executor.execute(
                match.rule, binding, context=context,
            )
            executions.append(RuleExecution(match.rule, match, result))
        successful = [
            item for item in executions
            if item.result.success and item.rule.status != "shadow"
        ]
        if not any(item.rule.status != "shadow" for item in executions):
            prediction = MacroRulePrediction(
                baseline, reason="no_rule", candidates=tuple(executions),
            )
        elif not successful:
            prediction = MacroRulePrediction(
                baseline, reason="execution_failed",
                candidates=tuple(executions),
            )
        else:
            eligible = [
                item for item in successful
                if item.result.confidence >= self.min_confidence
            ]
            if not eligible:
                prediction = MacroRulePrediction(
                    baseline, reason="low_evidence",
                    candidates=tuple(executions),
                )
            else:
                eligible.sort(
                    key=lambda item: (
                        item.match.score.total,
                        item.match.score.experience.mean_gain,
                        item.match.affinity,
                    ),
                    reverse=True,
                )
                best = eligible[0]

                def same_rank(left, right):
                    return (
                        isclose(left.match.score.total,
                                right.match.score.total,
                                rel_tol=1e-9, abs_tol=1e-12)
                        and isclose(left.match.score.experience.mean_gain,
                                    right.match.score.experience.mean_gain,
                                    rel_tol=1e-9, abs_tol=1e-12)
                        and isclose(left.match.affinity,
                                    right.match.affinity,
                                    rel_tol=1e-9, abs_tol=1e-12)
                    )

                tied = [
                    item for item in eligible
                    if item is best or same_rank(item, best)
                ]
                conflict = any(
                    not _values_equal(item.result.value, best.result.value)
                    for item in tied[1:]
                )
                if conflict:
                    parent = None
                    for candidate in tied:
                        used = set(candidate.result.used_rules)
                        if all(
                            (other.rule.rule_id, other.rule.version) in used
                            for other in tied
                            if other is not candidate
                        ):
                            parent = candidate
                            break
                    if parent is not None:
                        best = parent
                        conflict = False
                if not best.match.score.adoptable(self.adoption_threshold):
                    prediction = MacroRulePrediction(
                        baseline, reason="low_confidence",
                        candidates=tuple(executions),
                    )
                elif conflict:
                    prediction = MacroRulePrediction(
                        baseline, reason="conflict",
                        candidates=tuple(executions),
                    )
                else:
                    prediction = MacroRulePrediction(
                        best.result.value,
                        rule=best.rule,
                        result=best.result,
                        score=best.match.score,
                        reason="selected",
                        candidates=tuple(executions),
                        confidence=best.result.confidence,
                    )
        if learn:
            self.pending = (
                query_profile, binding, baseline, prediction,
                tuple(executions),
            )
        return prediction

    def settle(
        self, actual, *, prediction=None,
    ) -> MacroObservation:
        if self.pending is None:
            raise RuntimeError("a factual macro prediction is required first")
        query_profile, binding, baseline, result, executions = self.pending
        if prediction is not None and not _values_equal(
            prediction, result.value,
        ):
            raise ValueError("prediction does not match pending macro forecast")
        baseline_loss = float(self.loss(baseline, actual))
        if not isfinite(baseline_loss):
            raise ValueError("loss must return a finite value")
        gains = []
        for item in executions:
            if not item.result.success:
                gains.append(None)
                continue
            loss_value = float(self.loss(item.result.value, actual))
            if not isfinite(loss_value):
                raise ValueError("loss must return a finite value")
            gains.append(baseline_loss - loss_value)
        self.pending = None
        updated = False
        selected = result.reason == "selected" and result.result is not None
        selected_key = (
            (result.rule.rule_id, result.rule.version)
            if result.rule is not None else None
        )
        selected_child_keys = (
            set(result.result.used_rules) if selected else set()
        )
        credited = set()
        for item, gain in zip(executions, gains):
            if item.rule.status in ("shadow", "retired"):
                continue
            key = (item.rule.rule_id, item.rule.version)
            # A selected parent's used child rules are credited once through
            # the selected path below, not again as independent candidates.
            if key in selected_child_keys and key != selected_key:
                continue
            if gain is None:
                reason = item.result.reason
                kind = (
                    "applicability"
                    if reason.startswith((
                        "condition_", "missing_",
                    )) else "execution"
                )
                if key not in credited:
                    self.library.record_failure(
                        item.rule.rule_id, item.rule.version, kind,
                    )
                    if len(self.failures) >= self.max_failures:
                        del self.failures[0]
                    self.failures.append(RuleFailure(
                        rule_id=item.rule.rule_id,
                        version=item.rule.version,
                        reason=reason,
                        kind=kind,
                        failed_step=item.result.failed_step,
                        query_profile=query_profile,
                        binding=binding,
                    ))
                    credited.add(key)
                continue
            if key in credited:
                continue
            self.library.record_outcome(
                item.rule.rule_id, item.rule.version, gain,
            )
            credited.add(key)
            updated = True
            if gain > 0.0:
                item.rule.profile.add(query_profile)
        # Child credit flows from the actually selected prediction only and
        # each child rule is updated at most once per observed fact.
        if selected:
            selected_gain = None
            for item, gain in zip(executions, gains):
                if selected_key is not None and (
                    item.rule.rule_id, item.rule.version
                ) == selected_key:
                    selected_gain = gain
                    break
            if selected_gain is not None:
                for child_id, child_version in result.result.used_rules:
                    key = (child_id, child_version)
                    if key in credited:
                        continue
                    child = self.library.get_rule(child_id, child_version)
                    if getattr(child, "status", None) in ("shadow", "retired"):
                        continue
                    self.library.record_outcome(
                        child.rule_id, child.version, selected_gain,
                    )
                    credited.add(key)
                    if isinstance(child, MacroRule) and selected_gain > 0.0:
                        child.profile.add(query_profile)
                    updated = True
        if result.reason == "conflict":
            # Record conflict only for the top equal-scoring conflicting group.
            candidates = [
                item for item in executions
                if item.result.success
                and item.rule.status != "shadow"
                and item.result.confidence >= self.min_confidence
                and item.match.score.adoptable(self.adoption_threshold)
            ]
            if candidates:
                candidates.sort(
                    key=lambda item: (
                        item.match.score.total,
                        item.match.score.experience.mean_gain,
                        item.match.affinity,
                    ),
                    reverse=True,
                )
                top = candidates[0]
                conflicted_keys = set()
                for item in candidates:
                    if not (
                        isclose(
                            item.match.score.total,
                            top.match.score.total,
                            rel_tol=1e-9, abs_tol=1e-12,
                        )
                        and isclose(
                            item.match.score.experience.mean_gain,
                            top.match.score.experience.mean_gain,
                            rel_tol=1e-9, abs_tol=1e-12,
                        )
                        and isclose(
                            item.match.affinity, top.match.affinity,
                            rel_tol=1e-9, abs_tol=1e-12,
                        )
                    ):
                        continue
                    key = (item.rule.rule_id, item.rule.version)
                    if key in conflicted_keys:
                        continue
                    conflicted_keys.add(key)
                    self.library.record_failure(
                        item.rule.rule_id, item.rule.version, "conflict",
                    )
        return MacroObservation(
            settled=sum(gain is not None and item.rule.status != "shadow"
                        for item, gain in zip(executions, gains)),
            updated=updated,
            reason="settled" if gains else "no_rule",
        )

    def observe_result(self, actual, *, prediction=None):
        return self.settle(actual, prediction=prediction)


def rule_interface(rule):
    """Return ``(inputs, input_kinds, outputs, output_kinds)`` for a rule."""
    if isinstance(rule, AtomicRule):
        return rule.inputs, rule.input_kinds, rule.outputs, rule.output_kinds
    if isinstance(rule, MacroRule):
        return (
            tuple(slot.name for slot in rule.slots),
            tuple(slot.kind for slot in rule.slots),
            rule.outputs,
            rule.output_kinds,
        )
    raise TypeError("expected AtomicRule or MacroRule")


def _condition_signature(condition):
    if condition is None:
        return None
    explicit = getattr(condition, "__rule_condition_signature__", None)
    if explicit is not None:
        return ("explicit", explicit)
    return ("callable", id(condition))


def _set_condition_signature(condition, signature):
    try:
        setattr(condition, "__rule_condition_signature__", signature)
    except (AttributeError, TypeError):
        pass
    return condition


def rule_signature(library: RuleLibrary, rule: MacroRule):
    """Stable structural signature for macro-rule equivalence checks."""
    if not isinstance(library, RuleLibrary):
        raise TypeError("library must be RuleLibrary")
    if not isinstance(rule, MacroRule):
        raise TypeError("rule must be MacroRule")
    steps = []
    for step in rule.steps:
        child = library.get_rule(step.rule_id, step.version)
        steps.append((
            step.rule_id,
            child.version,
            tuple(sorted(step.inputs.items())),
            tuple(sorted(step.outputs.items())),
        ))
    return (
        tuple((slot.name, slot.kind, slot.required) for slot in rule.slots),
        tuple(steps),
        rule.outputs,
        rule.output_kinds,
        _condition_signature(rule.condition),
    )


def _and_condition(first, second):
    conditions = [item for item in (first, second) if item is not None]
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]

    def combined(binding):
        return all(bool(condition(binding)) for condition in conditions)

    return _set_condition_signature(
        combined,
        ("and", tuple(_condition_signature(item) for item in conditions)),
    )


def _split_condition(base, predicate):
    def accepted(binding):
        if base is not None and not bool(base(binding)):
            return False
        return bool(predicate(binding))

    def rejected(binding):
        if base is not None and not bool(base(binding)):
            return False
        return not bool(predicate(binding))

    base_signature = _condition_signature(base)
    predicate_signature = _condition_signature(predicate)
    _set_condition_signature(
        accepted, ("split_true", base_signature, predicate_signature),
    )
    _set_condition_signature(
        rejected, ("split_false", base_signature, predicate_signature),
    )
    return accepted, rejected


class MacroRuleProposer:
    """Bounded structural proposal operators over a ``RuleLibrary``.

    Every operator produces a fresh ``candidate`` rule (or returns an already
    existing structurally equivalent non-retired rule).  Proposals never copy
    validation evidence: a candidate only becomes ``active`` after independent
    future-outcome verification through ``MacroRuleController.settle``.
    """

    def __init__(
        self, library: RuleLibrary, *,
        max_proposals: int = 256, max_steps: int = 16,
    ):
        if not isinstance(library, RuleLibrary):
            raise TypeError("library must be a RuleLibrary")
        if type(max_proposals) is not int or max_proposals < 1:
            raise ValueError("max_proposals must be a positive integer")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.library = library
        self.max_proposals = max_proposals
        self.max_steps = max_steps
        self.proposals: list[MacroRule] = []

    def _resolve_rule(self, rule):
        if isinstance(rule, str):
            return self.library.get_rule(rule)
        if isinstance(rule, (AtomicRule, MacroRule)):
            return rule
        raise TypeError("expected rule or rule id")

    def _resolve_macro(self, rule):
        resolved = self._resolve_rule(rule)
        if not isinstance(resolved, MacroRule):
            raise TypeError("expected MacroRule")
        return resolved

    def _signature(self, rule: MacroRule):
        return rule_signature(self.library, rule)

    def _find_equivalent(self, rule: MacroRule):
        signature = self._signature(rule)
        for existing in self.library.macro_rules():
            if existing.status == "retired":
                continue
            try:
                if self._signature(existing) == signature:
                    return existing
            except (KeyError, TypeError):
                continue
        return None

    def propose(self, rule: MacroRule):
        """Register a generated computation with fresh, unverified evidence."""
        if rule.status != "candidate":
            raise ValueError("generated rules must start as candidates")
        return self._propose(rule)

    def _propose(self, rule: MacroRule):
        if not isinstance(rule, MacroRule):
            raise TypeError("expected MacroRule")
        if len(rule.steps) > self.max_steps:
            raise ValueError("macro rule exceeds max_steps")
        existing = self._find_equivalent(rule)
        if existing is not None:
            for context in rule.profile.contexts:
                existing.profile.add(context)
            return existing
        if len(self.proposals) >= self.max_proposals:
            raise RuntimeError("proposal budget exceeded")
        self.library.register_macro(rule)
        self.proposals.append(rule)
        return rule

    @staticmethod
    def _profile_items(value):
        if value is None:
            return []
        if isinstance(value, ContextProfile):
            return [value]
        if isinstance(value, RuleProfile):
            return list(value.contexts)
        try:
            items = list(value)
        except TypeError as exc:
            raise TypeError(
                "profile must be a ContextProfile, RuleProfile or iterable"
            ) from exc
        for item in items:
            if not isinstance(item, ContextProfile):
                raise TypeError("profile entries must be ContextProfile")
        return items

    def _make_profile(self, parents=(), *, profile=None, contexts=None):
        items = []
        for parent in parents:
            parent_profile = getattr(parent, "profile", None)
            if isinstance(parent_profile, RuleProfile):
                items.extend(parent_profile.contexts)
            elif isinstance(parent_profile, ContextProfile):
                items.append(parent_profile)
        items.extend(self._profile_items(profile))
        items.extend(self._profile_items(contexts))
        unique = []
        for context in items:
            if context not in unique:
                unique.append(context)
        return RuleProfile(unique, capacity=max(32, len(unique)))

    def _next_version(self, rule_id: str) -> int:
        return self.library.next_version(rule_id)

    @staticmethod
    def _auto_connect(outputs, output_kinds, inputs, input_kinds):
        connect = {}
        used_outputs = set()
        used_inputs = set()
        for index, name in enumerate(inputs):
            if index in used_inputs or name not in outputs:
                continue
            out_index = outputs.index(name)
            if out_index in used_outputs:
                continue
            if output_kinds[out_index] != input_kinds[index]:
                continue
            connect[name] = name
            used_outputs.add(out_index)
            used_inputs.add(index)
        while True:
            pairs = []
            for in_index, (in_name, in_kind) in enumerate(
                zip(inputs, input_kinds)
            ):
                if in_index in used_inputs:
                    continue
                matching_outputs = [
                    out_index for out_index, (out_name, out_kind) in enumerate(
                        zip(outputs, output_kinds)
                    )
                    if out_index not in used_outputs and out_kind == in_kind
                ]
                if len(matching_outputs) == 1:
                    out_index = matching_outputs[0]
                    matching_inputs = [
                        other_index for other_index, (
                            other_name, other_kind,
                        ) in enumerate(zip(inputs, input_kinds))
                        if other_index not in used_inputs
                        and other_kind == output_kinds[out_index]
                    ]
                    if len(matching_inputs) == 1:
                        pairs.append((in_index, out_index))
            if not pairs:
                break
            changed = False
            for in_index, out_index in pairs:
                if in_index in used_inputs or out_index in used_outputs:
                    continue
                in_name = inputs[in_index]
                if in_name in connect:
                    continue
                connect[in_name] = outputs[out_index]
                used_inputs.add(in_index)
                used_outputs.add(out_index)
                changed = True
            if not changed:
                break
        return connect

    def chain(
        self, first, second, *, connect=None,
        rule_id: str | None = None, profile=None, contexts=None,
    ):
        """Compose ``first`` and ``second`` when an output can feed an input."""
        first = self._resolve_rule(first)
        second = self._resolve_rule(second)
        f_in, f_in_kinds, f_out, f_out_kinds = rule_interface(first)
        s_in, s_in_kinds, s_out, s_out_kinds = rule_interface(second)
        if connect is None:
            connect = self._auto_connect(
                f_out, f_out_kinds, s_in, s_in_kinds,
            )
        else:
            if not isinstance(connect, Mapping):
                raise TypeError("connect must be a mapping")
            connect = dict(connect)
            output_kind_by_name = dict(zip(f_out, f_out_kinds))
            input_kind_by_name = dict(zip(s_in, s_in_kinds))
            for child_input, parent_output in connect.items():
                if child_input not in input_kind_by_name:
                    raise ValueError(f"unknown second input: {child_input!r}")
                if parent_output not in output_kind_by_name:
                    raise ValueError(f"unknown first output: {parent_output!r}")
                if (
                    output_kind_by_name[parent_output]
                    != input_kind_by_name[child_input]
                ):
                    raise ValueError(
                        "connect kind mismatch: "
                        f"{parent_output!r} -> {child_input!r}"
                    )
        if not connect:
            raise ValueError("no compatible output/input pair to chain")

        used_names = set()
        slots = []
        slot_vars = {}

        def add_slot(base_name, kind, required=True):
            name = base_name
            suffix = 2
            while name in used_names:
                name = f"{base_name}_{suffix}"
                suffix += 1
            used_names.add(name)
            slots.append(RuleSlot(name, kind=kind, required=required))
            return name

        def input_required(rule, name):
            if isinstance(rule, MacroRule):
                for slot in rule.slots:
                    if slot.name == name:
                        return slot.required
            return True

        first_input_vars = {}
        for name, kind in zip(f_in, f_in_kinds):
            first_input_vars[name] = add_slot(
                name, kind, input_required(first, name),
            )
        second_input_vars = {}
        for name, kind in zip(s_in, s_in_kinds):
            if name in connect:
                continue
            base_name = (
                name if name not in used_names
                else f"{second.rule_id}_{name}"
            )
            second_input_vars[name] = add_slot(
                base_name, kind, input_required(second, name),
            )

        first_step_id = "s1"
        first_output_vars = {
            name: f"{first_step_id}.{name}" for name in f_out
        }
        first_inputs = {
            name: first_input_vars[name] for name in f_in
        }
        first_outputs = {
            name: first_output_vars[name] for name in f_out
        }
        second_inputs = {}
        for name in s_in:
            if name in connect:
                second_inputs[name] = first_output_vars[connect[name]]
            else:
                second_inputs[name] = second_input_vars[name]
        second_outputs = {name: name for name in s_out}
        rule_id = rule_id or f"chain_{first.rule_id}_{second.rule_id}"
        candidate = MacroRule(
            rule_id,
            slots=tuple(slots),
            steps=(
                RuleStep(
                    first_step_id, first.rule_id,
                    first_inputs, first_outputs, version=first.version,
                ),
                RuleStep(
                    "s2", second.rule_id,
                    second_inputs, second_outputs, version=second.version,
                ),
            ),
            outputs=s_out,
            output_kinds=s_out_kinds,
            level=max(first.level, second.level) + 1,
            version=self._next_version(rule_id),
            status="candidate",
            profile=self._make_profile(
                (first, second), profile=profile, contexts=contexts,
            ),
            metadata={
                "operator": "chain",
                "sources": ((first.rule_id, first.version),
                            (second.rule_id, second.version)),
                "connect": dict(connect),
            },
        )
        return self._propose(candidate)

    def reuse(
        self, rule, start: int = 0, stop: int | None = None, *,
        outputs=None, rule_id: str | None = None,
        profile=None, contexts=None,
    ):
        """Extract a contiguous subchain of a macro rule as a new candidate."""
        rule = self._resolve_macro(rule)
        if type(start) is not int or start < 0:
            raise ValueError("start must be a nonnegative integer")
        if stop is None:
            stop = len(rule.steps)
        if (type(stop) is not int or stop <= start
                or stop > len(rule.steps)):
            raise ValueError("invalid step range")
        if start == 0 and stop == len(rule.steps):
            return rule
        selected = rule.steps[start:stop]
        macro_slots = {slot.name: slot for slot in rule.slots}
        produced_inside = set()
        producer_before = {}
        for step in rule.steps[:start]:
            child = self.library.get_rule(step.rule_id, step.version)
            _, _, child_outs, child_kinds = rule_interface(child)
            for child_out, parent_var in step.outputs.items():
                producer_before[parent_var] = child_kinds[
                    child_outs.index(child_out)
                ]
        external = {}
        external_required = {}
        external_order = []
        internal_producers = {}
        for step in selected:
            child = self.library.get_rule(step.rule_id, step.version)
            _, _, child_outs, child_kinds = rule_interface(child)
            for parent_var in step.inputs.values():
                if parent_var in produced_inside or parent_var in external:
                    continue
                if parent_var in macro_slots:
                    kind = macro_slots[parent_var].kind
                    required = macro_slots[parent_var].required
                elif parent_var in producer_before:
                    kind = producer_before[parent_var]
                    required = True
                else:
                    kind = "value"
                    required = True
                external[parent_var] = kind
                external_required[parent_var] = required
                external_order.append(parent_var)
            for child_out, parent_var in step.outputs.items():
                kind = child_kinds[child_outs.index(child_out)]
                produced_inside.add(parent_var)
                internal_producers[parent_var] = kind
        if outputs is None:
            out_names = []
            for parent_var in selected[-1].outputs.values():
                if parent_var not in out_names:
                    out_names.append(parent_var)
            out_names = tuple(out_names)
        else:
            if isinstance(outputs, str):
                outputs = (outputs,)
            out_names = tuple(outputs)
            if not out_names or any(
                not isinstance(name, str) or not name for name in out_names
            ):
                raise ValueError("outputs must be nonempty strings")
            if len(set(out_names)) != len(out_names):
                raise ValueError("outputs must be distinct")
            for name in out_names:
                if name not in produced_inside:
                    raise ValueError(f"output not produced in subchain: {name!r}")
        if not out_names:
            raise ValueError("subchain needs at least one output")
        output_kinds = tuple(internal_producers[name] for name in out_names)
        slots = tuple(
            RuleSlot(name, kind=external[name], required=external_required[name])
            for name in external_order
        )
        child_levels = [
            self.library.get_rule(step.rule_id, step.version).level
            for step in selected
        ]
        rule_id = rule_id or f"{rule.rule_id}_sub{start}_{stop}"
        candidate = MacroRule(
            rule_id,
            slots=slots,
            steps=selected,
            outputs=out_names,
            output_kinds=output_kinds,
            level=max(child_levels) + 1,
            version=self._next_version(rule_id),
            status="candidate",
            profile=self._make_profile(
                (rule,), profile=profile, contexts=contexts,
            ),
            metadata={
                "operator": "reuse",
                "source": (rule.rule_id, rule.version),
                "range": (start, stop),
            },
        )
        return self._propose(candidate)

    def specialize(
        self, rule, condition, *, rule_id: str | None = None,
        profile=None, contexts=None,
    ):
        """Create a new candidate version with an additional guard."""
        rule = self._resolve_macro(rule)
        if not callable(condition):
            raise TypeError("condition must be callable")
        rule_id = rule_id or rule.rule_id
        candidate = MacroRule(
            rule_id,
            slots=rule.slots,
            steps=rule.steps,
            outputs=rule.outputs,
            output_kinds=rule.output_kinds,
            level=rule.level,
            version=self._next_version(rule_id),
            status="candidate",
            condition=_and_condition(rule.condition, condition),
            profile=self._make_profile(
                (rule,), profile=profile, contexts=contexts,
            ),
            metadata={
                "operator": "specialize",
                "parent": (rule.rule_id, rule.version),
            },
        )
        return self._propose(candidate)

    def generalize(
        self, rule, *, rule_id: str | None = None,
        profile=None, contexts=None,
    ):
        """Create a new candidate version without the parent condition."""
        rule = self._resolve_macro(rule)
        extra = self._profile_items(profile) + self._profile_items(contexts)
        if rule.condition is None and not extra:
            raise ValueError("rule has no condition or extra contexts to generalize")
        rule_id = rule_id or rule.rule_id
        candidate = MacroRule(
            rule_id,
            slots=rule.slots,
            steps=rule.steps,
            outputs=rule.outputs,
            output_kinds=rule.output_kinds,
            level=rule.level,
            version=self._next_version(rule_id),
            status="candidate",
            condition=None,
            profile=self._make_profile(
                (rule,), profile=profile, contexts=contexts,
            ),
            metadata={
                "operator": "generalize",
                "parent": (rule.rule_id, rule.version),
            },
        )
        return self._propose(candidate)

    def split(
        self, rule, predicate, *, true_id: str | None = None,
        false_id: str | None = None, profile=None, contexts=None,
    ):
        """Split a macro rule into two guarded candidate branches."""
        rule = self._resolve_macro(rule)
        if not callable(predicate):
            raise TypeError("predicate must be callable")
        true_id = true_id or f"{rule.rule_id}_true"
        false_id = false_id or f"{rule.rule_id}_false"
        if true_id == false_id:
            raise ValueError("split branch ids must be distinct")
        accepted, rejected = _split_condition(rule.condition, predicate)
        rules = []
        created = []
        try:
            for rule_id, condition, branch in (
                (true_id, accepted, "true"),
                (false_id, rejected, "false"),
            ):
                candidate = MacroRule(
                    rule_id,
                    slots=rule.slots,
                    steps=rule.steps,
                    outputs=rule.outputs,
                    output_kinds=rule.output_kinds,
                    level=rule.level,
                    version=self._next_version(rule_id),
                    status="candidate",
                    condition=condition,
                    profile=self._make_profile(
                        (rule,), profile=profile, contexts=contexts,
                    ),
                    metadata={
                        "operator": "split",
                        "parent": (rule.rule_id, rule.version),
                        "branch": branch,
                    },
                )
                before = len(self.proposals)
                proposal = self._propose(candidate)
                rules.append(proposal)
                if len(self.proposals) > before:
                    created.append(proposal)
        except Exception:
            for proposal in created:
                try:
                    self.library.rollback_registration(proposal)
                except (KeyError, ValueError, TypeError):
                    proposal.status = "retired"
            created_ids = {id(item) for item in created}
            self.proposals = [
                item for item in self.proposals
                if id(item) not in created_ids
            ]
            raise
        return tuple(rules)

    def substitute(
        self, rule, step_id: str, replacement, *,
        inputs=None, outputs=None, rule_id: str | None = None,
        profile=None, contexts=None,
    ):
        """Replace one step with a compatible atomic or macro rule."""
        rule = self._resolve_macro(rule)
        if not isinstance(step_id, str) or not step_id:
            raise ValueError("step_id must be a nonempty string")
        replacement = self._resolve_rule(replacement)
        index = None
        for position, step in enumerate(rule.steps):
            if step.step_id == step_id:
                index = position
                break
        if index is None:
            raise KeyError(step_id)
        step = rule.steps[index]
        old_child = self.library.get_rule(step.rule_id, step.version)
        old_in, old_in_kinds, old_out, old_out_kinds = rule_interface(old_child)
        rep_in, rep_in_kinds, rep_out, rep_out_kinds = rule_interface(replacement)
        if inputs is not None:
            new_inputs = dict(inputs)
            if set(new_inputs) != set(rep_in):
                raise ValueError("inputs must cover exactly replacement inputs")
            if any(
                not isinstance(name, str) or not name
                for name in new_inputs.values()
            ):
                raise ValueError("input bindings must be nonempty strings")
        else:
            available = []
            for child_in, child_kind in zip(old_in, old_in_kinds):
                if child_in in step.inputs:
                    available.append((child_in, child_kind, step.inputs[child_in]))
            new_inputs = {}
            used = set()
            for rep_name, rep_kind in zip(rep_in, rep_in_kinds):
                matched = None
                if rep_name in step.inputs and rep_name in old_in:
                    matched = next(
                        item for item in available if item[0] == rep_name
                    )
                else:
                    for item in available:
                        if item[0] not in used and item[1] == rep_kind:
                            matched = item
                            break
                if matched is None:
                    raise ValueError(
                        f"replacement input incompatible: {rep_name!r}"
                    )
                used.add(matched[0])
                new_inputs[rep_name] = matched[2]
        if outputs is not None:
            new_outputs = dict(outputs)
            for rep_name in new_outputs:
                if rep_name not in rep_out:
                    raise ValueError(f"unknown replacement output: {rep_name!r}")
            if any(
                not isinstance(name, str) or not name
                for name in new_outputs.values()
            ):
                raise ValueError("output bindings must be nonempty strings")
            if not set(step.outputs.values()) <= set(new_outputs.values()):
                raise ValueError("replacement outputs do not cover existing outputs")
        else:
            old_entries = [
                (old_name, old_kind, step.outputs[old_name])
                for old_name, old_kind in zip(old_out, old_out_kinds)
                if old_name in step.outputs
            ]
            new_outputs = {}
            used = set()
            for rep_name, rep_kind in zip(rep_out, rep_out_kinds):
                matched = None
                if rep_name in step.outputs and rep_name in old_out:
                    matched = next(
                        item for item in old_entries if item[0] == rep_name
                    )
                else:
                    for item in old_entries:
                        if item[0] not in used and item[1] == rep_kind:
                            matched = item
                            break
                if matched is not None:
                    used.add(matched[0])
                    new_outputs[rep_name] = matched[2]
            if not set(step.outputs.values()) <= set(new_outputs.values()):
                raise ValueError("replacement outputs do not cover existing outputs")
            if not new_outputs:
                raise ValueError("replacement has no compatible outputs")
        new_step = RuleStep(
            step.step_id, replacement.rule_id,
            new_inputs, new_outputs, version=replacement.version,
        )
        steps = list(rule.steps)
        steps[index] = new_step
        rule_id = rule_id or rule.rule_id
        candidate = MacroRule(
            rule_id,
            slots=rule.slots,
            steps=tuple(steps),
            outputs=rule.outputs,
            output_kinds=rule.output_kinds,
            level=max(rule.level, replacement.level + 1),
            version=self._next_version(rule_id),
            status="candidate",
            condition=rule.condition,
            profile=self._make_profile(
                (rule,), profile=profile, contexts=contexts,
            ),
            metadata={
                "operator": "substitute",
                "parent": (rule.rule_id, rule.version),
                "step_id": step.step_id,
                "from": (old_child.rule_id, old_child.version),
                "to": (replacement.rule_id, replacement.version),
            },
        )
        return self._propose(candidate)

    def merge(self, keep, other, *, require_equivalent: bool = True):
        """Merge ``other``'s evidence/profile into ``keep`` and retire it."""
        keep = self._resolve_macro(keep)
        other = self._resolve_macro(other)
        if require_equivalent:
            if self._signature(keep) != self._signature(other):
                raise ValueError("cannot merge structurally different rules")
        if other.status == "retired":
            raise ValueError("cannot merge a retired rule")
        return self.library.merge_into(
            keep, other, require_equivalent=require_equivalent,
        )

    def merge_duplicates(self, *, require_equivalent: bool = True):
        """Merge groups of equivalent non-retired macro rules."""
        groups = {}
        for rule in self.library.macro_rules():
            if rule.status == "retired":
                continue
            try:
                signature = self._signature(rule)
            except (KeyError, TypeError):
                continue
            groups.setdefault(signature, []).append(rule)
        merged = []
        for group in groups.values():
            if len(group) < 2:
                continue
            group.sort(
                key=lambda item: (
                    item.status == "active",
                    self.library.evidence_for(
                        item.rule_id, item.version,
                    ).validated,
                ),
                reverse=True,
            )
            keep = group[0]
            for other in group[1:]:
                if other.status == "retired":
                    continue
                self.merge(keep, other, require_equivalent=require_equivalent)
            merged.append(keep)
        return tuple(merged)

    def propose_from_failures(
        self, controller, *, replacements=None, limit: int | None = None,
    ):
        """Propose substitutions for recorded macro step failures.

        ``controller.failures`` must come from ``MacroRuleController.settle``.
        Each record with a concrete ``failed_step`` is matched against a
        bounded set of replacement rules and converted through ``substitute``.
        Returned proposals remain candidates until independent verification.
        """
        if not hasattr(controller, "failures"):
            raise TypeError("controller must expose a failures log")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("limit must be a positive integer")
        if replacements is None:
            pool = list(self.library.atomic_rules()) + [
                rule for rule in self.library.macro_rules()
                if rule.status not in ("retired",)
            ]
        else:
            pool = [self._resolve_rule(item) for item in replacements]
        proposals = []
        seen = set()
        for failure in tuple(controller.failures):
            if failure.failed_step is None:
                continue
            try:
                rule = self.library.get_rule(
                    failure.rule_id, failure.version,
                )
            except KeyError:
                continue
            if not isinstance(rule, MacroRule) or rule.status == "retired":
                continue
            step = next(
                (item for item in rule.steps
                 if item.step_id == failure.failed_step),
                None,
            )
            if step is None:
                continue
            old_child = self.library.get_rule(step.rule_id, step.version)
            old_key = (old_child.rule_id, old_child.version)
            for replacement in pool:
                key = (replacement.rule_id, replacement.version)
                if key == old_key:
                    continue
                signature = (
                    failure.rule_id, failure.version,
                    failure.failed_step, key,
                )
                if signature in seen:
                    continue
                seen.add(signature)
                contexts = (
                    [failure.query_profile]
                    if isinstance(failure.query_profile, ContextProfile)
                    else None
                )
                try:
                    candidate = self.substitute(
                        rule, failure.failed_step, replacement,
                        rule_id=(
                            f"{rule.rule_id}_repair_"
                            f"{replacement.rule_id}"
                        ),
                        contexts=contexts,
                    )
                except (ValueError, KeyError):
                    continue
                if all(
                    (item.rule_id, item.version)
                    != (candidate.rule_id, candidate.version)
                    for item in proposals
                ):
                    proposals.append(candidate)
                if limit is not None and len(proposals) >= limit:
                    return tuple(proposals)
        return tuple(proposals)
