"""Adapters exposing existing rules/features as unified transitions.

Base-layer adapter: ``RuleTransition`` executes an ``AtomicRule`` or
``MacroRule`` over a ``TransitionState`` and preserves failure step,
confidence, used-rule provenance and output bindings.

Meta-layer adapters: ``MacroChainProposalTransition``,
``MacroFailureRepairTransition`` and ``FeatureValidationTransition`` operate
on system artifacts (rule/feature libraries, controller failures) as state
objects.  They remain opt-in; default controllers/probes are unchanged.
"""
from __future__ import annotations

from math import isfinite
from typing import Mapping

from .context_feature_library import ContextFeatureLibrary
from .macro_rules import (
    AtomicRule,
    MacroRule,
    MacroRuleController,
    MacroRuleExecutor,
    MacroRuleProposer,
    RuleBinding,
    RuleLibrary,
    StepResult,
    rule_interface,
)
from .transition_kernel import (
    ArtifactChange,
    TransitionResult,
    TransitionSpec,
    TransitionState,
    TransitionTrace,
)

_MISSING = object()


def _rule_library_snapshot(library: RuleLibrary):
    return {
        "macro_rules": tuple(
            (item.rule_id, item.version, item.status)
            for item in library.macro_rules()
        ),
        "atomic_rules": tuple(
            item.rule_id for item in library.atomic_rules()
        ),
        "evidence_entries": len(library.evidence),
    }


def _feature_library_snapshot(library: ContextFeatureLibrary):
    return {
        "nodes": tuple(
            (
                item.feature_id, item.version, item.status,
                item.evidence.evaluations, item.evidence.rejections,
                round(item.evidence.mean_gain, 12),
            )
            for item in library.nodes()
        ),
    }


def _controller_snapshot(controller: MacroRuleController):
    return {
        "pending": controller.pending is not None,
        "failures": len(controller.failures),
    }


def _failure_kind(reason: str) -> str:
    if reason.startswith(("condition_", "missing_")):
        return "applicability"
    return "execution"


def _failure(
    state: TransitionState, reason: str, *,
    failure_kind: str = "execution",
    failed_step: str | None = None,
    metadata: Mapping[str, object] | None = None,
) -> TransitionResult:
    return TransitionResult(
        False,
        state,
        reason=reason,
        confidence=0.0,
        failure_kind=failure_kind,
        failed_step=failed_step,
        metadata=metadata or {},
    )


class RuleTransition:
    """Execute an existing atomic/macro rule as a base transition."""

    def __init__(
        self, library: RuleLibrary, rule, *, max_depth: int = 8,
    ):
        if not isinstance(library, RuleLibrary):
            raise TypeError("library must be RuleLibrary")
        if isinstance(rule, str):
            rule = library.get_rule(rule)
        if not isinstance(rule, (AtomicRule, MacroRule)):
            raise TypeError("rule must be AtomicRule, MacroRule or rule id")
        self.library = library
        self.rule = rule
        self.executor = MacroRuleExecutor(library, max_depth=max_depth)
        inputs, input_kinds, outputs, output_kinds = rule_interface(rule)
        self.spec = TransitionSpec(
            transition_id=f"rule.{rule.rule_id}",
            version=rule.version,
            level=rule.level,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            input_kinds=tuple(input_kinds),
            output_kinds=tuple(output_kinds),
            metadata={
                "adapter": "rule",
                "layer": "base",
                "rule_id": rule.rule_id,
                "rule_version": rule.version,
                "rule_kind": (
                    "macro" if isinstance(rule, MacroRule) else "atomic"
                ),
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        if isinstance(self.rule, AtomicRule):
            return self._apply_atomic(state)
        return self._apply_macro(state)

    def _apply_atomic(self, state: TransitionState) -> TransitionResult:
        rule = self.rule
        try:
            binding = RuleBinding(state.values)
            result = rule.apply(binding, state.context)
        except Exception as exc:
            return _failure(
                state, f"atomic_exception:{type(exc).__name__}",
                metadata={"adapter": "rule", "rule_id": rule.rule_id},
            )
        if not isinstance(result, StepResult):
            return _failure(
                state, "invalid_step_result",
                metadata={"adapter": "rule", "rule_id": rule.rule_id},
            )
        success = result.success
        reason = result.reason or ("ok" if success else "atomic_failed")
        if success:
            next_state = state.with_values(result.bindings.values)
            outputs = {
                name: result.bindings.get(name) for name in rule.outputs
            }
        else:
            next_state = state
            outputs = {}
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            success,
            reason,
            metadata={
                "adapter": "rule",
                "rule_id": rule.rule_id,
                "rule_kind": "atomic",
            },
        ),)
        return TransitionResult(
            success,
            next_state,
            outputs=outputs,
            reason=reason,
            confidence=result.confidence,
            failure_kind=None if success else _failure_kind(reason),
            trace=trace,
            metadata={
                "adapter": "rule",
                "rule_id": rule.rule_id,
                "rule_version": rule.version,
                "rule_kind": "atomic",
            },
        )

    def _apply_macro(self, state: TransitionState) -> TransitionResult:
        rule = self.rule
        result = self.executor.execute(
            rule, RuleBinding(state.values), context=state.context,
        )
        success = result.success
        reason = result.reason or ("ok" if success else "macro_failed")
        if success:
            next_state = state.with_values(result.bindings.values)
            outputs = {
                name: result.bindings.get(name) for name in rule.outputs
            }
        else:
            next_state = state
            outputs = {}
        trace = tuple(
            TransitionTrace(
                step.rule_id,
                step.version,
                step.success,
                step.reason or ("ok" if step.success else "step_failed"),
                step_id=step.step_id,
                failed_step=(
                    step.step_id if not step.success else None
                ),
                metadata={
                    "inputs": dict(step.inputs.values),
                    "outputs": dict(step.outputs.values),
                },
            )
            for step in result.trace
        )
        if not trace:
            trace = (TransitionTrace(
                self.spec.transition_id,
                self.spec.version,
                success,
                reason,
                failed_step=result.failed_step,
            ),)
        return TransitionResult(
            success,
            next_state,
            outputs=outputs,
            reason=reason,
            confidence=result.confidence,
            failure_kind=None if success else _failure_kind(reason),
            failed_step=result.failed_step,
            trace=trace,
            metadata={
                "adapter": "rule",
                "rule_id": rule.rule_id,
                "rule_version": rule.version,
                "rule_kind": "macro",
                "used_rules": tuple(result.used_rules),
                "value": result.value,
            },
        )


class MacroChainProposalTransition:
    """Meta transition: propose a macro rule by chaining two rule refs."""

    def __init__(
        self, library: RuleLibrary | None, first=None, second=None, *,
        rule_id: str | None = None, connect=None,
        profile=None, contexts=None,
        max_proposals: int = 256, max_steps: int = 16,
        transition_id: str = "meta.macro_chain_proposal",
        version: int = 1,
    ):
        if library is not None and not isinstance(library, RuleLibrary):
            raise TypeError("library must be RuleLibrary or None")
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        if type(version) is not int or version < 1:
            raise ValueError("version must be a positive integer")
        self.library = library
        self.first = first
        self.second = second
        self.rule_id = rule_id
        self.connect = connect
        self.profile = profile
        self.contexts = contexts
        self.max_proposals = max_proposals
        self.max_steps = max_steps
        self.spec = TransitionSpec(
            transition_id=transition_id,
            version=version,
            level=1,
            inputs=("first_rule", "second_rule"),
            outputs=("rule_id", "version", "status", "key"),
            input_kinds=("rule", "rule"),
            output_kinds=("symbol", "number", "symbol", "symbol"),
            metadata={
                "adapter": "macro_proposer",
                "layer": "meta",
                "operator": "chain",
                "target": "rule_library",
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        library = self.library or state.artifacts.get("rule_library")
        if not isinstance(library, RuleLibrary):
            return _failure(
                state, "missing_rule_library", failure_kind="applicability",
                metadata={"adapter": "macro_proposer"},
            )
        first = (
            self.first if self.first is not None
            else state.values.get("first_rule")
        )
        second = (
            self.second if self.second is not None
            else state.values.get("second_rule")
        )
        if first is None or second is None:
            return _failure(
                state, "missing_chain_inputs", failure_kind="applicability",
                metadata={"adapter": "macro_proposer"},
            )
        before = _rule_library_snapshot(library)
        try:
            proposer = MacroRuleProposer(
                library, max_proposals=self.max_proposals,
                max_steps=self.max_steps,
            )
            rule = proposer.chain(
                first, second, connect=self.connect, rule_id=self.rule_id,
                profile=self.profile, contexts=self.contexts,
            )
        except Exception as exc:
            return _failure(
                state, f"proposal_failed:{type(exc).__name__}:{exc}",
                failure_kind="proposal",
                metadata={"adapter": "macro_proposer"},
            )
        after = _rule_library_snapshot(library)
        next_state = state.with_artifacts({
            "rule_library": library,
            "last_proposed_rule": rule,
        })
        outputs = {
            "rule_id": rule.rule_id,
            "version": rule.version,
            "status": rule.status,
            "key": f"{rule.rule_id}@{rule.version}",
        }
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            "proposed",
            metadata={"rule_id": rule.rule_id, "version": rule.version},
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason="proposed",
            trace=trace,
            artifact_changes=(ArtifactChange(
                "rule_library", before, after,
            ),),
            metadata={
                "adapter": "macro_proposer",
                "layer": "meta",
                "operator": "chain",
                "sources": (first if isinstance(first, str) else getattr(
                    first, "rule_id", repr(first),
                ), second if isinstance(second, str) else getattr(
                    second, "rule_id", repr(second),
                )),
            },
        )


class MacroFailureRepairTransition:
    """Meta transition: propose substitute candidates from failure log."""

    def __init__(
        self, library: RuleLibrary | None = None,
        controller: MacroRuleController | None = None, *,
        replacements=None, limit: int | None = None,
    ):
        if library is not None and not isinstance(library, RuleLibrary):
            raise TypeError("library must be RuleLibrary or None")
        if controller is not None and not isinstance(
            controller, MacroRuleController,
        ):
            raise TypeError(
                "controller must be MacroRuleController or None"
            )
        self.library = library
        self.controller = controller
        self.replacements = replacements
        self.limit = limit
        self.spec = TransitionSpec(
            transition_id="meta.macro_failure_repair",
            version=1,
            level=1,
            inputs=("failures",),
            outputs=("candidate_ids", "candidate_count"),
            input_kinds=("rule_failure",),
            output_kinds=("symbol_list", "number"),
            metadata={
                "adapter": "macro_proposer",
                "layer": "meta",
                "operator": "propose_from_failures",
                "target": "rule_library",
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        library = self.library or state.artifacts.get("rule_library")
        controller = self.controller or state.artifacts.get(
            "rule_controller",
        )
        if not isinstance(library, RuleLibrary):
            return _failure(
                state, "missing_rule_library", failure_kind="applicability",
                metadata={"adapter": "macro_proposer"},
            )
        if not isinstance(controller, MacroRuleController):
            return _failure(
                state, "missing_rule_controller",
                failure_kind="applicability",
                metadata={"adapter": "macro_proposer"},
            )
        replacements = (
            self.replacements if self.replacements is not None
            else state.artifacts.get("replacements")
        )
        before = _rule_library_snapshot(library)
        try:
            proposer = MacroRuleProposer(library)
            candidates = proposer.propose_from_failures(
                controller, replacements=replacements, limit=self.limit,
            )
        except Exception as exc:
            return _failure(
                state, f"proposal_failed:{type(exc).__name__}:{exc}",
                failure_kind="proposal",
                metadata={"adapter": "macro_proposer"},
            )
        after = _rule_library_snapshot(library)
        ids = tuple((item.rule_id, item.version) for item in candidates)
        outputs = {
            "candidate_ids": ids,
            "candidate_count": len(candidates),
        }
        next_state = state.with_artifacts({
            "rule_library": library,
            "rule_controller": controller,
            "last_repair_candidates": tuple(candidates),
        })
        reason = "proposed" if candidates else "no_candidates"
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            reason,
            metadata={"candidate_count": len(candidates)},
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason=reason,
            trace=trace,
            artifact_changes=(ArtifactChange(
                "rule_library", before, after,
            ),),
            metadata={
                "adapter": "macro_proposer",
                "layer": "meta",
                "operator": "propose_from_failures",
                "failure_count": len(controller.failures),
            },
        )


class RuleOutcomeTransition:
    """Meta transition: record an observed gain for a proposed rule."""

    def __init__(
        self, library: RuleLibrary | None = None, *,
        target_artifact: str = "last_proposed_rule",
        gain_key: str = "gain",
    ):
        if library is not None and not isinstance(library, RuleLibrary):
            raise TypeError("library must be RuleLibrary or None")
        if not isinstance(target_artifact, str) or not target_artifact:
            raise ValueError("target_artifact must be a nonempty string")
        if not isinstance(gain_key, str) or not gain_key:
            raise ValueError("gain_key must be a nonempty string")
        self.library = library
        self.target_artifact = target_artifact
        self.gain_key = gain_key
        self.spec = TransitionSpec(
            transition_id="meta.rule_outcome",
            version=1,
            level=1,
            inputs=("gain",),
            outputs=(
                "rule_id", "version", "status",
                "gain", "tries", "hits",
            ),
            input_kinds=("number",),
            output_kinds=(
                "symbol", "number", "symbol",
                "number", "number", "number",
            ),
            metadata={
                "adapter": "rule_library",
                "layer": "meta",
                "operator": "record_outcome",
                "target": "rule_library",
            },
        )

    def _resolve_target(self, state: TransitionState, library):
        target = state.artifacts.get(self.target_artifact)
        if isinstance(target, (tuple, list)) and target:
            target = target[0]
        if isinstance(target, (AtomicRule, MacroRule)):
            return target.rule_id, target.version
        if isinstance(target, Mapping):
            rule_id = target.get("rule_id")
            version = target.get("version")
            if isinstance(rule_id, str) and type(version) is int:
                return rule_id, version
        rule_id = state.values.get("rule_id")
        if isinstance(rule_id, str) and rule_id:
            version = state.values.get("version")
            if version is None:
                rule = library.get_rule(rule_id)
                return rule.rule_id, rule.version
            if type(version) is int:
                return rule_id, version
            raise ValueError("rule version must be an integer or None")
        raise KeyError(self.target_artifact)

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        library = self.library or state.artifacts.get("rule_library")
        if not isinstance(library, RuleLibrary):
            return _failure(
                state, "missing_rule_library", failure_kind="applicability",
                metadata={"adapter": "rule_library"},
            )
        try:
            rule_id, version = self._resolve_target(state, library)
            raw_gain = state.values.get(self.gain_key)
            if isinstance(raw_gain, bool) or raw_gain is None:
                raise ValueError("gain must be a finite number")
            gain = float(raw_gain)
            if not isfinite(gain):
                raise ValueError("gain must be finite")
            before = _rule_library_snapshot(library)
            rule = library.record_outcome(rule_id, version, gain)
            after = _rule_library_snapshot(library)
            evidence = library.evidence_for(rule.rule_id, rule.version)
        except (KeyError, TypeError, ValueError) as exc:
            return _failure(
                state, f"outcome_failed:{type(exc).__name__}:{exc}",
                failure_kind="evidence",
                metadata={"adapter": "rule_library"},
            )
        outputs = {
            "rule_id": rule.rule_id,
            "version": rule.version,
            "status": rule.status,
            "gain": gain,
            "tries": evidence.tries,
            "hits": evidence.hits,
        }
        next_state = state.with_artifacts({
            "rule_library": library,
            "last_updated_rule": rule,
        })
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            "recorded",
            metadata={
                "rule_id": rule.rule_id,
                "version": rule.version,
                "status": rule.status,
            },
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason="recorded",
            trace=trace,
            artifact_changes=(ArtifactChange(
                "rule_library", before, after,
            ),),
            metadata={
                "adapter": "rule_library",
                "layer": "meta",
                "operator": "record_outcome",
                "rule_status": rule.status,
            },
        )


class MacroRulePredictTransition:
    """Meta transition: run controller prediction/arbitration."""

    def __init__(
        self, controller: MacroRuleController | None = None, *,
        query_profile=None, inputs=None, baseline=_MISSING,
        learn: bool | None = None, context=_MISSING,
        transition_id: str = "meta.macro_predict", version: int = 1,
    ):
        if controller is not None and not isinstance(
            controller, MacroRuleController,
        ):
            raise TypeError(
                "controller must be MacroRuleController or None"
            )
        if learn is not None and type(learn) is not bool:
            raise ValueError("learn must be a bool or None")
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        if type(version) is not int or version < 1:
            raise ValueError("version must be a positive integer")
        self.controller = controller
        self.query_profile = query_profile
        self.inputs = inputs
        self.baseline = baseline
        self.learn = learn
        self.context = context
        self.spec = TransitionSpec(
            transition_id=transition_id,
            version=version,
            level=1,
            inputs=(
                "query_profile", "inputs", "baseline", "learn", "context",
            ),
            outputs=(
                "value", "reason", "rule_id", "version",
                "confidence", "candidate_count", "selected",
            ),
            input_kinds=("context", "value", "value", "boolean", "context"),
            output_kinds=(
                "value", "symbol", "symbol",
                "number", "number", "number", "boolean",
            ),
            metadata={
                "adapter": "macro_controller",
                "layer": "meta",
                "operator": "predict",
                "target": "rule_controller",
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        controller = self.controller or state.artifacts.get(
            "rule_controller",
        )
        if not isinstance(controller, MacroRuleController):
            return _failure(
                state, "missing_rule_controller",
                failure_kind="applicability",
                metadata={"adapter": "macro_controller"},
            )
        query_profile = (
            self.query_profile if self.query_profile is not None
            else state.values.get(
                "query_profile", state.artifacts.get("query_profile"),
            )
        )
        inputs = (
            self.inputs if self.inputs is not None
            else state.values.get("inputs")
        )
        if query_profile is None or inputs is None:
            return _failure(
                state, "missing_prediction_inputs",
                failure_kind="applicability",
                metadata={"adapter": "macro_controller"},
            )
        baseline = (
            state.values.get("baseline")
            if self.baseline is _MISSING else self.baseline
        )
        context = (
            state.values.get("context")
            if self.context is _MISSING else self.context
        )
        learn = (
            self.learn if self.learn is not None
            else state.values.get("learn", False)
        )
        if type(learn) is not bool:
            return _failure(
                state, "learn_must_be_bool",
                failure_kind="applicability",
                metadata={"adapter": "macro_controller"},
            )
        before = _controller_snapshot(controller)
        try:
            prediction = controller.predict(
                query_profile, inputs, baseline=baseline,
                learn=learn, context=context,
            )
        except Exception as exc:
            return _failure(
                state, f"prediction_failed:{type(exc).__name__}:{exc}",
                failure_kind="execution",
                metadata={"adapter": "macro_controller"},
            )
        after = _controller_snapshot(controller)
        rule = prediction.rule
        outputs = {
            "value": prediction.value,
            "reason": prediction.reason,
            "rule_id": rule.rule_id if rule is not None else None,
            "version": rule.version if rule is not None else None,
            "confidence": float(prediction.confidence),
            "candidate_count": len(prediction.candidates),
            "selected": bool(rule is not None),
        }
        next_state = state.with_artifacts({
            "rule_controller": controller,
            "query_profile": query_profile,
            "last_macro_prediction": prediction,
        })
        reason = prediction.reason or "predicted"
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            reason,
            metadata={
                "rule_id": rule.rule_id if rule is not None else None,
                "selected": rule is not None,
            },
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason=reason,
            confidence=float(prediction.confidence),
            trace=trace,
            artifact_changes=(ArtifactChange(
                "rule_controller", before, after,
            ),),
            metadata={
                "adapter": "macro_controller",
                "layer": "meta",
                "operator": "predict",
                "selected": rule is not None,
            },
        )


class MacroRuleSettleTransition:
    """Meta transition: settle a pending macro prediction with actual result."""

    def __init__(
        self, controller: MacroRuleController | None = None, *,
        actual=_MISSING,
        transition_id: str = "meta.macro_settle", version: int = 1,
    ):
        if controller is not None and not isinstance(
            controller, MacroRuleController,
        ):
            raise TypeError(
                "controller must be MacroRuleController or None"
            )
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        if type(version) is not int or version < 1:
            raise ValueError("version must be a positive integer")
        self.controller = controller
        self.actual = actual
        self.spec = TransitionSpec(
            transition_id=transition_id,
            version=version,
            level=1,
            inputs=("prediction", "actual"),
            outputs=("settled", "updated", "reason", "failure_count"),
            input_kinds=("prediction", "value"),
            output_kinds=("number", "boolean", "symbol", "number"),
            metadata={
                "adapter": "macro_controller",
                "layer": "meta",
                "operator": "settle",
                "target": "rule_controller",
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        controller = self.controller or state.artifacts.get(
            "rule_controller",
        )
        if not isinstance(controller, MacroRuleController):
            return _failure(
                state, "missing_rule_controller",
                failure_kind="applicability",
                metadata={"adapter": "macro_controller"},
            )
        prediction = (
            state.artifacts.get("last_macro_prediction")
            or state.values.get("prediction")
        )
        actual = (
            self.actual if self.actual is not _MISSING
            else state.values.get("actual", _MISSING)
        )
        if actual is _MISSING:
            return _failure(
                state, "missing_actual", failure_kind="applicability",
                metadata={"adapter": "macro_controller"},
            )
        if prediction is None and controller.pending is None:
            return _failure(
                state, "missing_macro_prediction",
                failure_kind="applicability",
                metadata={"adapter": "macro_controller"},
            )
        before_controller = _controller_snapshot(controller)
        before_library = _rule_library_snapshot(controller.library)
        try:
            if prediction is not None:
                predicted_value = getattr(prediction, "value", prediction)
                observation = controller.observe_result(
                    actual, prediction=predicted_value,
                )
            else:
                observation = controller.observe_result(actual)
        except Exception as exc:
            return _failure(
                state, f"settlement_failed:{type(exc).__name__}:{exc}",
                failure_kind="execution",
                metadata={"adapter": "macro_controller"},
            )
        after_controller = _controller_snapshot(controller)
        after_library = _rule_library_snapshot(controller.library)
        outputs = {
            "settled": observation.settled,
            "updated": observation.updated,
            "reason": observation.reason,
            "failure_count": len(controller.failures),
        }
        next_state = state.with_artifacts({
            "rule_controller": controller,
            "rule_library": controller.library,
            "last_macro_observation": observation,
        })
        reason = observation.reason or "settled"
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            reason,
            metadata={
                "settled": observation.settled,
                "updated": observation.updated,
            },
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason=reason,
            trace=trace,
            artifact_changes=(
                ArtifactChange(
                    "rule_controller", before_controller, after_controller,
                ),
                ArtifactChange(
                    "rule_library", before_library, after_library,
                ),
            ),
            metadata={
                "adapter": "macro_controller",
                "layer": "meta",
                "operator": "settle",
                "updated": observation.updated,
            },
        )


class FeatureValidationTransition:
    """Meta transition: validate one feature in a feature library state."""

    def __init__(self, library: ContextFeatureLibrary | None = None):
        if library is not None and not isinstance(
            library, ContextFeatureLibrary,
        ):
            raise TypeError(
                "library must be ContextFeatureLibrary or None"
            )
        self.library = library
        self.spec = TransitionSpec(
            transition_id="meta.feature_validation",
            version=1,
            level=1,
            inputs=("feature_id", "nll_before", "nll_after", "tokens"),
            outputs=(
                "feature_id", "status", "gain",
                "size_penalty", "adjusted_gain",
            ),
            input_kinds=("symbol", "number", "number", "number"),
            output_kinds=(
                "symbol", "symbol", "number", "number", "number",
            ),
            metadata={
                "adapter": "feature_library",
                "layer": "meta",
                "operator": "record_validation",
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        library = self.library or state.artifacts.get(
            "feature_library",
        )
        if not isinstance(library, ContextFeatureLibrary):
            return _failure(
                state, "missing_feature_library",
                failure_kind="applicability",
                metadata={"adapter": "feature_library"},
            )
        try:
            feature_id = state.values["feature_id"]
            nll_before = float(state.values["nll_before"])
            nll_after = float(state.values["nll_after"])
            tokens = state.values["tokens"]
        except (KeyError, TypeError, ValueError) as exc:
            return _failure(
                state, f"invalid_validation_inputs:{type(exc).__name__}",
                failure_kind="applicability",
                metadata={"adapter": "feature_library"},
            )
        try:
            before = _feature_library_snapshot(library)
            gain = library.record_validation(
                feature_id, nll_before, nll_after, tokens,
                version=state.values.get("version"),
            )
            node = library.get(feature_id, state.values.get("version"))
            after = _feature_library_snapshot(library)
        except Exception as exc:
            return _failure(
                state, f"validation_failed:{type(exc).__name__}:{exc}",
                failure_kind="validation",
                metadata={"adapter": "feature_library"},
            )
        outputs = {
            "feature_id": node.feature_id,
            "version": node.version,
            "status": node.status,
            "gain": float(gain),
            "size_penalty": float(node.evidence.size_penalty_last),
            "adjusted_gain": float(node.evidence.adjusted_gain_last),
        }
        next_state = state.with_artifacts({
            "feature_library": library,
            "last_validated_feature": node,
        })
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            "validated",
            metadata={
                "feature_id": node.feature_id,
                "status": node.status,
            },
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason="validated",
            trace=trace,
            artifact_changes=(ArtifactChange(
                "feature_library", before, after,
            ),),
            metadata={
                "adapter": "feature_library",
                "layer": "meta",
                "operator": "record_validation",
                "observed_gain": float(gain),
                "feedback_context": {"feature_id": feature_id, "version": node.version,
                                     "tokens": tokens, "adjusted_gain": outputs["adjusted_gain"]},
                "feature_status": node.status,
            },
        )
