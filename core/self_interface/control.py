"""Explicit opt-in internal operation control: off / shadow / live.

The controller consumes staged ``propose_operation`` records, rejects stale
or undeclared candidates deterministically, selects within bounded candidate,
execution and cost budgets, and records bounded receipts.  In ``shadow`` mode
nothing is executed; in ``live`` mode the selected operation runs either
through its bound capability program or through the component ``invoke``
boundary.  External actions remain owned by the V2 planner.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Any, Callable, Mapping, Sequence

from .intrinsics import SnapshotView
from .isa import _copy_value
from .machine import ProgramResult


CONTROL_MODES = frozenset({"off", "shadow", "live"})


def _number(value, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, (bool,)):
        raise ValueError(f"{name} must be numeric")
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    if nonnegative and number < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return number


@dataclass(frozen=True)
class InternalControlConfig:
    mode: str = "off"
    max_candidates: int = 16
    max_executions_per_step: int = 1
    max_step_cost: float = 1.0
    min_score: float = 0.0
    history_capacity: int = 256

    def __post_init__(self) -> None:
        if self.mode not in CONTROL_MODES:
            raise ValueError("internal control mode must be off, shadow or live")
        for name in (
            "max_candidates", "max_executions_per_step", "history_capacity",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        object.__setattr__(
            self, "max_step_cost",
            _number(self.max_step_cost, "max_step_cost", nonnegative=True),
        )
        object.__setattr__(
            self, "min_score", _number(self.min_score, "min_score"),
        )


@dataclass(frozen=True)
class OperationReceipt:
    """Decision or execution indexed into the original unsorted proposals."""

    clock: int
    state_version: int
    qualified_action: str
    mode: str
    status: str
    score: float = 0.0
    action_cost: float = 0.0
    params: Mapping[str, Any] = field(default_factory=dict)
    result: Mapping[str, Any] | None = None
    error: str | None = None
    reason: str | None = None
    proposal_index: int | None = None

    def __post_init__(self) -> None:
        for name in ("clock", "state_version"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.proposal_index is not None and (
            type(self.proposal_index) is not int or self.proposal_index < 0
        ):
            raise ValueError("proposal_index must be a nonnegative integer or None")
        if not isinstance(self.qualified_action, str) or not self.qualified_action:
            raise ValueError("qualified_action must be a nonempty string")
        if self.mode not in ("shadow", "live"):
            raise ValueError("receipt mode must be shadow or live")
        if self.status not in ("shadow", "executed", "failed", "rejected"):
            raise ValueError(f"unsupported receipt status: {self.status!r}")
        object.__setattr__(self, "score", _number(self.score, "score"))
        object.__setattr__(
            self, "action_cost",
            _number(self.action_cost, "action_cost", nonnegative=True),
        )
        if not isinstance(self.params, Mapping):
            raise TypeError("receipt params must be a mapping")
        object.__setattr__(self, "params", _copy_value(dict(self.params)))
        if self.result is not None:
            if not isinstance(self.result, Mapping):
                raise TypeError("receipt result must be a mapping or None")
            object.__setattr__(
                self, "result", _copy_value(dict(self.result)),
            )
        if self.status == "rejected":
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("rejected receipts require a reason")
            if self.result is not None or self.error is not None:
                raise ValueError("rejected receipts cannot carry result/error")
        elif self.status == "failed":
            if not isinstance(self.error, str) or not self.error:
                raise ValueError("failed receipts require an error")
            if self.result is not None:
                raise ValueError("failed receipts cannot carry a result")
        else:  # shadow / executed
            if self.error is not None or self.reason is not None:
                raise ValueError(
                    "shadow/executed receipts cannot carry error/reason"
                )
            if self.status == "executed" and self.result is None:
                raise ValueError("executed receipts require a result mapping")


@dataclass(frozen=True)
class ControlReport:
    """Per-step internal-control summary."""

    mode: str
    considered: int = 0
    selected: tuple[str, ...] = ()
    receipts: tuple[OperationReceipt, ...] = ()
    reason: str | None = None
    action_results: tuple[ProgramResult, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in CONTROL_MODES:
            raise ValueError("report mode must be off, shadow or live")
        if type(self.considered) is not int or self.considered < 0:
            raise ValueError("considered must be a nonnegative integer")
        if any(not isinstance(item, str) or not item for item in self.selected):
            raise ValueError("selected must contain nonempty action ids")
        if any(not isinstance(item, OperationReceipt) for item in self.receipts):
            raise TypeError("receipts must contain OperationReceipt entries")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("reason must be a string or None")
        if any(not isinstance(item, ProgramResult) for item in self.action_results):
            raise TypeError(
                "action_results must contain ProgramResult entries"
            )


@dataclass(frozen=True)
class _Candidate:
    index: int
    qualified_action: str
    component: str
    operation: str
    score: float
    cost: float
    params: Mapping[str, Any]


def _program_result_summary(result) -> dict[str, Any]:
    if not isinstance(result, ProgramResult):
        raise TypeError("capability execution must return a ProgramResult")
    return {
        "outputs": _copy_value(dict(result.outputs)),
        "cost": float(result.cost),
        "fuel_used": int(result.fuel_used),
        "staged_predictions": len(result.staged_predictions),
        "staged_attributes": len(result.staged_attributes),
        "staged_proposals": len(result.staged_proposals),
        "staged_edge_updates": len(result.staged_edge_updates),
        "staged_graph_edits": len(result.staged_graph_edits),
    }


def select_scored(
    scores: Mapping[str, float],
    *,
    baseline: str,
    margin: float = 0.0,
    mode: str = "live",
) -> dict[str, Any]:
    """Select among scored internal candidates with mode/margin policy.

    Shared by proposal controllers and retention-style paired policies so
    off/shadow/live gating, deterministic argmax and the baseline margin live
    in one place.
    """
    if mode not in CONTROL_MODES:
        raise ValueError("mode must be off, shadow or live")
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("scores must be a nonempty mapping")
    normalized: dict[str, float] = {}
    for name, value in scores.items():
        if not isinstance(name, str) or not name:
            raise ValueError("score names must be nonempty strings")
        normalized[name] = _number(value, f"score[{name}]")
    if not isinstance(baseline, str) or baseline not in normalized:
        raise ValueError("baseline must be present in scores")
    margin_value = _number(margin, "margin", nonnegative=True)
    if mode == "off":
        return {
            "mode": "off",
            "baseline": baseline,
            "selected": baseline,
            "scores": normalized,
            "applied": False,
            "reason": "disabled",
        }
    best = max(normalized, key=lambda name: normalized[name])
    selected = best
    reason = None
    if (
        best != baseline
        and normalized[best] <= normalized[baseline] + margin_value
    ):
        selected = baseline
        reason = "margin"
    return {
        "mode": mode,
        "baseline": baseline,
        "selected": selected,
        "scores": normalized,
        "applied": mode == "live",
        "reason": reason,
    }


class InternalController:
    """Deterministic bounded internal operation selector/executor."""

    def __init__(self, config: InternalControlConfig | None = None) -> None:
        if config is not None and not isinstance(config, InternalControlConfig):
            raise TypeError("config must be an InternalControlConfig or None")
        self.config = config if config is not None else InternalControlConfig()
        self._receipts: deque[OperationReceipt] = deque(
            maxlen=self.config.history_capacity,
        )

    @property
    def mode(self) -> str:
        return self.config.mode

    @property
    def receipts(self) -> tuple[OperationReceipt, ...]:
        return tuple(self._receipts)

    @property
    def latest(self) -> OperationReceipt | None:
        return self._receipts[-1] if self._receipts else None

    def set_mode(self, mode: str) -> str:
        if mode not in CONTROL_MODES:
            raise ValueError("internal control mode must be off, shadow or live")
        self.config = replace(self.config, mode=mode)
        return mode

    def clear_receipts(self) -> None:
        self._receipts.clear()

    def select_scored(
        self,
        scores: Mapping[str, float],
        *,
        baseline: str,
        margin: float = 0.0,
        mode: str | None = None,
    ) -> dict[str, Any]:
        selected_mode = self.mode if mode is None else mode
        return select_scored(
            scores,
            baseline=baseline,
            margin=margin,
            mode=selected_mode,
        )

    def __len__(self) -> int:
        return len(self._receipts)

    @staticmethod
    def _rejected(
        snapshot: SnapshotView,
        mode: str,
        qualified_action: str,
        *,
        proposal_index: int,
        score: float = 0.0,
        action_cost: float = 0.0,
        params: Mapping[str, Any] | None = None,
        reason: str,
    ) -> OperationReceipt:
        return OperationReceipt(
            clock=snapshot.clock,
            state_version=snapshot.version,
            qualified_action=qualified_action,
            proposal_index=proposal_index,
            mode=mode,
            status="rejected",
            score=score,
            action_cost=action_cost,
            params={} if params is None else params,
            reason=reason,
        )

    def run(
        self,
        proposals: Sequence[Mapping[str, Any]],
        *,
        snapshot: SnapshotView,
        registry,
        predictor: Any = None,
        residuals: Mapping[str, Any] | None = None,
        execute_capability: Callable[..., ProgramResult] | None = None,
    ) -> ControlReport:
        if not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be a SnapshotView")
        if isinstance(proposals, (str, bytes, Mapping)):
            raise TypeError("proposals must be a sequence of mappings")
        try:
            proposal_items = tuple(proposals)
        except TypeError as exc:
            raise TypeError("proposals must be a sequence") from exc
        if self.mode == "off":
            return ControlReport(
                mode="off", considered=len(proposal_items), reason="disabled",
            )
        if registry is None:
            return ControlReport(
                mode=self.mode,
                considered=len(proposal_items),
                reason="no_components",
            )

        step_receipts: list[OperationReceipt] = []
        candidates: list[_Candidate] = []
        mode = self.mode
        for index, item in enumerate(proposal_items):
            if not isinstance(item, Mapping):
                raise TypeError(f"proposal {index} must be a mapping")
            component = item.get("component")
            operation = item.get("operation")
            if (
                not isinstance(component, str)
                or not component
                or not isinstance(operation, str)
                or not operation
            ):
                raise ValueError(
                    f"proposal {index} requires nonempty component/operation"
                )
            qualified = f"{component}.{operation}"
            raw_score = item.get("score", 0.0)
            if isinstance(raw_score, bool) or type(raw_score) not in (
                int, float,
            ):
                raise ValueError(f"proposal {index} score must be numeric")
            score = float(raw_score)
            if not isfinite(score):
                raise ValueError(f"proposal {index} score must be finite")
            params = item.get("params", {})
            if not isinstance(params, Mapping):
                raise TypeError(f"proposal {index} params must be a mapping")
            if (
                item.get("clock") != snapshot.clock
                or item.get("state_version") != snapshot.version
            ):
                step_receipts.append(self._rejected(
                    snapshot, mode, qualified,
                    proposal_index=index,
                    score=score, params=params, reason="stale_snapshot",
                ))
                continue
            actions = getattr(registry, "actions", ())
            if qualified not in actions:
                step_receipts.append(self._rejected(
                    snapshot, mode, qualified,
                    proposal_index=index,
                    score=score, params=params, reason="unknown_action",
                ))
                continue
            action_spec = registry.action_spec(qualified)
            cost = float(action_spec.cost)
            if score < self.config.min_score:
                step_receipts.append(self._rejected(
                    snapshot, mode, qualified,
                    proposal_index=index,
                    score=score, action_cost=cost, params=params,
                    reason="low_score",
                ))
                continue
            candidates.append(_Candidate(
                index=index,
                qualified_action=qualified,
                component=component,
                operation=operation,
                score=score,
                cost=cost,
                params=_copy_value(dict(params)),
            ))

        ranked = sorted(
            candidates,
            key=lambda item: (
                -item.score, item.cost, item.qualified_action, item.index,
            ),
        )
        for extra in ranked[self.config.max_candidates:]:
            step_receipts.append(self._rejected(
                snapshot, mode, extra.qualified_action,
                proposal_index=extra.index,
                score=extra.score, action_cost=extra.cost, params=extra.params,
                reason="candidate_capacity",
            ))
        ranked = ranked[:self.config.max_candidates]

        selected: list[str] = []
        action_results: list[ProgramResult] = []
        spent = 0.0
        attempts = 0
        for candidate in ranked:
            if attempts >= self.config.max_executions_per_step:
                break
            if spent + candidate.cost > self.config.max_step_cost + 1e-12:
                step_receipts.append(self._rejected(
                    snapshot, mode, candidate.qualified_action,
                    proposal_index=candidate.index,
                    score=candidate.score, action_cost=candidate.cost,
                    params=candidate.params, reason="cost_budget",
                ))
                continue
            spent += candidate.cost
            attempts += 1
            selected.append(candidate.qualified_action)
            if mode == "shadow":
                step_receipts.append(OperationReceipt(
                    clock=snapshot.clock,
                    state_version=snapshot.version,
                    qualified_action=candidate.qualified_action,
                    proposal_index=candidate.index,
                    mode=mode,
                    status="shadow",
                    score=candidate.score,
                    action_cost=candidate.cost,
                    params=candidate.params,
                ))
                continue
            binding = None
            result = None
            try:
                action_program = getattr(registry, "action_program", None)
                binding = (
                    action_program(candidate.qualified_action)
                    if callable(action_program) else None
                )
                if binding is not None:
                    capability_id, version = binding
                    if execute_capability is not None:
                        result = execute_capability(
                            capability_id,
                            candidate.params,
                            version=version,
                            snapshot=snapshot,
                            predictor=predictor,
                            residuals=residuals,
                        )
                    else:
                        result = registry.execute_action_program(
                            candidate.qualified_action,
                            candidate.params,
                            snapshot=snapshot,
                            predictor=predictor,
                            residuals=residuals,
                        )
                    result_summary = _program_result_summary(result)
                else:
                    raw = registry.invoke(
                        candidate.qualified_action, dict(candidate.params),
                    )
                    if not isinstance(raw, Mapping):
                        raise TypeError(
                            "component invoke must return a mapping"
                        )
                    result_summary = _copy_value(dict(raw))
            except Exception as exc:
                step_receipts.append(OperationReceipt(
                    clock=snapshot.clock,
                    state_version=snapshot.version,
                    qualified_action=candidate.qualified_action,
                    proposal_index=candidate.index,
                    mode=mode,
                    status="failed",
                    score=candidate.score,
                    action_cost=candidate.cost,
                    params=candidate.params,
                    error=f"{type(exc).__name__}: {exc}",
                ))
            else:
                if binding is not None:
                    action_results.append(result)
                step_receipts.append(OperationReceipt(
                    clock=snapshot.clock,
                    state_version=snapshot.version,
                    qualified_action=candidate.qualified_action,
                    proposal_index=candidate.index,
                    mode=mode,
                    status="executed",
                    score=candidate.score,
                    action_cost=candidate.cost,
                    params=candidate.params,
                    result=result_summary,
                ))

        for receipt in step_receipts:
            self._receipts.append(receipt)
        return ControlReport(
            mode=mode,
            considered=len(proposal_items),
            selected=tuple(selected),
            receipts=tuple(step_receipts),
            action_results=tuple(action_results),
        )


__all__ = [
    "CONTROL_MODES",
    "ControlReport",
    "InternalControlConfig",
    "InternalController",
    "OperationReceipt",
    "select_scored",
]
