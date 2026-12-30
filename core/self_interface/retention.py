"""Componentized control policy and adapter for PointerRetention.

The rule-pool retention layer keeps owning candidate construction, paired
trial accounting and factual application.  Selection policy, mode/margin
gating, frame metadata and choice transformation live here so other scored
internal policies can reuse them, and the rule-pool retention state can be
exposed through the unified component protocol.
"""
from __future__ import annotations

from dataclasses import replace
from math import isfinite
from typing import Any, Callable, Mapping

from .control import CONTROL_MODES, select_scored
from .protocol import (
    ActionSpec,
    ChannelSpec,
    ComponentAdapter,
    ComponentSpec,
)


def _margin(value, name: str = "margin") -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise ValueError(f"{name} must be numeric")
    number = float(value)
    if not isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


class RetentionControlPolicy:
    """Generic scored-choice policy used by retention-style internal control."""

    def __init__(
        self,
        *,
        mode: str = "off",
        margin: float = 0.0,
        baseline: str = "keep",
    ) -> None:
        if mode not in CONTROL_MODES:
            raise ValueError("mode must be off, shadow or live")
        if not isinstance(baseline, str) or not baseline:
            raise ValueError("baseline must be a nonempty string")
        self.mode = mode
        self.margin = _margin(margin)
        self.baseline = baseline

    def decide(self, scores: Mapping[str, float]) -> dict[str, Any]:
        return select_scored(
            scores,
            baseline=self.baseline,
            margin=self.margin,
            mode=self.mode,
        )

    def frame_control(
        self,
        decision: Mapping[str, Any],
        *,
        baseline_kind: str,
        baseline_preferred: bool,
    ) -> dict[str, Any]:
        if not isinstance(decision, Mapping):
            raise TypeError("decision must be a mapping")
        selected = decision.get("selected")
        mode = decision.get("mode")
        scores = decision.get("scores")
        if mode not in CONTROL_MODES:
            raise ValueError("decision mode must be off, shadow or live")
        if not isinstance(selected, str) or not selected:
            raise ValueError("decision selected must be a nonempty string")
        if not isinstance(scores, Mapping):
            raise TypeError("decision scores must be a mapping")
        return {
            "mode": mode,
            "baseline_kind": str(baseline_kind),
            "baseline_preferred": bool(baseline_preferred),
            "selected": selected,
            "scores": {
                str(name): float(value) for name, value in scores.items()
            },
        }

    def apply(self, choice, decision: Mapping[str, Any]):
        """Return the transformed choice; shadow decisions return it unchanged."""
        if not isinstance(decision, Mapping):
            raise TypeError("decision must be a mapping")
        if not decision.get("applied"):
            return choice
        selected = decision.get("selected")
        baseline = decision.get("baseline", self.baseline)
        if not isinstance(selected, str) or not selected:
            raise ValueError("decision selected must be a nonempty string")
        if selected == baseline:
            action = choice.action
            if action.kind != "swap":
                action = replace(action, kind="swap")
            return replace(choice, action=action, preferred=False)
        return replace(
            choice,
            action=replace(choice.action, kind=selected),
            preferred=True,
        )


class RetentionComponent(ComponentAdapter):
    """Expose rule-pool retention state/actions through the component protocol."""

    CHANNELS = (
        "mode_live",
        "policy_count",
        "min_pairs",
        "applied",
        "evaluated",
        "active",
        "active_applied",
        "active_waiting",
        "following",
        "last_gain",
        "last_review_gain",
    )

    def __init__(
        self,
        retention,
        name: str = "retention",
        *,
        execute: Callable[[str, Mapping[str, Any]], Mapping[str, Any]] | None = None,
        kinds: tuple[str, ...] | None = None,
    ) -> None:
        if retention is None:
            raise ValueError("retention is required")
        if not callable(retention):
            self._resolver = lambda: retention
        else:
            self._resolver = retention
        if kinds is None:
            resolved = self._resolver()
            if resolved is None:
                raise ValueError("retention resolver returned None")
            policy = getattr(resolved, "policy", None)
            kinds = tuple(getattr(policy, "kinds", ("swap",)) or ("swap",))
        else:
            if isinstance(kinds, (str, bytes)):
                raise ValueError("kinds must be a sequence of action names")
            kinds = tuple(kinds)
            if not kinds or any(
                not isinstance(item, str) or not item for item in kinds
            ):
                raise ValueError("kinds must be nonempty strings")
        self.retention = None if callable(retention) else retention
        self._execute = execute
        action_names = tuple(dict.fromkeys(("keep",) + kinds))
        self._action_names = action_names
        spec = ComponentSpec(
            name,
            channels=tuple(
                ChannelSpec(channel, 1, "self") for channel in self.CHANNELS
            ),
            actions=tuple(
                ActionSpec(action, 0.0, "retention scored internal choice")
                for action in action_names
            ),
            description="rule-pool retention state and declared internal choices",
        )
        super().__init__(spec, self._read_impl, self._invoke_impl)

    def _read_impl(self, context=None):
        retention = self._resolver()
        if retention is None:
            return {channel: 0.0 for channel in self.CHANNELS}
        config = retention.config
        policy = retention.policy
        active = getattr(retention, "active", None)
        following = getattr(retention, "following", None)
        last = getattr(retention, "last", None)
        last_review = getattr(retention, "last_review", None)
        return {
            "mode_live": 1.0 if config.mode == "live" else 0.0,
            "policy_count": float(policy.count),
            "min_pairs": float(config.min_pairs),
            "applied": float(retention.applied),
            "evaluated": float(retention.evaluated),
            "active": 1.0 if active is not None else 0.0,
            "active_applied": (
                1.0 if active is not None and bool(active.applied) else 0.0
            ),
            "active_waiting": (
                1.0 if active is not None and bool(active.waiting) else 0.0
            ),
            "following": 1.0 if following is not None else 0.0,
            "last_gain": (
                float(last.gain) if last is not None else 0.0
            ),
            "last_review_gain": (
                float(last_review.gain) if last_review is not None else 0.0
            ),
        }

    def _invoke_impl(self, action, context=None):
        if action not in self._action_names:
            raise ValueError(f"unknown retention action: {action}")
        if self._execute is None:
            raise RuntimeError("no execution handler was supplied for this component")
        result = self._execute(action, dict(context or {}))
        if not isinstance(result, Mapping):
            raise TypeError("retention execute handler must return a mapping")
        return dict(result)


__all__ = [
    "RetentionComponent",
    "RetentionControlPolicy",
]
