"""Pending prediction ledger and residual settlement for ISA programs.

Predictions are frozen when issued and settled exactly once against a later
real ``SnapshotView``.  Missing targets and invalid values remain explicit
invalid reports rather than being counted as zero error.  Persistence baseline
comparison is computed from the issue-time snapshot when available.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from math import fsum, isfinite
from typing import Any, Mapping, Sequence

import numpy as np

from .intrinsics import PREDICTION_SOURCES, SnapshotView, resolve_snapshot_ref
from .isa import MISSING, _copy_value


ActionId = str | int | None
AttributionKey = tuple[str | None, str | None, str, int, ActionId]


def _validate_action(action_id: ActionId) -> None:
    if action_id is not None and type(action_id) is not int and not (
        isinstance(action_id, str) and action_id
    ):
        raise ValueError("action_id must be an integer, nonempty string or None")


def _validate_origin(capability_id, capability_version, action_id) -> None:
    _validate_action(action_id)
    for name, value in (
        ("capability_id", capability_id),
        ("capability_version", capability_version),
    ):
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{name} must be a nonempty string or None")


def _frozen_vector(array: np.ndarray) -> np.ndarray:
    # An owning array with WRITEABLE=False can be made writeable again.
    return np.frombuffer(array.tobytes(), dtype=float).reshape(array.shape)


def _numeric_vector(value, name: str) -> np.ndarray:
    if value is MISSING:
        raise ValueError(f"{name} is missing")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not bool")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if array.ndim > 1:
        raise ValueError(f"{name} must be scalar or 1-D")
    array = array.reshape(-1)
    if not array.size:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _normalize_value(value, name: str):
    array = _numeric_vector(value, name)
    return float(array[0]) if array.size == 1 else _frozen_vector(array)


def _copy_maybe(value):
    if value is MISSING or value is None:
        return value
    if isinstance(value, np.ndarray):
        return _frozen_vector(np.asarray(value, dtype=float))
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_),
    ):
        return float(value)
    return _copy_value(value)


def _public_record(record):
    # Even read-only ndarrays have mutable shape/dtype metadata. Do not expose
    # the ledger's own array objects through return values or accessors.
    if (isinstance(record.predicted, np.ndarray)
            or isinstance(record.baseline, np.ndarray)
            or isinstance(getattr(record, "actual", None), np.ndarray)):
        return replace(record)
    return record


@dataclass(frozen=True)
class PendingPrediction:
    """One immutable prediction waiting for its due clock."""

    prediction_id: int
    issued_clock: int
    due_clock: int
    state_version: int
    source: str
    target: str
    predicted: Any
    baseline: Any = MISSING
    horizon: int = 1
    action_id: ActionId = None
    capability_id: str | None = None
    capability_version: str | None = None
    action_verified: bool = False
    # A legacy checkpoint omitted this field even for conditional forecasts.
    # Only an explicitly recorded None identifies an unconditional prediction.
    action_recorded: bool = True

    def __post_init__(self) -> None:
        if type(self.prediction_id) is not int or self.prediction_id < 1:
            raise ValueError("prediction_id must be a positive integer")
        for name in ("issued_clock", "due_clock", "state_version"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if self.due_clock != self.issued_clock + self.horizon:
            raise ValueError("due_clock must equal issued_clock + horizon")
        if not isinstance(self.source, str) or self.source not in PREDICTION_SOURCES:
            raise ValueError(f"unsupported prediction source: {self.source!r}")
        if not isinstance(self.target, str) or not self.target:
            raise ValueError("target must be a nonempty string")
        _validate_origin(self.capability_id, self.capability_version, self.action_id)
        if type(self.action_recorded) is not bool or (
            not self.action_recorded and self.action_id is not None
        ):
            raise ValueError("an unrecorded action cannot have an action_id")
        if type(self.action_verified) is not bool or (
            self.action_verified and (self.action_id is None or self.horizon == 1)
        ):
            raise ValueError("only multi-step action predictions can stay verified")
        object.__setattr__(
            self, "predicted", _normalize_value(self.predicted, "predicted"),
        )
        if self.baseline is not MISSING and self.baseline is not None:
            object.__setattr__(
                self, "baseline",
                _normalize_value(self.baseline, "baseline"),
            )
        elif self.baseline is None:
            object.__setattr__(self, "baseline", MISSING)


@dataclass(frozen=True)
class ResidualReport:
    """Outcome of settling one pending prediction."""

    prediction_id: int
    target: str
    issued_clock: int
    due_clock: int
    settled_clock: int
    source: str
    status: str
    predicted: Any = None
    actual: Any = None
    baseline: Any = None
    error: float | None = None
    baseline_error: float | None = None
    gain: float | None = None
    improved: bool | None = None
    reason: str | None = None
    action_id: ActionId = None
    capability_id: str | None = None
    capability_version: str | None = None

    @property
    def horizon(self) -> int:
        return self.due_clock - self.issued_clock

    @property
    def attribution_key(self) -> AttributionKey:
        return (self.capability_id, self.capability_version, self.target,
                self.horizon, self.action_id)

    def __post_init__(self) -> None:
        _validate_origin(self.capability_id, self.capability_version, self.action_id)
        if self.status not in ("settled", "invalid", "cancelled"):
            raise ValueError(f"unsupported residual status: {self.status!r}")
        for name in ("settled_clock",):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("error", "baseline_error", "gain"):
            value = getattr(self, name)
            if value is not None:
                if (
                    isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                ):
                    raise ValueError(f"{name} must be numeric or None")
                number = float(value)
                if not isfinite(number):
                    raise ValueError(f"{name} must be finite")
                if name in ("error", "baseline_error") and number < 0.0:
                    raise ValueError(f"{name} must be nonnegative")
                object.__setattr__(self, name, number)
        if self.improved is not None and not isinstance(
            self.improved, (bool, np.bool_),
        ):
            raise ValueError("improved must be bool or None")
        if self.status != "settled" and self.error is not None:
            raise ValueError("non-settled reports must not carry an error value")
        if self.status == "cancelled" and not self.reason:
            raise ValueError("cancelled reports require a reason")
        for name in ("predicted", "actual", "baseline"):
            object.__setattr__(
                self, name, _copy_maybe(getattr(self, name)),
            )


@dataclass(frozen=True)
class ResidualStats:
    """Each settled prediction counts once, each clock updates the EMA once."""

    count: int
    error_ema: float
    baseline_ema: float | None


def _frame_ema(previous, values, rate):
    if not values:
        return previous
    value = fsum(x / len(values) for x in values)
    return value if previous is None else (1.0 - rate) * previous + rate * value


def _update_stats(previous, reports, rate):
    return ResidualStats(
        count=(previous.count if previous else 0) + len(reports),
        error_ema=_frame_ema(
            previous.error_ema if previous else None,
            [r.error for r in reports], rate,
        ),
        baseline_ema=_frame_ema(
            previous.baseline_ema if previous else None,
            [r.baseline_error for r in reports if r.baseline_error is not None],
            rate,
        ),
    )


class ResidualTracker:
    """Issue, settle, cancel and summarize pending predictions."""

    def __init__(
        self,
        *,
        capacity: int = 256,
        max_pending: int = 128,
        ema_rate: float = 0.25,
    ) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        if (
            type(ema_rate) not in (int, float)
            or not isfinite(float(ema_rate))
            or not 0.0 < float(ema_rate) <= 1.0
        ):
            raise ValueError("ema_rate must be in (0, 1]")
        self.capacity = capacity
        self.max_pending = max_pending
        self.ema_rate = float(ema_rate)
        self._pending: list[PendingPrediction] = []
        self._reports: deque[ResidualReport] = deque(maxlen=capacity)
        self._next_id = 1
        self._error_ema: dict[str, float] = {}
        self._baseline_ema: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._attribution: dict[AttributionKey, ResidualStats] = {}

    @property
    def pending(self) -> tuple[PendingPrediction, ...]:
        return tuple(_public_record(item) for item in self._pending)

    @property
    def reports(self) -> tuple[ResidualReport, ...]:
        return tuple(_public_record(item) for item in self._reports)

    @property
    def latest(self) -> ResidualReport | None:
        return _public_record(self._reports[-1]) if self._reports else None

    def snapshot(self) -> dict[str, float]:
        return dict(self._error_ema)

    def attribution_snapshot(self) -> dict[AttributionKey, ResidualStats]:
        """Most recently settled origins, bounded by report capacity.

        Keys are (capability, version, target, horizon, first action).
        """
        return dict(self._attribution)

    def error_ema(self, target: str) -> float | None:
        return self._error_ema.get(target)

    def count(self, target: str) -> int:
        return int(self._counts.get(target, 0))

    @staticmethod
    def _report(record: PendingPrediction, clock: int, status: str, **kwargs):
        return ResidualReport(
            prediction_id=record.prediction_id,
            target=record.target,
            issued_clock=record.issued_clock,
            due_clock=record.due_clock,
            settled_clock=clock,
            source=record.source,
            status=status,
            predicted=record.predicted,
            baseline=record.baseline,
            action_id=record.action_id,
            capability_id=record.capability_id,
            capability_version=record.capability_version,
            **kwargs,
        )

    def _publish(self, issued: tuple[PendingPrediction, ...], clock: int) -> None:
        self._pending.extend(issued)
        excess = len(self._pending) - self.max_pending
        if excess > 0:
            # Under pressure, a tie between programs at the same clock must
            # not grant the last trigger preferential access to feedback.
            def rank(p):
                return (p.due_clock, p.issued_clock, p.capability_id or "",
                        p.capability_version or "", p.target, repr(p.action_id),
                        p.source, np.asarray(p.predicted, dtype=float).tobytes(),
                        p.prediction_id)
            victims = sorted(self._pending, key=rank)[:excess]
            ids = {p.prediction_id for p in victims}
            self._pending = [p for p in self._pending if p.prediction_id not in ids]
            self._reports.extend(self._report(
                p, clock, "cancelled", reason="pending_capacity",
            ) for p in victims)
        self._next_id += len(issued)

    def issue(
        self,
        staged_predictions: Sequence[Mapping[str, Any]],
        snapshot: SnapshotView,
    ) -> tuple[PendingPrediction, ...]:
        issued = self.validate_issue(staged_predictions, snapshot)
        self._publish(issued, snapshot.clock)
        return tuple(_public_record(item) for item in issued)

    def validate_issue(
        self,
        staged_predictions: Sequence[Mapping[str, Any]],
        snapshot: SnapshotView,
    ) -> tuple[PendingPrediction, ...]:
        """Preflight the entire batch without reserving IDs or evicting records."""
        if not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be a SnapshotView")
        if isinstance(staged_predictions, (str, bytes, Mapping)):
            raise TypeError("staged predictions must be a sequence")
        issued: list[PendingPrediction] = []
        for index, staged in enumerate(staged_predictions):
            if not isinstance(staged, Mapping):
                raise TypeError(
                    f"staged prediction {index} must be a mapping"
                )
            for name in (
                "target", "value", "source", "horizon", "clock", "state_version",
            ):
                if name not in staged:
                    raise ValueError(
                        f"staged prediction {index} missing {name!r}"
                    )
            if (
                type(staged["clock"]) is not int or staged["clock"] != snapshot.clock
                or type(staged["state_version"]) is not int
                or staged["state_version"] != snapshot.version
            ):
                raise ValueError(
                    "staged prediction clock/version does not match snapshot"
                )
            target = staged["target"]
            if not isinstance(target, str) or not target:
                raise ValueError("prediction target must be a nonempty string")
            source = staged["source"]
            if not isinstance(source, str) or source not in PREDICTION_SOURCES:
                raise ValueError(f"unsupported prediction source: {source!r}")
            horizon = staged["horizon"]
            if type(horizon) is not int or horizon < 1:
                raise ValueError("prediction horizon must be a positive integer")
            baseline = resolve_snapshot_ref(snapshot, target)
            if baseline is not MISSING:
                try:
                    baseline = _normalize_value(baseline, "baseline")
                except ValueError:
                    baseline = MISSING
            record = PendingPrediction(
                prediction_id=self._next_id + index,
                issued_clock=snapshot.clock,
                due_clock=snapshot.clock + horizon,
                state_version=snapshot.version,
                source=source,
                target=target,
                predicted=staged["value"],
                baseline=baseline,
                horizon=horizon,
                action_id=staged.get("action_id"),
                capability_id=staged.get("capability_id"),
                capability_version=staged.get("capability_version"),
            )
            issued.append(record)
        return tuple(issued)

    def _settle_one(
        self, record: PendingPrediction, snapshot: SnapshotView,
    ) -> ResidualReport:
        actual_raw = resolve_snapshot_ref(snapshot, record.target)
        if actual_raw is MISSING:
            return self._report(record, snapshot.clock, "invalid", reason="missing_target")
        try:
            predicted = _numeric_vector(record.predicted, "predicted")
            actual = _numeric_vector(actual_raw, "actual")
        except ValueError:
            return self._report(record, snapshot.clock, "invalid", reason="invalid_value")
        if predicted.size != actual.size:
            return self._report(
                record, snapshot.clock, "invalid",
                actual=_normalize_value(actual, "actual"),
                reason="shape_mismatch",
            )
        with np.errstate(over="ignore"):
            error = float(np.mean(np.abs(predicted - actual)))
        if not isfinite(error):
            return self._report(record, snapshot.clock, "invalid", reason="invalid_error")
        baseline_error = None
        gain = None
        improved = None
        if record.baseline is not MISSING and record.baseline is not None:
            try:
                baseline = _numeric_vector(record.baseline, "baseline")
            except ValueError:
                baseline = None
            if baseline is not None and baseline.size == actual.size:
                with np.errstate(over="ignore"):
                    baseline_error = float(np.mean(np.abs(baseline - actual)))
                if isfinite(baseline_error):
                    gain = baseline_error - error
                    improved = bool(gain > 0.0)
                else:
                    baseline_error = None
        return self._report(
            record, snapshot.clock, "settled",
            actual=_normalize_value(actual, "actual"),
            error=error,
            baseline_error=baseline_error,
            gain=gain,
            improved=improved,
        )

    def _record_stats(self, reports: Sequence[ResidualReport]) -> None:
        by_target = defaultdict(list)
        by_origin = defaultdict(list)
        for report in reports:
            if report.status == "settled":
                by_target[report.target].append(report)
                by_origin[report.attribution_key].append(report)
        for target, group in by_target.items():
            previous = ResidualStats(
                self._counts[target], self._error_ema[target],
                self._baseline_ema.get(target),
            ) if target in self._error_ema else None
            stats = _update_stats(previous, group, self.ema_rate)
            self._counts[target] = stats.count
            self._error_ema[target] = stats.error_ema
            if stats.baseline_ema is not None:
                self._baseline_ema[target] = stats.baseline_ema
        # Age by settlement time, breaking ties independently of trigger order.
        # Apply all updates before trimming so all origins see their own past.
        for key in sorted(by_origin, key=repr):
            self._attribution[key] = _update_stats(
                self._attribution.pop(key, None), by_origin[key], self.ema_rate,
            )
        while len(self._attribution) > self.capacity:
            del self._attribution[next(iter(self._attribution))]

    def settle(
        self, snapshot: SnapshotView, *, executed_action: ActionId = None,
    ) -> tuple[ResidualReport, ...]:
        """Use only the fact at the promised time on the executed trajectory.

        executed_action produced this snapshot. A conditional forecast refers
        to the *first* action after issue, even when it matures several steps
        later. Later actions cannot supply a missing first observation.
        """
        if not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be a SnapshotView")
        if type(snapshot.clock) is not int or snapshot.clock < 0:
            raise ValueError("snapshot clock must be a nonnegative integer")
        _validate_action(executed_action)
        if not self._pending:
            return ()
        clock = snapshot.clock
        pending = []
        reports = []
        for record in self._pending:
            if clock <= record.issued_clock:
                pending.append(record)
                continue
            reason = None
            if clock > record.due_clock:
                reason = "missed_due_clock"
            elif not record.action_recorded or (
                record.source == "candidate" and record.action_id is None
            ):
                reason = "action_unverified"
            elif record.action_id is not None and not record.action_verified:
                if clock != record.issued_clock + 1 or executed_action is None:
                    reason = "action_unverified"
                elif record.action_id != executed_action:
                    reason = "action_mismatch"
                elif clock < record.due_clock:
                    record = replace(record, action_verified=True)
            if reason:
                reports.append(self._report(record, clock, "cancelled", reason=reason))
            elif clock < record.due_clock:
                pending.append(record)
            else:
                reports.append(self._settle_one(record, snapshot))
        reports.sort(key=lambda item: (item.due_clock, item.prediction_id))
        self._record_stats(reports)
        self._pending = pending
        self._reports.extend(reports)
        return tuple(_public_record(item) for item in reports)

    def cancel_pending(
        self, reason: str = "episode_end", *, clock: int = 0,
    ) -> tuple[ResidualReport, ...]:
        if not isinstance(reason, str) or not reason:
            raise ValueError("cancel reason must be a nonempty string")
        if type(clock) is not int or clock < 0:
            raise ValueError("clock must be nonnegative")
        if not self._pending:
            return ()
        pending = sorted(
            self._pending,
            key=lambda item: (item.due_clock, item.prediction_id),
        )
        self._pending = []
        reports = tuple(
            self._report(item, clock, "cancelled", reason=reason)
            for item in pending
        )
        self._reports.extend(reports)
        return tuple(_public_record(item) for item in reports)

    def reset(self) -> None:
        self._pending.clear()
        self._reports.clear()
        self._next_id = 1
        self._error_ema.clear()
        self._baseline_ema.clear()
        self._counts.clear()
        self._attribution.clear()


__all__ = [
    "PendingPrediction",
    "ResidualReport",
    "ResidualStats",
    "ResidualTracker",
]
