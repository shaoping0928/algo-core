"""Pending prediction ledger and residual settlement for ISA programs.

Predictions are frozen when issued and settled exactly once against a later
real ``SnapshotView``.  Missing targets and invalid values remain explicit
invalid reports rather than being counted as zero error.  Persistence baseline
comparison is computed from the issue-time snapshot when available.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Mapping, Sequence

import numpy as np

from .intrinsics import PREDICTION_SOURCES, SnapshotView, resolve_snapshot_ref
from .isa import MISSING, _copy_value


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
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _normalize_value(value, name: str):
    array = _numeric_vector(value, name)
    return float(array[0]) if array.size == 1 else array.copy()


def _copy_maybe(value):
    if value is MISSING or value is None:
        return value
    if isinstance(value, np.ndarray):
        return value.astype(float, copy=True)
    if type(value) in (int, float, np.integer, np.floating) and not isinstance(
        value, (bool, np.bool_),
    ):
        return float(value)
    return _copy_value(value)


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

    def __post_init__(self) -> None:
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
                    or type(value) not in (int, float, np.integer, np.floating)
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

    @property
    def pending(self) -> tuple[PendingPrediction, ...]:
        return tuple(self._pending)

    @property
    def reports(self) -> tuple[ResidualReport, ...]:
        return tuple(self._reports)

    @property
    def latest(self) -> ResidualReport | None:
        return self._reports[-1] if self._reports else None

    def snapshot(self) -> dict[str, float]:
        return dict(self._error_ema)

    def error_ema(self, target: str) -> float | None:
        return self._error_ema.get(target)

    def count(self, target: str) -> int:
        return int(self._counts.get(target, 0))

    def _append_report(self, report: ResidualReport) -> ResidualReport:
        self._reports.append(report)
        return report

    def _evict_for_capacity(self, clock: int) -> None:
        if len(self._pending) < self.max_pending:
            return
        victim = min(
            self._pending,
            key=lambda item: (item.due_clock, item.prediction_id),
        )
        self._pending = [item for item in self._pending if item is not victim]
        self._append_report(ResidualReport(
            prediction_id=victim.prediction_id,
            target=victim.target,
            issued_clock=victim.issued_clock,
            due_clock=victim.due_clock,
            settled_clock=clock,
            source=victim.source,
            status="cancelled",
            predicted=victim.predicted,
            baseline=victim.baseline,
            reason="pending_capacity",
        ))

    def issue(
        self,
        staged_predictions: Sequence[Mapping[str, Any]],
        snapshot: SnapshotView,
    ) -> tuple[PendingPrediction, ...]:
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
            if staged["clock"] != snapshot.clock or (
                staged["state_version"] != snapshot.version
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
            self._evict_for_capacity(snapshot.clock)
            record = PendingPrediction(
                prediction_id=self._next_id,
                issued_clock=snapshot.clock,
                due_clock=snapshot.clock + horizon,
                state_version=snapshot.version,
                source=source,
                target=target,
                predicted=staged["value"],
                baseline=baseline,
                horizon=horizon,
            )
            self._next_id += 1
            self._pending.append(record)
            issued.append(record)
        return tuple(issued)

    def _settle_one(
        self, record: PendingPrediction, snapshot: SnapshotView,
    ) -> ResidualReport:
        actual_raw = resolve_snapshot_ref(snapshot, record.target)
        base = dict(
            prediction_id=record.prediction_id,
            target=record.target,
            issued_clock=record.issued_clock,
            due_clock=record.due_clock,
            settled_clock=snapshot.clock,
            source=record.source,
            predicted=_copy_maybe(record.predicted),
            baseline=_copy_maybe(record.baseline),
        )
        if actual_raw is MISSING:
            return self._append_report(ResidualReport(
                **base,
                status="invalid",
                reason="missing_target",
            ))
        try:
            predicted = _numeric_vector(record.predicted, "predicted")
            actual = _numeric_vector(actual_raw, "actual")
        except ValueError:
            return self._append_report(ResidualReport(
                **base,
                status="invalid",
                actual=_copy_maybe(actual_raw),
                reason="invalid_value",
            ))
        if predicted.size != actual.size:
            return self._append_report(ResidualReport(
                **base,
                status="invalid",
                actual=_normalize_value(actual, "actual"),
                reason="shape_mismatch",
            ))
        error = float(np.mean(np.abs(predicted - actual)))
        baseline_error = None
        gain = None
        improved = None
        if record.baseline is not MISSING and record.baseline is not None:
            try:
                baseline = _numeric_vector(record.baseline, "baseline")
            except ValueError:
                baseline = None
            if baseline is not None and baseline.size == actual.size:
                baseline_error = float(np.mean(np.abs(baseline - actual)))
                gain = baseline_error - error
                improved = bool(gain > 0.0)
        rate = self.ema_rate
        count = self._counts.get(record.target, 0) + 1
        self._counts[record.target] = count
        previous = self._error_ema.get(record.target)
        self._error_ema[record.target] = (
            error if previous is None
            else (1.0 - rate) * previous + rate * error
        )
        if baseline_error is not None:
            previous_base = self._baseline_ema.get(record.target)
            self._baseline_ema[record.target] = (
                baseline_error if previous_base is None
                else (1.0 - rate) * previous_base + rate * baseline_error
            )
        return self._append_report(ResidualReport(
            **base,
            status="settled",
            actual=_normalize_value(actual, "actual"),
            error=error,
            baseline_error=baseline_error,
            gain=gain,
            improved=improved,
        ))

    def settle(self, snapshot: SnapshotView) -> tuple[ResidualReport, ...]:
        if not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be a SnapshotView")
        if type(snapshot.clock) is not int or snapshot.clock < 0:
            raise ValueError("snapshot clock must be a nonnegative integer")
        due = sorted(
            (
                item for item in self._pending
                if item.due_clock <= snapshot.clock
            ),
            key=lambda item: (item.due_clock, item.prediction_id),
        )
        if not due:
            return ()
        due_ids = {item.prediction_id for item in due}
        self._pending = [
            item for item in self._pending if item.prediction_id not in due_ids
        ]
        return tuple(self._settle_one(item, snapshot) for item in due)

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
        reports = []
        for item in pending:
            reports.append(self._append_report(ResidualReport(
                prediction_id=item.prediction_id,
                target=item.target,
                issued_clock=item.issued_clock,
                due_clock=item.due_clock,
                settled_clock=clock,
                source=item.source,
                status="cancelled",
                predicted=item.predicted,
                baseline=item.baseline,
                reason=reason,
            )))
        return tuple(reports)

    def reset(self) -> None:
        self._pending.clear()
        self._reports.clear()
        self._next_id = 1
        self._error_ema.clear()
        self._baseline_ema.clear()
        self._counts.clear()


__all__ = [
    "PendingPrediction",
    "ResidualReport",
    "ResidualTracker",
]
