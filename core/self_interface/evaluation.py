"""Shadow diagnostic aggregation shared by normal and review evaluation.

Normal ``evaluate(details=True)`` and paired/control review paths both run the
self-interface lifecycle on an isolated shadow interface and aggregate only
bounded counters/statistics.  No shadow state is ever written back to the
source interface.
"""
from __future__ import annotations

from threading import Lock
from typing import Any, Mapping

from .residual import ResidualReport


def new_shadow_diagnostic() -> dict[str, Any]:
    return {
        "worlds": 0,
        "steps": 0,
        "triggered": 0,
        "failed": 0,
        "issued_predictions": 0,
        "committed_attributes": 0,
        "reports": 0,
        "settled_predictions": 0,
        "valid_predictions": 0,
        "improved_predictions": 0,
        "invalid_predictions": 0,
        "cancelled_predictions": 0,
        "error_sum": 0.0,
        "baseline_error_count": 0,
        "baseline_error_sum": 0.0,
        "gain_count": 0,
        "gain_sum": 0.0,
        "control_selected": 0,
        "control_receipts": 0,
        "graph_receipts": 0,
        "audit_events": 0,
        "failure_samples": [],
    }


def record_shadow_reports(
    diagnostic: dict[str, Any] | None,
    reports,
) -> None:
    if diagnostic is None:
        return
    for report in reports:
        if not isinstance(report, ResidualReport):
            raise TypeError("reports must contain ResidualReport entries")
        diagnostic["reports"] += 1
        if report.status == "settled":
            diagnostic["settled_predictions"] += 1
            if report.error is not None:
                diagnostic["valid_predictions"] += 1
                diagnostic["error_sum"] += float(report.error)
                if report.improved:
                    diagnostic["improved_predictions"] += 1
            if report.baseline_error is not None:
                diagnostic["baseline_error_count"] += 1
                diagnostic["baseline_error_sum"] += float(report.baseline_error)
            if report.gain is not None:
                diagnostic["gain_count"] += 1
                diagnostic["gain_sum"] += float(report.gain)
        elif report.status == "invalid":
            diagnostic["invalid_predictions"] += 1
        elif report.status == "cancelled":
            diagnostic["cancelled_predictions"] += 1


_SUM_KEYS = (
    "worlds", "steps", "triggered", "failed", "issued_predictions",
    "committed_attributes", "reports", "settled_predictions",
    "valid_predictions", "improved_predictions", "invalid_predictions",
    "cancelled_predictions", "baseline_error_count", "gain_count",
    "control_selected", "control_receipts", "graph_receipts", "audit_events",
)
_FLOAT_KEYS = ("error_sum", "baseline_error_sum", "gain_sum")


def merge_shadow_diagnostic(
    target: dict[str, Any],
    source: Mapping[str, Any],
    *,
    max_failure_samples: int = 4,
) -> None:
    if not isinstance(target, dict) or not isinstance(source, Mapping):
        raise TypeError("shadow diagnostics must be mappings")
    for key in _SUM_KEYS:
        target[key] += int(source.get(key, 0))
    for key in _FLOAT_KEYS:
        target[key] += float(source.get(key, 0.0))
    samples = target.setdefault("failure_samples", [])
    for sample in source.get("failure_samples", ()):
        if len(samples) >= max_failure_samples:
            break
        pair = tuple(sample)
        if len(pair) != 2:
            continue
        samples.append((str(pair[0]), str(pair[1])))


def shadow_diagnostic_summary(diagnostic: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(diagnostic, Mapping):
        raise TypeError("diagnostic must be a mapping")
    valid = int(diagnostic.get("valid_predictions", 0))
    baseline_count = int(diagnostic.get("baseline_error_count", 0))
    gain_count = int(diagnostic.get("gain_count", 0))
    return {
        "mode": "shadow",
        "worlds": int(diagnostic.get("worlds", 0)),
        "steps": int(diagnostic.get("steps", 0)),
        "triggered": int(diagnostic.get("triggered", 0)),
        "failures": int(diagnostic.get("failed", 0)),
        "failure_samples": list(diagnostic.get("failure_samples", ())),
        "issued_predictions": int(diagnostic.get("issued_predictions", 0)),
        "committed_attributes": int(diagnostic.get("committed_attributes", 0)),
        "reports": int(diagnostic.get("reports", 0)),
        "settled_predictions": int(diagnostic.get("settled_predictions", 0)),
        "valid_predictions": valid,
        "improved_predictions": int(diagnostic.get("improved_predictions", 0)),
        "improved_rate": (
            int(diagnostic.get("improved_predictions", 0)) / valid
            if valid else 0.0
        ),
        "invalid_predictions": int(diagnostic.get("invalid_predictions", 0)),
        "cancelled_predictions": int(diagnostic.get("cancelled_predictions", 0)),
        "mean_error": (
            float(diagnostic.get("error_sum", 0.0)) / valid
            if valid else 0.0
        ),
        "mean_baseline_error": (
            float(diagnostic.get("baseline_error_sum", 0.0)) / baseline_count
            if baseline_count else 0.0
        ),
        "mean_gain": (
            float(diagnostic.get("gain_sum", 0.0)) / gain_count
            if gain_count else 0.0
        ),
        "control_selected": int(diagnostic.get("control_selected", 0)),
        "control_receipts": int(diagnostic.get("control_receipts", 0)),
        "graph_receipts": int(diagnostic.get("graph_receipts", 0)),
        "audit_events": int(diagnostic.get("audit_events", 0)),
    }


class ReviewShadowCollector:
    """Thread-safe aggregator for review/paired shadow diagnostics."""

    def __init__(self) -> None:
        self._diagnostic = new_shadow_diagnostic()
        self._lock = Lock()
        self._calls = 0

    def merge(self, diagnostic: Mapping[str, Any]) -> None:
        with self._lock:
            merge_shadow_diagnostic(self._diagnostic, diagnostic)
            self._calls += 1

    @property
    def has_activity(self) -> bool:
        with self._lock:
            return self._calls > 0 and self._diagnostic["steps"] > 0

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return shadow_diagnostic_summary(self._diagnostic)


__all__ = [
    "ReviewShadowCollector",
    "merge_shadow_diagnostic",
    "new_shadow_diagnostic",
    "record_shadow_reports",
    "shadow_diagnostic_summary",
]
