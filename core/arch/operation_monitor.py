"""Audit observed prediction gains of internal operations on committed frames.

The source learners have already settled their own forecasts. This reader
never calls them or assigns action value to a prediction improvement.
"""
from collections import Counter
from dataclasses import dataclass
from math import isfinite

from .transition_kernel import TransitionResult, TransitionSpec, TransitionState


@dataclass(frozen=True)
class _RecordedOperation:
    """Copy an executed operation's output into the trace without re-executing it."""
    spec: TransitionSpec
    outputs: dict

    def apply(self, state):
        return TransitionResult(True, state.with_values(self.outputs), outputs=self.outputs)


class OperationMonitor:
    def __init__(self, kernel):
        self.kernel = kernel
        self._last = None
        self.frames = 0
        self._counts = {
            "world_rule": Counter(forecast_frames=0, selected_frames=0, frame_gain_sum=0.),
            "register_read": Counter(decisions=0, other=0),
            "stage_recall": Counter(queries=0, unconfirmed=0),
        }

    def _record(self, name, action, inputs, outputs, gain):
        if gain is None or not isfinite(gain):
            self._counts[name]["unscored"] += 1
            return
        episode, step = self._last
        spec = TransitionSpec("operation." + name, inputs=tuple(inputs), outputs=tuple(outputs))
        self.kernel.run(_RecordedOperation(spec, outputs), TransitionState(inputs),
                        metadata=dict(episode=episode, step=step, action=action))
        self.kernel.observe_feedback(self.kernel.episodes[-1].episode_id, float(gain))
        self._counts[name]["count"] += 1

    def observe(self, episode, step, info):
        position = int(episode), int(step)
        if self._last is not None and position <= self._last:
            return False
        self._last = position
        self.frames += 1
        action = info.get("action", (info.get("search_feedback") or {}).get("action"))
        rules = info.get("rule_feedback")
        if rules:
            counts = self._counts["world_rule"]
            counts["forecast_frames"] += 1
            counts["selected_frames"] += int(bool(rules["selected"]))
            # Frame MSE averages all coordinates, including unchanged ones.
            counts["frame_gain_sum"] += float(rules["baseline_mse"] - rules["mse"])
            for coord, row in rules["selected"].items():
                self._record("world_rule", action,
                             dict(coordinate=int(coord), expression=row["expression"], baseline=row["baseline"]),
                             dict(prediction=row["prediction"]), row["gain"])

        event = info.get("register_step")
        if event is not None and event.before == position:
            counts = self._counts["register_read"]
            counts["decisions"] += 1
            # A write or bypass can carry a placeholder zero. A paired
            # read has no separately identified one-step contribution.
            trace = event.operation_trace
            if (len(trace) == 1 and trace[0].kind in ("read", "merge")
                    and event.read and not event.second_read
                    and event.source is not None and 0 <= event.source < step):
                self._record("register_read", action,
                             dict(kind=trace[0].kind, slots=trace[0].slots, source=event.source),
                             dict(read=event.read), info.get("register_self_supervised_gain"))
            else:
                counts["other"] += 1

        audit = info.get("stage_recall_audit")
        if audit is not None:
            counts = self._counts["stage_recall"]
            counts["queries"] += 1
            # The audit may also score shadow forecasts. Require a path
            # actually used to score the executed action, not a sibling.
            path = info.get("stage_recall", {}).get(action) if action is not None else None
            if path and audit.get("applied") and not audit.get("skipped"):
                self._record("stage_recall", action, dict(source=audit.get("source", "exact")),
                             dict(path=tuple(path)), audit["baseline_loss"] - audit["prediction_loss"])
            else:
                counts["unconfirmed"] += 1
        return True

    def report(self):
        result = dict(frames=self.frames)
        for name, counts in self._counts.items():
            n = counts["count"]
            stats = self.kernel.stats("operation." + name) if n else None
            result[name] = dict(counts, count=n, unscored=counts["unscored"],
                                gain_sum=stats.gain_sum if n else 0.,
                                positive=stats.positive if n else 0,
                                negative=stats.negative if n else 0, zero=stats.zero if n else 0,
                                mean_gain=stats.mean_gain if n else None)
        return result
