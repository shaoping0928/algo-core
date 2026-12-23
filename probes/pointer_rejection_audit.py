"""Read-only follow-up of rejected pointer paths on later observations."""
from collections import Counter, OrderedDict
from dataclasses import asdict
from itertools import islice

from core.arch.rule_demand import same_symbol


class PointerRejectionAudit:
    """Probe a rotating sample until re-entry or expiry, without casting votes.

    Admission follows rejection order. Full queues skip surplus paths so a burst
    of new proposals cannot starve earlier ones. A repeated rejection does not
    renew a slot. Counts are path trials, not distinct positions or the effect
    of deploying an ensemble. Compare with the actual issued prediction.
    """

    def __init__(self, capacity=96, probes=4, horizon=128):
        if any(type(n) is not int or n < 1 for n in (capacity, probes, horizon)):
            raise ValueError("positive integer audit budgets required")
        self.capacity, self.probes, self.horizon = capacity, probes, horizon
        self._queue = OrderedDict()  # path -> step rejected
        self._results = {}  # resolved, corrections and harms for each open interval
        self._closed = Counter(unresolved=0, neutral=0, positive=0, negative=0)
        self._counts = Counter(
            steps=0, queued=0, skipped_capacity=0, skipped_link=0, readmitted=0,
            expired=0, overflow_steps=0, skipped_steps=0, attempts=0, resolved=0, hits=0,
            agreements=0, corrections=0, harms=0, both_wrong=0,
            reserve_overlap=0, reserve_corrections=0, reserve_harms=0,
        )
        self._examples = {}
        self._pending = None

    def forecast(self, snapshot, prediction):
        """Freeze a bounded set of answers before the real outcome arrives."""
        if self._pending is not None:
            raise RuntimeError("settle the previous audit first")
        trials = []
        # A skipped read ages the queue without attempting or rotating a path.
        if not snapshot.overflow and not snapshot.skipped:
            for path in islice(self._queue, self.probes):
                # Self-contained paths use only the frozen index and context.
                trial = snapshot.resolve(path)
                trials.append((path, None if trial is None else trial.value,
                               path in snapshot.recalled))
        self._pending = prediction, trials, snapshot.overflow, snapshot.skipped

    def settle(self, actual, rejected, resident):
        """Settle old forecasts first, then update the queue for the next step."""
        if self._pending is None:
            raise RuntimeError("a forecast is required before audit settlement")
        if actual is None:
            raise ValueError("expected an observed outcome")
        prediction, trials, overflow, skipped = self._pending
        counts = self._counts
        counts["steps"] += 1
        step = counts["steps"]
        counts["overflow_steps"] += int(overflow)
        counts["skipped_steps"] += int(skipped)
        counts["attempts"] += len(trials)
        issued_hit = bool(same_symbol(prediction, actual))
        for path, value, recalled in trials:
            self._queue.move_to_end(path)
            if value is None:
                continue
            hit = bool(same_symbol(value, actual))
            counts["resolved"] += 1
            self._results[path]["resolved"] += 1
            counts["hits"] += hit
            counts["agreements"] += int(same_symbol(value, prediction))
            counts["reserve_overlap"] += recalled
            if hit == issued_hit:
                counts["both_wrong"] += not hit
                continue
            kind = "corrections" if hit else "harms"
            counts[kind] += 1
            self._results[path][kind] += 1
            if recalled:
                counts["reserve_" + kind] += 1
            if kind not in self._examples:
                self._examples[kind] = dict(path=asdict(path), rejected=self._queue[path],
                                            trialled=step, reserve=recalled)

        for path, born in tuple(self._queue.items()):
            if path in resident:
                reason = "readmitted"
            elif step - born >= self.horizon:
                reason = "expired"
            else:
                continue
            counts[reason] += 1
            del self._queue[path]
            results = self._results.pop(path)
            net = results["corrections"] - results["harms"]
            group = ("unresolved" if not results["resolved"] else
                     "positive" if net > 0 else "negative" if net < 0 else "neutral")
            self._closed[group] += 1
            if group == "positive" and net > self._examples.get("best_interval", {}).get("net_gain", 0):
                self._examples["best_interval"] = dict(
                    path=asdict(path), rejected=born, closed=step, reason=reason, net_gain=net,
                    resolved=results["resolved"], corrections=results["corrections"], harms=results["harms"])
        for path in rejected:
            if path in resident or path in self._queue:
                continue
            # Resolving a live concept link may consult the relay search policy.
            # PointerFormula already prohibits links on nested operands.
            if path.link is not None:
                counts["skipped_link"] += 1
            elif len(self._queue) >= self.capacity:
                counts["skipped_capacity"] += 1
            else:
                self._queue[path] = step
                self._results[path] = Counter()
                counts["queued"] += 1
        self._pending = None

    def report(self):
        return dict(self._counts, tracked=len(self._queue),
                    net_gain=self._counts["corrections"] - self._counts["harms"],
                    closed_intervals=dict(self._closed), examples=dict(self._examples),
                    capacity=self.capacity, probes=self.probes, horizon=self.horizon)
