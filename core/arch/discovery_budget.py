"""Share discovery work across targets without skipping factual validation."""
from dataclasses import dataclass


@dataclass
class _Usage:
    due: int = 0
    selected: int = 0
    proposed: int = 0
    explored: int = 0
    last_due: int = 0
    last_selected: int = 0
    residual: float = 0.
    progress: float = 0.
    priority: float = 0.

    def measure(self, learner):
        self.due += 1
        self.last_due = learner.clock
        # Compare losses on the same observations, independent of units.
        errors = [r.error for r in learner.history]
        baseline = [learner.loss(r.baseline, r.actual) for r in learner.history]
        scale = max(max(errors), max(baseline))
        remaining = sum(x / scale for x in errors)
        self.residual = remaining / (remaining + sum(x / scale for x in baseline))
        # Pending challengers have only seen facts since their proposal.
        # Align the tails and give one neutral window of prior evidence.
        total, count = 0., learner.window
        for paired in learner.increment.values():
            for error, (increment, _) in zip(reversed(errors), reversed(paired)):
                combined = error + (error - increment)
                if combined > 0:
                    total += increment / combined
                    count += 1
        self.progress = total / count
        self.priority = self.residual * (1. + self.progress)


class DiscoveryBudget:
    """Limit frontier expansions after a shared batch of target settlements."""
    def __init__(self, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("positive integer discovery limit required")
        self.limit = limit
        self._usage = {}
        self._contests = 0

    def discover(self, learners):
        """Call once per committed fact, with one learner per distinct target."""
        if any(learner.pending is not None for learner in learners.values()):
            raise RuntimeError("settle all predictions before allocating discovery work")
        if len({learner.target for learner in learners.values()}) != len(learners):
            raise ValueError("discovery targets must have distinct names")
        due = []
        for learner in learners.values():
            row = self._usage.setdefault(learner.target, _Usage())
            if learner.clock > row.last_due and learner.discovery_due():
                row.measure(learner)
                due.append((row, learner))
        if not due:
            return
        due.sort(key=lambda item: (-item[0].priority, item[0].last_selected))
        selected = due[:self.limit]
        if len(due) > self.limit:
            self._contests += 1
            # Reserve the last slot for the longest wait. With one slot,
            # alternate between exploiting progress and exploring.
            if self.limit > 1 or self._contests % 2 == 0:
                oldest = min(due[self.limit - 1:], key=lambda item: item[0].last_selected)
                oldest[0].explored += 1
                selected[-1] = oldest
        for row, learner in selected:
            before = learner.serial
            learner._discover()
            row.selected += 1
            row.last_selected = learner.clock
            row.proposed += learner.serial - before

    def report(self):
        return {name: vars(row).copy() for name, row in self._usage.items()}
