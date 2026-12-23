"""Share discovery work across targets without skipping factual validation."""
from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True)
class AdaptiveProposalConfig:
    """Spend fewer searches on a consistently accurate, verified predictor."""
    min_uses: int = 8
    min_positive_rate: float = .9
    max_loss_ratio: float = .1
    review_every: int = 4
    redistribute: bool = True
    regional: bool = False

    def __post_init__(self):
        for value in (self.min_uses, self.review_every):
            if type(value) is not int or value < 1:
                raise ValueError("positive integer proposal bounds required")
        for value in (self.min_positive_rate, self.max_loss_ratio):
            if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("invalid proposal threshold")
        if type(self.redistribute) is not bool:
            raise ValueError("redistribute must be boolean")
        if type(self.regional) is not bool:
            raise ValueError("regional must be boolean")

    def assess(self, learner):
        """Check only predictions issued before feedback on the current fit."""
        rows = learner.history
        if len(rows) < max(learner.window, self.min_uses):
            return "insufficient"
        key = rows[-1].issued_by
        if (key is None or key[0] != learner.archive.revision
                or any(r.issued_by != key or r.baseline_loss is None for r in rows)):
            return "insufficient"
        # A stable panel can earn deferral even when the leading member
        # changes. Every contributing version must still be active.
        sources = key[1] if len(key) == 2 else (key[1:],)
        active = {(r.rule_id, r.version) for r in learner.library.macro_rules()
                  if r.status == "active"}
        if not all(source in active for source in sources):
            return "inactive"
        plan = learner.regional_plan
        if self.regional and plan is not None and plan.step == learner.clock and plan.source == key:
            return "regional"
        # Do not overlook a failure between two scheduled search ticks.
        if any(r.error > 0 and r.error >= r.baseline_loss
               for r in list(rows)[-learner.interval:]):
            return "counterexample"
        if sum(r.error < r.baseline_loss for r in rows) / len(rows) < self.min_positive_rate:
            return "low_credit"
        # Normalize before summation. An occasional large error can cancel
        # throttling even if the rule wins on almost every observation.
        scale = max(max(r.error, r.baseline_loss) for r in rows)
        if not scale or fsum(r.error / scale for r in rows) > (
                self.max_loss_ratio * fsum(r.baseline_loss / scale for r in rows)):
            return "inaccurate"
        return "review" if learner.clock // learner.interval % self.review_every == 0 else "defer"


def spare_trials(learners):
    """At most one extra local trial per uncertain target, on the same tick."""
    spare = 0
    eligible = []
    for m in learners:
        if not (m.proposal_config and m.proposal_config.redistribute and m.search_opportunity()):
            continue
        state = m.proposal_config.assess(m)
        if state == "defer":
            spare += min(m.trials, m.available_slots())
        elif state not in ("review", "regional") and m.available_slots() > m.trials:
            eligible.append(m)
    if not spare:
        return set()
    # Rotate equally eligible targets by the last time they received a slot.
    eligible.sort(key=lambda m: m.proposal_stats["last_bonus"])
    return set(eligible[:spare])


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
