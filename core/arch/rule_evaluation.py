"""Bounded, prequential evidence for a rule's right to replace a prediction.

An opportunity is one factual step, shared by all proposals made before the
observation. Store outcomes as bit sets, never the observed values or addresses.
The comparator can also abstain. Such trials must not authorize replacing an
actual prediction, or vice versa.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrialWindow:
    step: int = 0
    wins: int = 0
    losses: int = 0
    matched: int = 0
    unopposed: int = 0
    # Local equality classes of the frozen outputs, renumbered at every step.
    # Neutral votes matter too: they can break a tie or force an abstention.
    groups: tuple[int, ...] = ()

    def at(self, step, width):
        shift = step - self.step
        if shift == 0:
            return self
        if shift >= width:
            return TrialWindow(step)
        mask = (1 << width) - 1
        return TrialWindow(step, (self.wins << shift) & mask,
                           (self.losses << shift) & mask,
                           (self.matched << shift) & mask,
                           (self.unopposed << shift) & mask,
                           tuple((s << shift) & mask for s in self.groups))

    def record(self, step, width, gain, matched, unopposed, group=0):
        old = self.at(step, width)
        groups = list(old.groups)
        if group >= len(groups):
            groups.extend([0] * (group + 1 - len(groups)))
        groups[group] |= 1
        return TrialWindow(step, old.wins | int(gain > 0), old.losses | int(gain < 0),
                           old.matched | int(matched), old.unopposed | int(unopposed),
                           tuple(groups))


@dataclass(frozen=True)
class UsageReview:
    wins: int
    losses: int
    extra_wins: int
    extra_losses: int
    admitted: bool


def review_usage(windows, *, step, width, conditional, unopposed, confirmations,
                 arbitrate=None, independent=False):
    """Greedily replay the effect of adding each scope to the accepted set.

    Rank scopes by standalone paired gain. A scope must also earn its place on
    uncovered observations and on conflicts. Rebuild from the current library
    so removing one rule can restore a substitute. Reuse the current arbiter
    on factual votes, without re-reading past records or generating new votes.
    """
    candidates = []
    for key, history in windows:
        recent = history.at(step, width)
        available = recent.unopposed if unopposed else ~recent.unopposed
        for condition in ((False, True) if conditional else (None,)):
            scope = available
            if condition is not None:
                scope &= recent.matched if condition else ~recent.matched
            wins, losses = recent.wins & scope, recent.losses & scope
            groups = tuple(g & scope for g in recent.groups)
            if any(groups):
                candidates.append((key, condition, wins, losses, groups))

    def rank(entry):
        wins, losses = entry[2].bit_count(), entry[3].bit_count()
        return wins - losses, -losses

    review = {}
    accepted, by_group = [], {}
    covered = conflicts = correct = incorrect = 0
    for key, condition, wins, losses, groups in sorted(candidates, key=rank, reverse=True):
        # On new positions the comparator is the baseline. Unanimous overlap
        # changes nothing. Only conflicting positions require a new decision.
        different = 0
        for i, votes in enumerate(groups):
            different |= votes & (conflicts | (covered & ~by_group.get(i, 0)))
        new_correct = correct | (wins & ~covered)
        new_incorrect = incorrect | (losses & ~covered)
        if different:
            new_correct &= ~different
            new_incorrect &= ~different
            # An unresolved conflict reverts to the baseline (zero gain).
            if arbitrate is not None:
                remaining = different
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    ballot = []
                    for path, w, l, classes in (*accepted, (key, wins, losses, groups)):
                        for i, mask in enumerate(classes):
                            if mask & bit:
                                ballot.append((path, i, (w & bit) - (l & bit)))
                                break
                    winner = arbitrate(ballot)
                    if winner is not None:
                        if winner[2] > 0:
                            new_correct |= bit
                        elif winner[2] < 0:
                            new_incorrect |= bit
        added = (new_correct & ~correct).bit_count() + (incorrect & ~new_incorrect).bit_count()
        harmed = (correct & ~new_correct).bit_count() + (new_incorrect & ~incorrect).bit_count()
        admitted = added - harmed >= confirmations
        review[key, condition] = UsageReview(wins.bit_count(), losses.bit_count(),
                                             added, harmed, admitted)
        if admitted and not independent:
            accepted.append((key, wins, losses, groups))
            correct, incorrect = new_correct, new_incorrect
            conflicts |= different
            for i, votes in enumerate(groups):
                covered |= votes
                by_group[i] = by_group.get(i, 0) | votes
    return review
