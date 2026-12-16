"""Compare write policies on later factual outcomes without assigning shadow credit."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, replace
from math import sqrt
from typing import TYPE_CHECKING

from .register_feedback import _episodes

if TYPE_CHECKING:
    from .decision_registers import DecisionRegisters


@dataclass
class OperationChanges:
    """Paired greedy decisions with the same accumulation setting."""
    steps: int = 0
    retained_changed: int = 0
    reads_changed: int = 0
    empty_before: int = 0
    empty_after: int = 0
    double_before: int = 0
    double_after: int = 0

    def observe(self, old, new, contents):
        self.steps += 1
        self.empty_before += not old.read
        self.empty_after += not new.read
        self.double_before += bool(old.second_read)
        self.double_after += bool(new.second_read)
        self.reads_changed += (old.read, old.second_read) != (new.read, new.second_read)
        for slots, event in zip(contents, (old, new)):
            if event.written:
                slots[event.before[1]] = event.payload
            for index in tuple(slots):
                if index not in event.retained:
                    del slots[index]
        self.retained_changed += old.retained != new.retained or contents[0] != contents[1]


@dataclass(frozen=True)
class AccumulationReport:
    fit_episodes: int = 0
    test_episodes: int = 0
    compared: int = 0
    raw_error: float = 0.
    merged_error: float = 0.
    gain: float = 0.
    standard_error: float = 0.
    accepted: bool = False
    trained_through: int | None = None
    tested_through: int | None = None
    changes: OperationChanges | None = None


@dataclass
class _FirstEpisode:
    """Sufficient counts if only a single new episode arrives in this fit."""
    through: int
    prior: dict = field(default_factory=dict)
    tables: tuple[dict, dict] = field(default_factory=lambda: ({}, {}))
    changes: OperationChanges | None = None


@dataclass(frozen=True)
class PendingPolicy:
    policy: DecisionRegisters
    through: int
    episodes: int
    first: _FirstEpisode | None = None


def _compare(raw, merged, episodes, reward, fit_count, incumbent=None, first=None):
    """Prequential squared error at the same query and executed action.

    Equal readings can still have different conditional outcomes under the
    two policies. Keep separate tables and a common no-read fallback.
    Only earlier episodes may supply labels. Drop all tables after review.
    """
    # The first episode has no prior labels and therefore zero scored loss.
    # Copy saved aggregates so a failed review can be retried safely.
    resume = first is not None and bool(first.prior)
    prior = first.prior.copy() if resume else {}
    tables = tuple(t.copy() for t in first.tables) if resume else ({}, {})
    gains = [0.] if resume else []
    errors = [0., 0.]
    compared = 0
    changes = copy(first.changes) if resume else (OperationChanges() if incumbent is not None else None)
    for episode in episodes:
        sessions = [m.episode(episode[0].episode) for m in (raw, merged)]
        if incumbent is not None:
            previous = incumbent.episode(episode[0].episode)
            index = int(incumbent.accumulation_enabled)
            contents = ({}, {})
        pending = []
        loss = [0., 0.]
        for row in episode:
            events = [s.decide(row.state)[1] for s in sessions]
            if changes is not None:
                changes.observe(previous.decide(row.state)[1], events[index], contents)
            context = events[0].query, row.action
            keys = [(context, tuple(sorted((e.read, e.second_read)))) for e in events]
            y = reward(row.signal)
            if context in prior:
                total, n = prior[context]
                for i, key in enumerate(keys):
                    subtotal, count = tables[i].get(key, (0., 0))
                    pred = (subtotal + total / n) / (count + 1)
                    loss[i] += (y - pred) ** 2
                compared += 1
            pending.append((context, keys, y))
        for context, keys, y in pending:
            for table, key in ((prior, context), (tables[0], keys[0]), (tables[1], keys[1])):
                total, n = table.get(key, (0., 0))
                table[key] = total + y, n + 1
        errors[0] += loss[0]
        errors[1] += loss[1]
        gains.append(loss[0] - loss[1])
    if first is not None and not resume:
        first.prior, first.tables, first.changes = prior, tables, changes
    n = len(gains)
    gain = sum(gains) / n if n else 0.
    se = sqrt(sum((x - gain)**2 for x in gains) / (n * (n-1))) if n > 1 else 0.
    return AccumulationReport(fit_count, n, compared, *errors, gain, se,
                              n > 1 and gain > se, changes=changes)


def _prefix_policy(registers, value, episodes):
    """Fit a disposable, prefix-only operating policy. Never reuse full-fit weights."""
    prefix = [row for ep in episodes for row in ep]
    config = replace(registers.config, validate_accumulation=False, rolling_validation=False)
    merged = type(registers)(config, registers.axes, registers.quadratic,
                             action_space=registers.action_space)
    head = copy(value)
    head.state_map = merged
    head.weights = head.target_weights = head.pain_weights = None
    head.state_mean = head.state_std = None
    head.fit(prefix)
    merged.review(head, prefix)
    return merged


def _score(merged, episodes, reward, fit_count, incumbent=None, first=None):
    raw = copy(merged)
    raw.config = replace(merged.config, accumulate=False)
    return _compare(raw, merged, episodes, reward, fit_count, incumbent, first)


def _complete(rows):
    return [ep for _, ep in _episodes(rows) if ep and
            all("register_step" in row.state.info for row in ep)]


def validate_accumulation(registers, value, rows):
    episodes = _complete(rows)
    cut = len(episodes) // 2
    if not cut or len(episodes) - cut < 2:
        return AccumulationReport()
    merged = _prefix_policy(registers, value, episodes[:cut])
    return _score(merged, episodes[cut:], value._reward, cut)


def _snapshot(registers):
    # Review replaces the operating tables instead of mutating them. The
    # common-query intersection is the exception during live collection.
    policy = copy(registers)
    policy.common = copy(registers.common)
    policy.active_policy = policy.pending_policy = None
    policy.accumulation_report = None
    policy.value_graph = None
    policy.value_report = {}
    policy.feedback_support = set()
    policy.config = replace(registers.config, validate_accumulation=False, rolling_validation=False)
    return policy


def review_rolling(registers, value, rows):
    """Promote the exact operating tables tested on subsequent episodes.

    The current full fit is eligible only on a future review. The active
    policy is used by both live sessions and external Q reinterpretation.
    """
    episodes = _complete(rows)
    if not episodes:
        return
    candidate = registers.pending_policy
    if candidate is None:
        cut = len(episodes) // 2
        if cut and len(episodes) - cut >= 2:
            candidate = PendingPolicy(_prefix_policy(registers, value, episodes[:cut]),
                                      episodes[cut-1][0].episode, cut)
    if candidate is not None:
        first = candidate.first
        cutoff = first.through if first else candidate.through
        fresh = [ep for ep in episodes if ep[0].episode > cutoff]
        if not fresh:
            return
        if first is None and len(fresh) == 1:
            first = _FirstEpisode(fresh[0][0].episode)
        report = _score(candidate.policy, fresh, value._reward, candidate.episodes,
                        registers.active_policy, first)
        if report.test_episodes < 2:
            registers.pending_policy = replace(candidate, first=first)
            return
        active = copy(candidate.policy)
        active.config = registers.config
        active.version = registers.version
        active.accumulation_report = replace(report, trained_through=candidate.through,
                                              tested_through=fresh[-1][0].episode)
        registers.active_policy = active
        registers.accumulation_report = active.accumulation_report
    # Even partial episodes can affect the full factual fit. Fence them out.
    registers.pending_policy = PendingPolicy(_snapshot(registers),
                                             max(r.episode for r in rows), len(episodes))
