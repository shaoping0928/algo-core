"""Discovery budgets and short-lived, non-voting hypotheses.

Replay orders trials. No retrospective answer is passed to the evidence or
usage evaluators. The entire state below is staged until settlement commits.
"""
from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from .derived_pointer import formula_depth, validate_operators
from .edges import EdgeBank
from .internal_control import InternalControlConfig
from .pointer_retention import RetentionConfig
from .rule_budget import MAX_RULE_STEPS
from .rule_demand import DiscoveryDemand, same_symbol

if TYPE_CHECKING:
    from .pointer_conditions import ConditionStudy


class DiscoveryAssociations:
    """Explicit mapping from observation keys to nodes, never implicit IDs."""

    def __init__(self, bank, node_ids):
        if not isinstance(bank, EdgeBank):
            raise TypeError("expected EdgeBank")
        self.bank = bank
        self.ids = dict(node_ids)
        if any(type(i) is not int or i < 0 for i in self.ids.values()):
            raise ValueError("expected nonnegative node IDs")

    def scores(self, snapshot):
        visible = {self.ids[t] for t in snapshot.index if t in self.ids}
        weights = {}
        for edge in self.bank.edges_of(kind="association"):
            if edge.source in visible and edge.target in visible:
                for node in (edge.source, edge.target):
                    weights[node] = max(weights.get(node, 0.), edge.weight)
        return {q: weights[self.ids[t]] for q, t in enumerate(
            snapshot.context, -len(snapshot.context)) if self.ids.get(t) in weights}


@dataclass(frozen=True)
class DiscoveryConfig:
    history: int = 24
    reserve: int = 96
    probes: int = 4
    screen: int = 8
    operators: tuple[str, ...] = ()
    combinations: int = 64
    depth: int = 2
    control: InternalControlConfig | None = None
    # Revisit recently verified definitions as secondary operands only.
    # Measured in subsequent settled facts, across episode boundaries.
    operand_horizon: int = 0
    operand_capacity: int = 8
    operand_policy: str = "inactive"  # "recent" also retains still-verified paths
    recursive_subgoals: bool = False
    retention: RetentionConfig | None = None
    branch_composition: bool = False
    condition_window: int = 0  # Two historical and two subsequent blocks of whole facts.

    def __post_init__(self):
        for name in ("history", "reserve", "probes", "screen", "combinations", "depth",
                     "operand_horizon", "operand_capacity"):
            value = getattr(self, name)
            minimum = 0 if name in ("history", "reserve", "operand_horizon") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid discovery budget: {name}")
        if self.depth > MAX_RULE_STEPS:
            raise ValueError("formula depth exceeds the shared rule budget")
        if self.control is not None and not isinstance(self.control, InternalControlConfig):
            raise TypeError("expected InternalControlConfig")
        if type(self.condition_window) is not int or self.condition_window < 0:
            raise ValueError("expected a nonnegative condition window")
        if self.condition_window and (not self.control or not self.control.reflection
                                      or self.condition_window < 2 or self.screen < 2
                                      or self.history < 2*self.condition_window):
            raise ValueError("condition study needs reflection, two reads and two history blocks")
        if type(self.recursive_subgoals) is not bool:
            raise TypeError("recursive_subgoals must be a boolean")
        if type(self.branch_composition) is not bool:
            raise TypeError("branch_composition must be a boolean")
        if self.retention is not None and not isinstance(self.retention, RetentionConfig):
            raise TypeError("expected RetentionConfig")
        validate_operators(self.operators)
        if self.operand_horizon and not self.operators:
            raise ValueError("retaining formula operands requires operators")
        if self.operand_policy not in ("inactive", "recent"):
            raise ValueError("unknown operand retention policy")


@dataclass(frozen=True)
class _Example:
    view: object
    demand: DiscoveryDemand


@dataclass
class DiscoveryState:
    history: tuple = ()
    waiting: tuple = ()
    stats: Counter = field(default_factory=Counter)
    # (immutable relative path, remaining facts). No values or evidence.
    operands: tuple = ()
    study: ConditionStudy | None = None
    last_study: int = 0

    def stage(self):
        return replace(self, stats=self.stats.copy())

    def formula_operands(self, snapshot, cfg):
        """Read retained paths only if derive runs and has spare operand slots."""
        # freeze_operands already removed independent reads from operand_trials.
        yield from snapshot.known
        yield from snapshot.operand_trials
        remaining = cfg.combinations - len(snapshot.known) - len(snapshot.operand_trials)
        if not cfg.operand_horizon or not self.operands or remaining <= 0 or snapshot.overflow:
            return
        current = {t.path for t in snapshot.known}
        for path, _ in self.operands:
            if path in current or path in snapshot.operand_parents:
                continue
            remaining -= 1
            self.stats["operand_checks"] += 1
            trial = snapshot.resolve(path)
            if trial is not None:
                self.stats["operand_resolved"] += 1
                yield trial
            if not remaining:
                break

    def remember(self, snapshot, demand, cfg, *, live=()):
        if cfg.operand_horizon:
            # Only a verified, resolved pre-outcome root can refresh a lifetime.
            # Neither consulting the cache nor proposing a parent qualifies.
            # A still-verified definition will be available directly next time.
            # In the "recent" control we deliberately allow that duplication.
            exclude = live if cfg.operand_policy == "inactive" else ()
            recent = {t.path: cfg.operand_horizon for t in snapshot.known
                      if t.path not in exclude and t.path.link is None
                      and formula_depth(t.path.formula) < cfg.depth}
            if cfg.branch_composition:
                # Store definitions, never readings or voting evidence. The
                # parent need not be executable on the next query.
                roots = {t.path for t in snapshot.known}
                for part, owner in snapshot.operand_parents.items():
                    if (owner in roots and part.formula is not None and part not in exclude
                            and formula_depth(part.formula) < cfg.depth):
                        recent[part] = cfg.operand_horizon
                        self.stats["embedded_refreshes"] += 1
            for path, left in self.operands:
                if path not in recent and path not in exclude:
                    if left > 1:
                        recent[path] = left - 1
                    else:
                        self.stats["operand_expired"] += 1
            if len(recent) > cfg.operand_capacity:
                self.stats["operand_over_capacity"] += len(recent) - cfg.operand_capacity
            self.operands = tuple(recent.items())[:cfg.operand_capacity]
        if not cfg.history or snapshot.overflow or getattr(snapshot, "skipped", False):
            return
        # Keep the original bounded index, not a tree handle, controller,
        # mutable concept graph or beam. A new episode has its own index.
        view = copy(snapshot)
        vars(view).pop("audit", None)
        # Provenance is projected from the pending snapshot at settlement.
        # Do not carry its private ballots into the learner's replay history.
        if vars(view).pop("vote_paths", None) is not None:
            vars(view).pop("condition_trace", None)
            if view.fact_step is None:
                vars(view).pop("issued_trials", None)
        vars(view).pop("retention_preview", None)
        vars(view).pop("retention_followup", None)
        vars(view).pop("retention_probe", None)
        view.relays = view.forward = None
        view.plan = None
        view.validating = ()
        view.alternatives = ()
        view.known = view.recalled = ()
        view.operand_parents = {}
        view.operand_trials = ()
        view.contributors = ()
        view.preferred = frozenset()
        view.associations = view.trial_conditions = view.terminal_counts = {}
        view.assisted = set()
        example = _Example(view, demand)
        self.history = (*self.history, example)[-cfg.history:]

    def potential(self, paths, snapshot, cfg):
        """Quickly replay bounded trials before scheduling new explanations."""
        scores = {}
        for path in paths:
            if path.link is not None:
                continue  # no live concept handles in old records
            if len(scores) >= cfg.screen:
                break
            gain = 0
            for old in self.history:
                self.stats["screen_checks"] += 1
                trial = old.view.resolve(path)
                if trial is not None:
                    self.stats["screen_matches"] += 1
                    gain += int(same_symbol(trial.value, old.demand.actual)) - int(not old.demand.needed)
            scores[path] = gain, snapshot.associations.get(snapshot.query_slot(path), 0.)
        return scores

    def preview(self, snapshot, trials, cfg, free):
        """Try waiting rules before the outcome, using only free factual slots."""
        recalled = []
        scanned = 0
        if free and not snapshot.overflow:
            for path in self.waiting[:cfg.probes]:
                scanned += 1
                trial = snapshot.resolve(path)
                if trial is not None:
                    recalled.append(trial)
                    trials[path] = trial.value
                    if len(recalled) >= free:
                        break
        snapshot.scanned = scanned
        snapshot.recalled = tuple(t.path for t in recalled)
        return recalled

    def rotate(self, snapshot, cfg, new, resident, actual, trials, scores):
        """Discard tried entries, rotate unsuccessful reads and cap stale entries."""
        if not cfg.reserve:
            return
        self.stats["reserve_checks"] += snapshot.scanned
        self.stats["reserve_trials"] += len(snapshot.recalled)
        self.stats["reserve_hits"] += sum(same_symbol(trials[p], actual) for p in snapshot.recalled)
        waiting = (*self.waiting[snapshot.scanned:], *self.waiting[:snapshot.scanned])
        removed = set(snapshot.recalled) | resident.keys()
        old = {p: None for p in waiting if p not in removed}
        # Give priority to supported new explanations but leave room for
        # earlier hypotheses to get their first independent trial.
        incoming = [p for p in new if p not in removed and p not in old and p.link is None]
        incoming.sort(key=lambda p: scores.get(p, (0, 0.)), reverse=True)
        incoming = incoming[:min(cfg.probes, cfg.reserve)]
        self.stats["reserve_added"] += len(incoming)
        self.waiting = (*tuple(old)[:cfg.reserve-len(incoming)], *incoming)
