"""Discovery budgets and short-lived, non-voting hypotheses.

Replay orders trials. No retrospective answer is passed to the evidence or
usage evaluators. The entire state below is staged until settlement commits.
"""
from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import dataclass, field

from .derived_pointer import validate_operators
from .edges import EdgeBank
from .internal_control import InternalControlConfig
from .rule_budget import MAX_RULE_STEPS
from .rule_demand import DiscoveryDemand, same_symbol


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

    def __post_init__(self):
        for name in ("history", "reserve", "probes", "screen", "combinations", "depth"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name in ("history", "reserve") else 1):
                raise ValueError(f"invalid discovery budget: {name}")
        if self.depth > MAX_RULE_STEPS:
            raise ValueError("formula depth exceeds the shared rule budget")
        if self.control is not None and not isinstance(self.control, InternalControlConfig):
            raise TypeError("expected InternalControlConfig")
        validate_operators(self.operators)


@dataclass(frozen=True)
class _Example:
    view: object
    demand: DiscoveryDemand


@dataclass
class DiscoveryState:
    history: tuple = ()
    waiting: tuple = ()
    stats: Counter = field(default_factory=Counter)

    def stage(self):
        return DiscoveryState(self.history, self.waiting, self.stats.copy())

    def remember(self, snapshot, demand, cfg):
        if not cfg.history or snapshot.overflow or getattr(snapshot, "skipped", False):
            return
        # Keep the original bounded index, not a tree handle, controller,
        # mutable concept graph or beam. A new episode has its own index.
        view = copy(snapshot)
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
            scores[path] = gain, snapshot.associations.get(path.query_offset, 0.)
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
