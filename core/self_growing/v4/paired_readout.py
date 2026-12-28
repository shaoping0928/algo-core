"""Compare child and parent readouts on the same settled forecasts.

This is an output veto only. Both programs still run and receive independent
evidence, and either can remain a useful intermediate in a larger program.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite

from .origin_credit import _version


@dataclass
class _Pair:
    child_version: list
    parent_version: list
    gains: list[float] = field(default_factory=list)
    spans: list[float] = field(default_factory=list)
    mean: float = 0.
    lcb: float = 0.
    supported: bool = False

    def matches(self, child, parent):
        return (parent.node_id in child.deps and child.target_port == parent.target_port
                and self.child_version == _version(child) and self.parent_version == _version(parent))

    @property
    def blocked(self):
        return self.supported and self.lcb > 0.

    @property
    def favors_child(self):
        # Same paired uncertainty as blocked, in the opposite direction.
        return self.supported and 2. * self.mean - self.lcb < 0.


class PairedReadout:
    """One bounded, signed utility-difference series per direct same-port edge."""

    def __init__(self):
        self._pairs = {}
        self._through = {}
        self.facts = self.comparisons = 0
        self.changes = 0
        self.change_gain = 0.
        self.first_change = None

    def restart(self, child_id):
        """A new shadow trial must start with zero evidence for this child."""
        for key in list(self._pairs):
            if key[0] == child_id:
                del self._pairs[key]

    def on_fact(self, kernel, frozen, port, y):
        """Record only genuinely paired forecasts before promotion or removal."""
        from .kernel import _lcb_and_winrate

        fact = frozen.fact_ref
        if (fact.stream != kernel.ledger.stream or fact.index <= self._through.get(port, -1)
                or port not in frozen.formal_preds or not isfinite(y)):
            return
        self._through[port] = fact.index
        self.facts += 1
        cfg = kernel.config
        nodes = kernel.graph.nodes
        active = frozen.active_preds[port]
        if frozen.chosen_memory_hits[port] is None:
            for target, old, new in getattr(frozen, "readout_changes", ()):
                if target != port or old == new or old not in active or new not in active:
                    continue
                gain = (kernel._selection_loss(port, y, active[old])
                        - kernel._selection_loss(port, y, active[new]))
                self.changes += 1
                self.change_gain += gain
                if self.first_change is None:
                    self.first_change = dict(port=port, step=frozen.step, old=old, new=new,
                                             original=active[old], selected=active[new], actual=y, gain=gain)
                break
        # A shadow gets the same evidence before graduation as a live child.
        # A dormant dependency may have run as a feature but cannot substitute
        # for its child as a formal readout.
        for preds, costs in ((active, frozen.active_costs[port]),
                             (frozen.shadow_preds[port], frozen.shadow_costs[port])):
            for cid, pred in preds.items():
                child = nodes.get(cid)
                if (child is None or child.target_port != port or not kernel.permitted(child)
                        or child.created_step > frozen.step):
                    continue
                for pid in dict.fromkeys(child.deps):
                    if pid not in active:
                        continue
                    parent = nodes.get(pid)
                    if (parent is None or not parent.is_active or parent.target_port != port
                            or not kernel.permitted(parent) or parent.created_step > frozen.step):
                        continue
                    delta = (kernel._selection_loss(port, y, pred)
                             - kernel._selection_loss(port, y, active[pid])
                             + cfg.cost_weight * (costs[cid] - frozen.active_costs[port][pid]))
                    if not isfinite(delta):
                        continue
                    key = cid, pid
                    row = self._pairs.get(key)
                    if row is None or not row.matches(child, parent):
                        row = self._pairs[key] = _Pair(_version(child), _version(parent))
                    row.gains.append(float(delta))
                    # The observed range includes both attempted and needed corrections.
                    row.spans.append(max(abs(pred - active[pid]), abs(y - active[pid])))
                    # Match the ordinary risk horizon, allowing longer requested trials.
                    horizon = max(64, cfg.min_shadow_trials)
                    del row.gains[:-horizon]
                    del row.spans[:-horizon]
                    row.supported = len(row.gains) >= max(2, cfg.min_shadow_trials)
                    row.mean, row.lcb, _ = _lcb_and_winrate(row.gains, cfg.lcb_z)
                    self.comparisons += 1

    def select(self, kernel, port, eligible, winner, forecasts=None):
        """A comparison authorizes only its own parent, never an unrelated third rule."""
        nodes = kernel.graph.nodes
        bounds = None
        while winner is not None:
            child = nodes[winner]
            if child.target_port != port:
                break
            substitutes = []
            for pid in child.deps:
                if pid not in eligible:
                    continue
                row = self._pairs.get((winner, pid))
                parent = nodes[pid]
                if row is None or not row.supported or not row.matches(child, parent):
                    continue
                if forecasts is None:
                    if row.blocked:
                        substitutes.append(pid)
                    continue
                a, b = forecasts[winner][0], forecasts[pid][0]
                # Evidence from ordinary disagreements does not give either
                # side authority over a previously unseen correction. A new
                # child can still propose novel values; defer to a tested
                # parent only if *only* the child leaves observed support.
                beyond = bool(row.spans) and abs(a - b) > max(row.spans)
                if not beyond:
                    if row.blocked:
                        substitutes.append(pid)
                elif (not row.favors_child
                      and child.status == "provisional" and parent.status == "consolidated"
                      and len(parent.selection_losses) > len(row.gains)):
                    if bounds is None:
                        values = [f.targets[port] for f in kernel.graph.history if port in f.targets]
                        bounds = (min(values), max(values)) if values else ()
                    # A small departure may still be much closer to the
                    # observed edge than its parent. For absolute or squared
                    # error, strict dominance at both endpoints implies it
                    # throughout the interval. Never infer harm from novelty alone.
                    if (bounds and bounds[0] <= b <= bounds[1]
                            and all(abs(b - y) < abs(a - y) for y in bounds)):
                        substitutes.append(pid)
            if not substitutes:
                break
            # Dependencies form an acyclic graph. Every hop needs its own evidence.
            winner = max(substitutes, key=eligible.get)
        return winner

    def prune(self, graph):
        """Release old versions and start with fresh evidence after dormancy."""
        for key, row in list(self._pairs.items()):
            child, parent = map(graph.nodes.get, key)
            if (not child or not parent or not parent.is_active
                    or not (child.is_active or child.status == "shadow") or not row.matches(child, parent)):
                del self._pairs[key]

    def summary(self):
        examples = {}
        if self.first_change is not None:
            examples["change"] = dict(self.first_change)
        for (cid, pid), row in self._pairs.items():
            key = "blocked" if row.blocked else "supported" if row.supported else "pending"
            examples.setdefault(key, dict(child=cid, parent=pid, port=row.child_version[-1],
                                          samples=len(row.gains), parent_gain=row.mean, lcb=row.lcb))
        return dict(facts=self.facts, pairs=len(self._pairs), comparisons=self.comparisons,
                    changes=self.changes, change_gain=self.change_gain,
                    supported=sum(r.supported for r in self._pairs.values()),
                    blocked=sum(r.blocked for r in self._pairs.values()), examples=examples)

    def export(self):
        return deepcopy(dict(facts=self.facts, comparisons=self.comparisons, through=self._through,
                             changes=self.changes, change_gain=self.change_gain, first_change=self.first_change,
                             pairs=[[c, p, vars(r)] for (c, p), r in self._pairs.items()]))

    def restore(self, data):
        state = deepcopy(data)
        self.facts, self.comparisons = state["facts"], state["comparisons"]
        self.changes = state.get("changes", 0)
        self.change_gain = state.get("change_gain", 0.)
        self.first_change = state.get("first_change")
        self._through = state["through"]
        self._pairs = {(c, p): _Pair(**r) for c, p, r in state["pairs"]}
