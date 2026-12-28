"""Delayed, signed credit for the edit that produced a version of a live rule.

One discovery contributes one estimate, regardless of its number of uses.
Observations change that estimate in place. Empty attempts consume a real
opportunity. Missing feedback on an issued rule has no loss label.
"""
from __future__ import annotations

from collections import Counter, deque
from copy import copy
from dataclasses import asdict, dataclass, field
from math import sqrt

from .origin_credit import _version


@dataclass
class _Discovery:
    port: str
    action: str
    version: tuple
    through: dict[str, int] = field(default_factory=dict)
    gain: float = 0.
    scale: float = 0.

    @property
    def effect(self):
        # The numerator already includes the assigned share. The denominator
        # must not cancel that attribution, especially for indirect support.
        return self.gain / self.scale if self.scale else 0.


class ResourcePolicy:
    """A bounded preference in the existing draw, with no veto or extra trials."""

    def __init__(self, capacity):
        self.capacity = max(1, int(capacity))
        self.live = {}
        self.history = {}
        self.attempts = Counter()
        self.counts = Counter()
        self.cost = 0.
        self._private = False

    def preview(self):
        """A private fork runs synchronously and may read but never post evidence."""
        view = copy(self)
        view._private = True
        return view

    def _remember(self, port, action, value):
        self.history.setdefault(port, deque(maxlen=self.capacity)).append((action, value))

    def _retire(self, nid):
        previous = self.live.pop(nid)
        if previous.through:
            self._remember(previous.port, previous.action, previous.effect)
        else:
            self.counts["unobserved"] += 1

    def attempted(self, port, action, node, cost):
        if self._private or action in ("idle", "cultivate_memory"):
            return
        if node is not None:
            nid = node.node_id
            version = tuple(_version(node))
            if nid in self.live:
                if self.live[nid].version == version:
                    return
                self._retire(nid)
            self.live[nid] = _Discovery(port, action, version)
        else:
            self._remember(port, action, 0.)
            self.counts["empty"] += 1
        self.attempts[port, action] += 1
        self.cost += cost

    def repack(self, node):
        # A pre-deployment rewrite is the same attempt. It has no live
        # evidence, and must not spend a second exploration opportunity.
        row = self.live.get(node.node_id)
        if row and not row.through and node.canonical_key.startswith(row.version[1] + "|capsule="):
            row.version = tuple(_version(node))

    def observe(self, graph, contributions):
        """Settle the frozen identity, even on its final use before retirement."""
        if self._private:
            return {}
        for c in contributions:
            row = self.live.get(c.node)
            if (row is None or row.version != tuple(c.version)
                    or c.step <= row.through.get(c.port, -1)):
                continue
            if not row.through:
                self.counts["discoveries"] += 1
            row.through[c.port] = c.step
            row.gain += c.gain
            row.scale += c.reference_loss + c.loss
            self.counts["observations"] += 1
            self.counts[c.role] += 1

        # Keep live origins through sparse use. Dormant origins beyond the
        # memory horizon release their identities but retain measured effects.
        dormant = []
        salience = {}
        for nid, row in list(self.live.items()):
            node = graph.nodes.get(nid)
            if node is None or node.status == "archived" or tuple(_version(node)) != row.version:
                self._retire(nid)
            elif node.status == "dormant":
                dormant.append(nid)
            elif row.effect > 0.:
                salience[nid] = row.effect
        for nid in dormant[:-self.capacity]:
            self._retire(nid)
        return salience

    def preference(self, port, actions):
        """Shrunk mean contribution per measured opportunity, in logit units."""
        total, n = Counter(), Counter()
        for kind, value in self.history.get(port, ()):
            total[kind] += value
            n[kind] += 1
        for row in self.live.values():
            if row.port == port and row.through:
                total[row.action] += row.effect
                n[row.action] += 1
        return [total[a] / (1 + n[a]) for a in actions]

    def exploration(self, port, actions):
        """Keep the original exploration mass. Favor less tested graph edits."""
        indexes = [i for i, a in enumerate(actions) if a not in ("idle", "cultivate_memory")]
        weights = [1. / sqrt(1. + self.attempts[port, actions[i]]) for i in indexes]
        if len(set(weights)) < 2:
            return None
        probs = [1. / len(actions)] * len(actions)
        norm = len(indexes) / (len(actions) * sum(weights))
        for i, w in zip(indexes, weights):
            probs[i] = norm * w
        if not self._private:
            self.counts["weighted_exploration"] += 1
        return probs

    def record_draw(self):
        if not self._private:
            self.counts["adjusted_draws"] += 1

    def record_change(self, mode, changed):
        if not self._private:
            self.counts[mode + "_changes"] += int(changed)

    def summary(self):
        by_port = {}
        for p, a in self.attempts:
            by_port.setdefault(p, {})[a] = dict(attempts=self.attempts[p, a],
                                                preference=self.preference(p, [a])[0])
        counts = {"preference_changes": 0, "exploration_changes": 0, **self.counts}
        return dict(attempts=sum(self.attempts.values()), cost=self.cost, tracked=len(self.live),
                    by_port=by_port, **counts)

    def export(self):
        return dict(capacity=self.capacity, live={k: asdict(r) for k, r in self.live.items()},
                    history={p: list(rows) for p, rows in self.history.items()},
                    counts=dict(self.counts), attempts=[[p, a, n] for (p, a), n in self.attempts.items()],
                    cost=self.cost)

    def restore(self, data):
        self.capacity = data["capacity"]
        self.live = {k: _Discovery(**{**r, "version": tuple(r["version"]), "through": dict(r["through"])})
                     for k, r in data["live"].items()}
        self.history = {p: deque(map(tuple, rows), maxlen=self.capacity) for p, rows in data["history"].items()}
        self.attempts = Counter({(p, a): n for p, a, n in data["attempts"]})
        self.counts = Counter(data["counts"])
        self.cost = data["cost"]
