"""Audit attribution of *formal* V4 forecasts. Never spend or award live credit.

The path-aware kernel supplies already divided, signed rule gains. Legacy
forecasts and memory reads reserve a royalty pool for upstream computations.
Each recipient shares its own slice with its discovery operation, once.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

from .graph import GraphNode
from .memory import WritePolicy


def _version(entity):
    ref = entity.origin_ref
    return [entity.created_step, entity.canonical_key, ref.fact.stream, ref.fact.index,
            ref.lane, ref.index, entity.target_port]


@dataclass
class _Issue:
    entity: str
    version: list
    deps: list[str]
    parents: list[int]
    source: dict
    uses: int = 0
    direct: float = 0.
    upstream: float = 0.
    origin: float = 0.

    def matches(self, graph):
        obj = graph.nodes.get(self.entity) or graph.memory.policies.get(self.entity)
        if obj is None or self.version != _version(obj):
            return False
        return self.deps == list(obj.deps if isinstance(obj, GraphNode) else obj.key_names)


class OriginCredit:
    """One journal per graph. Only settlement may supply a fact to this journal."""

    def __init__(self):
        self.stats = dict(issued=0, facts=0, used=0, review_used=0, uses=0, review_uses=0,
                          review_direct_uses=0, review_upstream_uses=0,
                          upstream_uses=0, net=0., allocated=0., direct=0., upstream=0.,
                          origin=0., review_origin=0., unassigned=0.)
        self._records: dict[int, _Issue] = {}
        self._current: dict[str, int] = {}
        self._through: dict[str, int] = {}
        self._recent = deque(maxlen=64)
        self.examples = {}
        self.last = None

    def record_issue(self, entity: GraphNode | WritePolicy, *, source: dict):
        """Pin explicit parents at issue time. Never infer lineage from matching syntax."""
        if isinstance(entity, GraphNode):
            eid, deps = entity.node_id, entity.deps
        else:
            eid, deps = entity.policy_id, entity.key_names
        version = _version(entity)
        previous = self._records.get(self._current.get(eid))
        if previous is not None and previous.version == version:
            return
        expected = source.get("dependency_versions", {})
        parents = [self._current[d] for d in dict.fromkeys(deps) if d in self._current
                   and (d not in expected or self._records[self._current[d]].version[0] == expected[d])]
        self.stats["issued"] += 1
        serial = self.stats["issued"]
        self._records[serial] = _Issue(eid, version, list(deps), parents, deepcopy(source))
        self._current[eid] = serial

    def reissue_packed(self, node, parents):
        # Keep the original discovery receipt but sever runtime attribution
        # to code that is now executed inside the candidate itself.
        old = self._records.get(self._current.get(node.node_id))
        if old is not None:
            self.record_issue(node, source=dict(old.source, packed_from=list(parents)))

    def _ancestors(self, graph, frozen, root, *, runs=None):
        """Walk only the captured DAG. A diamond has one shortest path per ancestor."""
        seen = {root}
        queue = deque([(root, 0)])
        while queue:
            key, depth = queue.popleft()
            child = self._records[key]
            run = None
            if runs is not None and child.entity in graph.nodes:
                run = runs.get(child.entity)
                if run is None or run.shadow or tuple(child.version) != run.version:
                    continue
            for parent in child.parents:
                if parent in seen:
                    continue
                rec = self._records[parent]
                if run is not None and rec.entity not in run.deps:
                    continue
                if rec.entity not in frozen.node_values or not rec.matches(graph):
                    continue
                seen.add(parent)
                yield parent, depth + 1
                queue.append((parent, depth + 1))

    def _rule_slices(self, graph, frozen, port, contributions, runs):
        """Match the paid paths against the versioned issue lineage.

        A missing receipt is unassigned. Do not redistribute it to a newer
        version or among the recipients that happen to remain available.
        """
        nid = frozen.chosen_nodes[port]
        rows = [r for r in contributions if r.port == port and r.step == frozen.step]
        if not rows or nid is None:
            return 0., {}, set()
        net = rows[0].reference_loss - rows[0].loss
        root = self._current.get(nid)
        issue = self._records.get(root)
        if (issue is None or not issue.matches(graph) or nid not in frozen.active_preds[port]
                or not any(r.node == nid and r.role == "direct" and r.version == tuple(issue.version)
                           for r in rows)):
            return net, {}, set()
        # Depth and decay already went into r.gain. Walk the pinned graph
        # solely to reject stale parents and paths that did not contribute.
        parents = {p for p, _ in self._ancestors(graph, frozen, root, runs=runs)}
        amounts, ancestors = {}, set()
        for r in rows:
            key = self._current.get(r.node)
            rec = self._records.get(key)
            if (rec is None or key in amounts or tuple(rec.version) != r.version
                    or rec.version[0] > frozen.step or not isfinite(r.gain)):
                continue
            if key == root and r.role == "direct":
                amounts[key] = [r.gain, 0.]
            elif key in parents and r.role == "upstream":
                amounts[key] = [0., r.gain]
                ancestors.add(key)
        return net, amounts, ancestors

    def on_fact(self, graph, frozen, port, y, kernel, *, contributions=None):
        """Consume an F1 receipt once, before any graph changes for this settlement."""
        fact = frozen.fact_ref
        if (kernel.graph is not graph or fact.stream != kernel.ledger.stream
                or port not in frozen.formal_preds or not isfinite(y)
                or fact.index <= self._through.get(port, -1)):
            return
        self._through[port] = fact.index
        stats = self.stats
        stats["facts"] += 1
        cfg = kernel.config
        loss = kernel._selection_loss
        baseline = loss(port, y, frozen.baseline_preds[port])
        net = baseline - loss(port, y, frozen.formal_preds[port]) - cfg.cost_weight * frozen.chosen_costs[port]
        nid, hit = frozen.chosen_nodes[port], frozen.chosen_memory_hits[port]
        # A resumed receipt keeps the original prediction but filters out
        # expired/replaced versions from active_preds. Never pay a successor.
        roots = {}
        amounts, ancestors = {}, set()
        runs = None
        if contributions is None:
            runs = {r.node: r for r in frozen.credit_runs}
            if nid is not None and nid in frozen.active_preds[port] and (hit is None or hit.payload_kind == "residual"):
                rule_cost = frozen.active_costs[port][nid]
                roots[nid] = baseline - loss(port, y, frozen.rule_preds[port]) - cfg.cost_weight * rule_cost
            if hit is not None:
                roots[hit.policy_id] = net - sum(roots.values())
        else:
            runs = {r.node: r for r in frozen.rule_runs}
            if hit is not None and hit.payload_kind != "residual":
                # An absolute memory read owns the forecast. Its key nodes
                # may still have served the lookup.
                roots[hit.policy_id] = net
            else:
                net, amounts, ancestors = self._rule_slices(graph, frozen, port, contributions, runs)
                if hit is not None:
                    increment = (loss(port, y, frozen.rule_preds[port])
                                 - loss(port, y, frozen.formal_preds[port]) - cfg.cost_weight * hit.read_cost)
                    roots[hit.policy_id] = increment
                    net += increment
        stats["net"] += net
        direct_keys = set(amounts) - ancestors

        share = min(1., max(0., cfg.royalty_share))
        decay = min(1., max(0., cfg.royalty_decay))
        for eid, gain in roots.items():
            key = self._current.get(eid)
            rec = self._records.get(key)
            if rec is None or not rec.matches(graph) or rec.version[0] > frozen.step:
                continue
            weights = [(k, decay ** (depth - 1)) for k, depth in self._ancestors(graph, frozen, key, runs=runs)]
            total = sum(w for _, w in weights)
            upstream = gain * share if total else 0.
            amounts.setdefault(key, [0., 0.])[0] += gain - upstream
            for k, weight in weights:
                ancestors.add(k)
                amounts.setdefault(k, [0., 0.])[1] += upstream * weight / total

        allocated = 0.
        rows = []
        for key, (own, inherited) in amounts.items():
            rec = self._records[key]
            review = rec.source.get("kind") == "review"
            direct, upstream = own * (1. - share), inherited * (1. - share)
            origin = (own + inherited) * share
            stats["used"] += int(rec.uses == 0)
            stats["review_used"] += int(review and rec.uses == 0)
            stats["uses"] += 1
            stats["review_uses"] += int(review)
            stats["upstream_uses"] += int(key in ancestors)
            stats["review_direct_uses"] += int(review and (rec.entity in roots or key in direct_keys))
            stats["review_upstream_uses"] += int(review and key in ancestors)
            stats["review_origin"] += origin if review else 0.
            rec.uses += 1
            for name, amount in (("direct", direct), ("upstream", upstream), ("origin", origin)):
                stats[name] += amount
                setattr(rec, name, getattr(rec, name) + amount)
            allocated += direct + upstream + origin
            rows.append(dict(entity=rec.entity, registered_step=rec.version[0], version=rec.version,
                             source=rec.source, uses=rec.uses,
                             direct=direct, upstream=upstream, origin=origin))
        stats["allocated"] += allocated
        stats["unassigned"] += net - allocated
        self._recent.append([net, allocated])
        if rows:
            self.last = dict(step=fact.index, port=port, net=net, allocated=allocated, recipients=rows)
            self.examples.setdefault("first", self.last)
            if any(r["source"].get("kind") == "review" for r in rows):
                self.examples.setdefault("review", self.last)
            if ancestors:
                self.examples.setdefault("upstream", self.last)
            if hit is not None:
                self.examples.setdefault("memory", self.last)

    def prune(self, graph, *, deferred=()):
        """Retain reachable versions, including sleeping programs and unsettled roots."""
        keep = set()
        for eid, key in self._current.items():
            obj = graph.nodes.get(eid) or graph.memory.policies.get(eid)
            if obj is not None and obj.status != "archived" and self._records[key].matches(graph):
                keep.add(key)
        waiting = {(row.chosen, created) for row in deferred for nid, created, *_ in row.active
                   if nid == row.chosen}
        if waiting:
            keep.update(k for k, rec in self._records.items() if (rec.entity, rec.version[0]) in waiting)
        stack = list(keep)
        while stack:
            for parent in self._records[stack.pop()].parents:
                if parent not in keep:
                    keep.add(parent)
                    stack.append(parent)
        for key in self._records.keys() - keep:
            rec = self._records.pop(key)
            if self._current.get(rec.entity) == key:
                del self._current[rec.entity]

    def summary(self):
        return dict(self.stats, retained=len(self._records), recent_facts=len(self._recent),
                    recent_net=sum(row[0] for row in self._recent),
                    recent_allocated=sum(row[1] for row in self._recent),
                    examples=deepcopy(self.examples), last=deepcopy(self.last))

    def export(self):
        return deepcopy(dict(stats=self.stats, current=self._current, through=self._through,
                             records=[[k, vars(v)] for k, v in self._records.items()],
                             recent=list(self._recent), examples=self.examples, last=self.last))

    def restore(self, data):
        state = deepcopy(data)
        self.stats = state["stats"]
        self._current = state["current"]
        self._through = state["through"]
        self._records = {k: _Issue(**row) for k, row in state["records"]}
        self._recent = deque(state["recent"], maxlen=self._recent.maxlen)
        self.examples = state["examples"]
        self.last = state["last"]
