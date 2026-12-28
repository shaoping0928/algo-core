"""Paired live evidence. Prediction alternatives must exist before the fact.

The signed improvement belongs to the output as a whole. Partitioning it
among the realized computations is an accounting policy, not a claim that
each intermediate individually caused that much improvement.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import fsum, sqrt

from .origin_credit import _version


@dataclass(frozen=True)
class Contribution:
    node: str
    version: tuple
    port: str
    step: int
    role: str
    gain: float
    reference_loss: float
    loss: float
    share: float


def _path(runs, root, valid=None):
    """Shortest distance to each realized computation. Never follow a guessed edge."""
    depths = {}
    queue = deque([(root, 0)])
    while queue:
        nid, depth = queue.popleft()
        if nid in depths or nid not in runs or (valid is not None and not valid(nid)):
            continue
        row = runs[nid]
        if row.path is None:
            return None
        depths[nid] = depth
        queue.extend((k, depth + 1) for k in row.deps if k in runs)
    return depths


def _lower(values, z):
    n = len(values)
    mean = fsum(values) / n
    se = sqrt(fsum((v - mean) ** 2 for v in values) / (n * (n - 1)))
    return mean - z * se


def local_winner(graph, config, incumbent, candidates, runs, eligible):
    """Compare only rival outputs on overlapping facts in the current pair of paths.

    No evidence for one path gets copied to its sibling. A fallback has
    to beat the incumbent on the same facts, not two unrelated windows.
    """
    root = runs.get(incumbent)
    if incumbent is not None and (root is None or root.path is None):
        return incumbent
    challengers = {nid: ([], []) for nid in candidates if nid != incumbent and nid in runs
                   and runs[nid].path is not None and ((root and root.path) or runs[nid].path)}
    if not challengers:
        return incumbent
    horizon = max(2, config.min_shadow_trials)
    port = runs[next(iter(challengers))].port
    for frame in graph.history:
        if port not in frame.targets:
            continue
        paired = {}
        for fact in frame.rules:
            r = fact.run
            if r.shadow or fact.historical_only or r.node not in candidates:
                continue
            current = runs.get(r.node)
            if current is not None and r.path == current.path and r.version == current.version:
                paired[r.node] = fact
        if incumbent is None or incumbent in paired:
            for nid, (series, baseline) in challengers.items():
                if nid in paired:
                    fact = paired[nid]
                    ref = paired[incumbent].loss if incumbent is not None else fact.baseline_loss
                    series.append(ref - fact.loss)
                    if nid not in eligible and incumbent is not None:
                        baseline.append(fact.baseline_loss - fact.loss)
    best, chosen = 0., incumbent
    for nid, (values, baseline) in challengers.items():
        if len(values) < horizon:
            continue
        # An uncertain tie never forces a switch. Cost cannot turn a loss
        # into evidence that an alternative is a better predictor.
        extra = max(0., candidates[nid][1] - (candidates[incumbent][1] if root else 0.))
        benefit = _lower(values, config.lcb_z) - config.cost_weight * extra
        # A globally abstaining specialist must independently beat the
        # default on these very same observations to regain local use.
        if baseline:
            benefit = min(benefit, _lower(baseline, config.lcb_z) - config.cost_weight * candidates[nid][1])
        if benefit > best:
            best, chosen = benefit, nid
    return chosen


def retained_advantage(graph, node, cfg, *, local_only=False):
    """Conservative same-fact evidence carried by this version in the bounded window."""
    key = tuple(_version(node))
    gains = []
    sides = {}
    for frame in graph.history:
        if node.target_port not in frame.targets:
            continue
        for fact in frame.rules:
            r = fact.run
            if (r.node != node.node_id or r.version != key or fact.historical_only
                    or fact.reference_loss is None or r.shadow):
                continue
            delta = fact.reference_loss - fact.loss
            gains.append(delta)
            if r.path and cfg.enable_local_evidence:
                sides.setdefault(r.path, []).append(delta)
    minimum = max(2, cfg.min_shadow_trials)
    if not local_only and len(gains) < minimum and node.status == "provisional" and not node.wake_count:
        # Hand off the verified window only when a comparable live window
        # exists. Even a never-selected rule has observed alternative errors.
        if len(node.shadow_gains) >= minimum:
            return max(0., _lower(node.shadow_gains, cfg.lcb_z))
    evidence = [len(v) * _lower(v, cfg.lcb_z) / len(gains)
                for v in sides.values() if len(v) >= minimum]
    if not local_only and len(gains) >= minimum:
        evidence.append(_lower(gains, cfg.lcb_z))
    return max(0., max(evidence, default=0.))


class ContributionBook:
    """Aggregate receipts without another historical copy of the graph."""

    def __init__(self):
        self.stats = Counter()
        self.last = ()

    def settle(self, kernel, frozen, targets):
        cfg, graph = kernel.config, kernel.graph
        runs = {r.node: r for r in frozen.rule_runs if not r.shadow}
        rows = []
        for port, old, new in frozen.local_changes:
            if port in targets:
                self.stats["local_changes"] += 1
                if ((old is None or old in frozen.active_preds[port]) and new in frozen.active_preds[port]
                        and frozen.chosen_memory_hits[port] is None):
                    loss = kernel._selection_loss
                    prev = frozen.baseline_preds[port] if old is None else frozen.active_preds[port][old]
                    self.stats["local_gain"] += (loss(port, targets[port], prev)
                                                 - loss(port, targets[port], frozen.active_preds[port][new]))
        for port, root, other, forecast in frozen.alternatives:
            if port not in targets or frozen.chosen_nodes[port] != root:
                continue
            hit = frozen.chosen_memory_hits[port]
            if hit is not None and hit.payload_kind != "residual":
                continue
            chosen = runs.get(root)
            if chosen is None or root not in frozen.active_preds[port]:
                continue
            def valid(nid):
                obj = graph.nodes.get(nid)
                return (obj is not None and obj.is_active and nid in runs
                        and tuple(_version(obj)) == runs[nid].version)
            if not valid(root):
                continue
            # The original alternative is a frozen prediction, even if it
            # retired before a delayed label. Never replay it on a new graph.
            ref = kernel._selection_loss(port, targets[port], forecast)
            actual = kernel._selection_loss(port, targets[port], frozen.rule_preds[port])
            delta = ref - actual
            live = _path(runs, root)
            shared = _path(runs, other) if other is not None else {}
            weights = {}
            if live is not None and shared is not None:
                decay = min(1., max(0., cfg.royalty_decay))
                weights = {nid: decay ** (d - 1) for nid, d in live.items()
                           if d and nid not in shared}
            mass = fsum(weights.values())
            pool = min(1., max(0., cfg.royalty_share)) if mass else 0.
            shares = {root: 1. - pool}
            if pool:
                # Resolve proportions on the *original* DAG. If a path has
                # since retired, leave its share unassigned.
                surviving = _path(runs, root, valid)
                shares.update((k, pool * w / mass) for k, w in weights.items() if w and k in surviving)
                if len(shares) < len(weights) + 1:
                    self.stats["unassigned"] += delta * (1. - fsum(shares.values()))
            self.stats["comparisons"] += 1
            self.stats["alternatives" if other is not None else "baseline"] += 1
            self.stats["gain"] += delta
            for nid, share in shares.items():
                role = "direct" if nid == root else "upstream"
                amount = delta * share
                rows.append(Contribution(nid, runs[nid].version, port, frozen.step, role,
                                         amount, ref, actual, share))
                self.stats[role] += 1
                self.stats[role + "_gain"] += amount
                if nid != root:
                    graph.nodes[nid].royalty_gain += amount
        self.last = tuple(rows)
        return self.last

    def summary(self):
        return dict(self.stats)
