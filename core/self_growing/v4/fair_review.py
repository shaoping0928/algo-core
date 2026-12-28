"""One shared second-look budget for failed live programs and private alternatives.

The live operation keeps its original identity and its one pending reward. A
fresh window discards the old test statistics, not the settled Tape registers.
No new bank of archived trials, no extra search and no replay of old outcomes.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

from .graph import GraphNode


class FairReview:
    def __init__(self):
        self.stats = Counter()
        self.examples = {}
        self.history = {}
        self.pending = {}
        # Populated and drained within a single settlement only.
        self._offers = []

    def on_fact(self, kernel, frozen, port, y):
        # Use exactly the reference available to the detached program. This is
        # evidence for spending one more window, never a promotion statistic.
        ref = kernel._selection_loss(port, y, frozen.formal_preds[port])
        for nid, pred in frozen.shadow_preds[port].items():
            node = kernel.graph.nodes.get(nid)
            if (node is not None and node.status == "shadow" and nid not in self.pending
                    and node.origin_ref.lane != "review" and node.edit_kind != "shortcut"):
                gains = self.history.setdefault(nid, [])
                gains.append(ref - kernel._selection_loss(port, y, pred))
                del gains[:-kernel.config.min_shadow_trials]

    def _rank(self, kernel, gains):
        from .kernel import _lcb_and_winrate

        if len(gains) != kernel.config.min_shadow_trials:
            return None
        mean, lower, _ = _lcb_and_winrate(gains, kernel.config.lcb_z)
        if 2 * mean - lower < 0.:
            return None
        # Rank by evidence, never by live/private provenance or rule name.
        return mean > 0., lower, mean

    def request(self, kernel, node):
        if node.node_id in self.pending or node.origin_ref.lane == "review":
            return False
        rank = self._rank(kernel, self.history.get(node.node_id, ()))
        if rank is None:
            return False
        self._offers.append((rank, node.canonical_key, node))
        return True

    def private(self, kernel, retention, trial):
        from .memory import EpisodicMemoryBank

        obj = trial.other
        if isinstance(obj, EpisodicMemoryBank) and len(obj.policies) == 1:
            obj = next(iter(obj.policies.values()))
        rank = self._rank(kernel, trial.advantages) if getattr(obj, "canonical_key", None) else None
        if rank is None:
            # Retention also records explicit losses in its funnel.
            retention.offer(trial)
            return
        self._offers.append((rank, obj.canonical_key, trial))

    def uncertain_busy(self, kernel, port):
        if any(r["port"] == port and not r["won"] for r in self.pending.values()):
            return True
        retention = kernel.retention
        return retention is not None and any(
            info["port"] == port and not info["won"] and (obj := kernel.graph.nodes.get(eid)
                or kernel.graph.memory.policies.get(eid)) is not None and obj.status == "shadow"
            for eid, info in retention.pending.items()
        )

    def resolve(self, kernel, promoted, rejected, validation_gains, outcomes, records):
        g = kernel.graph
        for nid in [*promoted, *rejected]:
            info = self.pending.pop(nid, None)
            self.history.pop(nid, None)
            if info is not None:
                outcome = "promoted" if nid in promoted else "rejected"
                self.stats[outcome] += 1
                self.examples.setdefault(outcome, dict(info, entity=nid, settled=kernel.step_clock,
                                                       gain=validation_gains.get(nid)))
        if not self._offers:
            return
        offers, self._offers = self._offers, []
        # Return all expired live slots before either source competes for them.
        for _, _, candidate in offers:
            if isinstance(candidate, GraphNode):
                del g.nodes[candidate.node_id]
                self.history.pop(candidate.node_id, None)
        g.invalidate_topo()
        for (won, lower, mean), _, candidate in sorted(offers, key=lambda item: item[:2], reverse=True):
            if not isinstance(candidate, GraphNode):
                kernel.retention.offer(candidate)
                continue
            nd = candidate
            nid, port = nd.node_id, nd.target_port
            self.stats["requested"] += 1
            occupied = len(g.shadow_nodes(port)) + len(g.memory.shadow_policies(port))
            if (occupied >= kernel.config.max_shadow_per_port or (not won and self.uncertain_busy(kernel, port))
                    or g.has_canonical(port, nd.canonical_key) or not kernel.may_restore(nd)
                    or not g.register_node(nd)):
                self.stats["unavailable"] += 1
                rejected.append(nid)
                validation_gains[nid] = nd.mean_shadow_util_gain
                outcomes.append((nd.edit_kind, port, -0.02))
                records.append((nid, nd.edit_kind, port, -0.02))
                continue

            info = dict(port=port, issued=kernel.step_clock, won=won, first_gain=mean,
                        lower=lower, expression=nd.display(), next_token=kernel._next_deferred_id)
            self.pending[nid] = info
            self.stats["reopened"] += 1
            self.examples.setdefault("reopened", dict(info, entity=nid))
            kernel.ledger.record(kernel.step_clock - 1, "kernel", "retry_shadow", target=nid,
                                 parents=(nd.origin_ref,), details=dict(info))
            nd.shadow_trials = nd.bad_streak = 0
            nd.shadow_err_sum = nd.shadow_ref_err_sum = 0.
            nd.shadow_cost_sum = nd.shadow_util_gain_sum = 0.
            nd.shadow_gains.clear()
            nd.selection_losses.clear()
            nd.recent_errs.clear()
            if kernel.paired_readout is not None:
                kernel.paired_readout.restart(nid)

    def accepts_token(self, nid, token):
        info = self.pending.get(nid)
        return info is None or token >= info["next_token"]

    def summary(self):
        return dict(self.stats, pending=len(self.pending), examples=deepcopy(self.examples))

    def export(self):
        return deepcopy(dict(stats=dict(self.stats), history=self.history,
                             pending=self.pending, examples=self.examples))

    def restore(self, data):
        state = deepcopy(data)
        self.stats = Counter(state["stats"])
        self.history, self.pending, self.examples = state["history"], state["pending"], state["examples"]
