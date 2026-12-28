"""A full port can exchange a readout only on fresh paired evidence.

An eligible proposal keeps its existing shadow slot and editor receipt. No
replay, separate executor, or additional live slot is needed. A packed Tape
also owes this test since its execution cost and version have changed.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

from .capsule import pack_candidate
from .origin_credit import _version


class CapacityReview:
    def __init__(self):
        self.pending = {}
        self.stats = Counter()
        self.examples = {}

    @staticmethod
    def _pressure(kernel, node):
        g, cfg = kernel.graph, kernel.config
        active = g.active_nodes()
        # Promotion would also wake every sleeping dependency. Include the
        # whole closure before deciding whether this is a free admission.
        stack, waking = list(node.deps), set()
        while stack:
            key = stack.pop()
            if key in waking or key in active or key not in g.nodes:
                continue
            waking.add(key)
            stack.extend(g.nodes[key].deps)
        if len(active) + len(waking) >= cfg.max_active_nodes:
            return True
        ports = {node.target_port} | {g.nodes[k].target_port for k in waking}
        counts = Counter(n.target_port for n in active.values())
        counts.update(g.nodes[k].target_port for k in waking)
        counts[node.target_port] += 1
        return any(counts[p] > cfg.max_active_per_port for p in ports)

    @staticmethod
    def _replaceable(kernel, node):
        # No counterfactual for an unrelated port, and no sacrifice of a
        # referenced feature to make a child appear affordable.
        refs = kernel._active_upstream_refs().union(node.deps)
        for policy in kernel.graph.memory.active_policies().values():
            refs.update(policy.key_names)
        return {k: v for k, v in kernel.graph.active_nodes(node.target_port).items()
                if k not in refs and kernel.permitted(v)}

    def request(self, kernel, node, packed):
        nid, cfg = node.node_id, kernel.config
        if nid in self.pending or not self._pressure(kernel, node):
            return False
        peers = self._replaceable(kernel, node)
        # If the normal F5 score already buys a replaceable slot, don't
        # impose a second gate on a rule that would have survived anyway.
        # Never compare the candidate with an ancestor it needs to run.
        if peers and kernel.use_shadow_evidence and all(
                d not in kernel.graph.nodes or kernel.graph.nodes[d].is_active for d in node.deps):
            from .kernel import _lcb_and_winrate
            z = cfg.lcb_z + (0.25 if node.edit_kind == "branch" else 0.)
            _, lower, _ = _lcb_and_winrate(node.shadow_gains, z)
            if any(round(lower, 4) > round(kernel._counterfactual_marginal_delta(key), 4)
                   for key in peers):
                self.stats["ordinary"] += 1
                return False
        parents = ()
        if cfg.enable_capsules and not peers:
            parents = pack_candidate(kernel.graph, node, permitted=kernel.permitted)
        if not parents and not cfg.enable_capacity_shadow:
            return False
        if parents:
            packed.append(nid)
            self.stats["packed"] += 1
            if kernel.origin_credit is not None:
                kernel.origin_credit.reissue_packed(node, parents)
        info = dict(port=node.target_port, started=kernel.step_clock,
                    first_gain=node.mean_shadow_util_gain, packed_from=list(parents),
                    next_token=kernel._next_deferred_id)
        self.pending[nid] = dict(**info, version=_version(node), peers={})
        self.stats["opened"] += 1
        kernel.ledger.record(kernel.step_clock - 1, "kernel", "capacity_shadow",
                             target=nid, parents=(node.origin_ref,), details=info)
        # Reuse the slot and, for a stateful candidate, its actual register
        # image. The first window is not a single vote in the second test.
        node.shadow_trials = node.bad_streak = 0
        node.shadow_err_sum = node.shadow_ref_err_sum = 0.
        node.shadow_cost_sum = node.shadow_util_gain_sum = 0.
        node.shadow_gains.clear()
        node.selection_losses.clear()
        node.recent_errs.clear()
        if kernel.paired_readout is not None:
            kernel.paired_readout.restart(nid)
        if kernel.fair_review is not None:
            kernel.fair_review.history.pop(nid, None)
        return True

    def accepts_token(self, nid, token):
        row = self.pending.get(nid)
        return row is None or token >= row["next_token"]

    def on_fact(self, kernel, frozen, port, y):
        if not self.pending:
            return
        weight = kernel.config.cost_weight
        for nid, pred in frozen.shadow_preds[port].items():
            row = self.pending.get(nid)
            node = kernel.graph.nodes.get(nid)
            if not row or node is None or row["version"] != _version(node):
                continue
            loss = kernel._selection_loss(port, y, pred) + weight * frozen.shadow_costs[port][nid]
            self.stats["paired_steps"] += 1
            # Only compare peers continuously present since this window began.
            peers = row["peers"]
            if node.shadow_trials == 0:
                peers.update({key: dict(version=_version(peer), gains=[])
                              for key, peer in self._replaceable(kernel, node).items()})
            for key, entry in list(peers.items()):
                old = kernel.graph.nodes.get(key)
                if (key not in frozen.active_preds[port] or old is None
                        or entry["version"] != _version(old)):
                    del peers[key]
                    continue
                old_loss = kernel._selection_loss(port, y, frozen.active_preds[port][key])
                entry["gains"].append(old_loss + weight * frozen.active_costs[port][key] - loss)

    def admit(self, kernel, node, demoted):
        from .kernel import _lcb_and_winrate

        row = self.pending.get(node.node_id)
        if row is None:
            return True
        if row["version"] != _version(node):
            return False
        if not self._pressure(kernel, node):
            return True
        # A dormant chain could require several slots. Do not authorize a
        # cascade of untested replacements with evidence for only one.
        if any(dep in kernel.graph.nodes and not kernel.graph.nodes[dep].is_active for dep in node.deps):
            return False
        candidates = []
        for key, peer in self._replaceable(kernel, node).items():
            pair = row["peers"].get(key)
            if (not pair or pair["version"] != _version(peer)
                    or len(pair["gains"]) != node.shadow_trials):
                continue
            _, lower, _ = _lcb_and_winrate(pair["gains"], z=kernel.config.lcb_z)
            if lower > 0.:
                candidates.append((lower, key))
        if not candidates:
            self.stats["no_safe_exchange"] += 1
            return False
        lower, victim = max(candidates)
        kernel._demote_or_hibernate(kernel.graph.nodes[victim])
        kernel.graph.invalidate_topo()
        demoted.append(victim)
        row.update(replaced=victim, lower=lower)
        self.stats["exchanged"] += 1
        return True

    def finish(self, kernel, promoted, rejected):
        exchanged = set()
        for nid in (*promoted, *rejected):
            row = self.pending.pop(nid, None)
            if row is None:
                continue
            outcome = "promoted" if nid in promoted else "rejected"
            if "replaced" in row:
                exchanged.add(row["port"])
            self.stats[outcome] += 1
            if row["packed_from"]:
                self.stats["packed_" + outcome] += 1
            info = {k: v for k, v in row.items() if k not in ("peers", "version")}
            self.examples.setdefault(outcome, dict(info, entity=nid, settled=kernel.step_clock))
            kernel.ledger.record(kernel.step_clock - 1, "kernel", "capacity_outcome",
                                 target=nid, status=outcome, details=info)
        return exchanged

    def summary(self):
        return dict(self.stats, pending=len(self.pending), examples=deepcopy(self.examples))

    def export(self):
        return deepcopy(dict(stats=dict(self.stats), pending=self.pending, examples=self.examples))

    def restore(self, data):
        state = deepcopy(data)
        self.stats = Counter(state["stats"])
        self.pending, self.examples = state["pending"], state["examples"]
