"""Move promising private proposals into *fresh* bounded public shadow trials.

The existing shadow pool is the queue. There is no second unbounded archive
and no extra editor pull. Only the normal validator can grant authority.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

from .graph import GraphNode
from .origin_credit import _version


def discovery_source(kernel, port, action, plan, *, kind, **details):
    """Identify the operation at issue time, before the next meta decision."""
    source = dict(kind=kind, step=kernel.step_clock, port=port, action=action,
                  plan=dict(plan), stream=kernel.ledger.stream, **details)
    policy = kernel.regulation
    if policy is not None:
        ctrl = policy.owner.plasticity_ctrl
        if ctrl is not None:
            meta = ctrl.meta
            source["probe"] = bool(ctrl._win_is_probe.get(port, False))
            source["plasticity"] = ctrl.plasticity.get(port)
            nid = meta.decision_rule(port)
            if nid is not None:
                source["meta_rule"] = nid
                source["meta_window"] = meta._open_decisions[port]
                if nid in meta.meta_agent.graph.nodes:
                    source["meta_version"] = _version(meta.meta_agent.graph.nodes[nid])
        if policy.study is None and policy._proposal is not None and policy._proposal[0] == port:
            # Under paired control the absolute predictor only observes, it
            # does not choose the plan. Never attribute a switch to it.
            nid = policy._proposal[2].chosen_nodes["study"]
            if nid is not None and nid in policy.model.graph.nodes:
                source["study_rule"] = nid
                source["study_version"] = _version(policy.model.graph.nodes[nid])
        if kind == "live" and policy.study is not None and policy.study._attempt is not None:
            trial, _ = policy.study._attempt
            source.update(axis=trial.axis, switched=trial.switched, fork_id=policy.study.stats["forks"] - 1)
    return source


class CandidateRetention:
    def __init__(self, owner):
        self.owner = owner
        self.stats = Counter()
        self.pending = {}
        self.examples = {}
        self.used = set()

    def offer(self, trial):
        from .kernel import _lcb_and_winrate
        from .review_candidate import register_review

        if trial.other is None or not trial.advantages or not trial.source:
            return
        self.stats["offered"] += 1
        k = self.owner.kernel
        port = trial.port
        # Compare the private program to the *formal* forecast, even when
        # the live editor itself produced a separate unverified proposal.
        mean, _, _ = _lcb_and_winrate(trial.advantages, k.config.lcb_z)
        win = mean > 0.
        if win:
            self.stats["first_won"] += 1
        else:
            # Reject clear losses. Keep at most one inconclusive case per
            # port, including rare memory policies with no informative hits.
            _, loss_bound, _ = _lcb_and_winrate([-v for v in trial.advantages], k.config.lcb_z)
            if loss_bound > 0.:
                self.stats["clear_loss"] += 1
                return
            if (k.fair_review.uncertain_busy(k, port) if k.fair_review is not None else
                    any(r["port"] == port and not r["won"] for r in self.pending.values())):
                self.stats["uncertain_busy"] += 1
                return
        source = trial.source
        g = k.graph
        if any(dep not in g.nodes or g.nodes[dep].created_step != version
               for dep, version in source["dependency_versions"].items()):
            self.stats["stale"] += 1
            return
        node, reason = register_review(k, trial.other, source=source)
        if node is None:
            self.stats["skipped_" + reason] += 1
            return
        eid = node.node_id if isinstance(node, GraphNode) else node.policy_id
        self.stats["registered"] += 1
        self.stats["uncertain"] += int(not win)
        self.pending[eid] = dict(port=port, won=win, first_gain=mean, issued=k.step_clock,
                                 axis=trial.axis, fork_id=source["fork_id"],
                                 expression=node.display() if isinstance(node, GraphNode) else node.format())
        if k.origin_credit is not None:
            k.origin_credit.record_issue(node, source=source)

    def on_fact(self, frozen, port, y):
        """Measure actual outputs, never count a vote or a shadow as a use."""
        k = self.owner.kernel
        hit = frozen.chosen_memory_hits[port]
        eid = hit.policy_id if hit else frozen.chosen_nodes[port]
        if eid is None:
            return
        if hit:
            entity = k.graph.memory.policies.get(eid)
        else:
            if eid not in frozen.active_preds[port]:
                return
            entity = k.graph.nodes.get(eid)
        if entity is None or entity.origin_ref.lane != "review":
            return
        self.stats["chosen"] += 1
        if eid not in self.used:
            self.stats["used_entities"] += 1
            self.used.add(eid)
        ref = frozen.rule_preds[port] if hit else frozen.baseline_preds[port]
        cost = hit.read_cost if hit else frozen.chosen_costs[port]
        net = (k._selection_loss(port, y, ref) - k._selection_loss(port, y, frozen.formal_preds[port])
               - k.config.cost_weight * cost)
        self.stats["net_gain"] += net
        self.examples.setdefault("used", dict(step=frozen.step, entity=eid, net=net))

    def outcomes(self, promoted, rejected, gains):
        """Separate review outcomes from live edits, even if F4 removed the entity."""
        reviewed = set()
        for outcome, ids in (("promoted", promoted), ("rejected", rejected)):
            for eid in ids:
                info = self.pending.pop(eid, None)
                if info is None:
                    continue
                reviewed.add(eid)
                self.stats[outcome] += 1
                if outcome == "promoted" and not info["won"]:
                    self.stats["recovered"] += 1
                self.examples.setdefault(outcome, dict(info, entity=eid, gain=gains.get(eid),
                                                       settled=self.owner.kernel.step_clock))
        g = self.owner.graph
        # Dormant programs can return. Only release identities that cannot.
        self.used = {eid for eid in self.used if (n := g.nodes.get(eid) or g.memory.policies.get(eid))
                     is not None and n.status != "archived"}
        return reviewed

    def summary(self):
        return dict(self.stats, pending=len(self.pending), examples=deepcopy(self.examples))

    def export(self):
        return dict(stats=dict(self.stats), pending=deepcopy(self.pending), used=sorted(self.used),
                    examples=deepcopy(self.examples))

    def restore(self, data):
        self.stats = Counter(data["stats"])
        self.pending = deepcopy(data["pending"])
        self.used = set(data["used"])
        self.examples = deepcopy(data["examples"])
