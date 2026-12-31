"""Use the existing symbolic learner for decisions *about* computations.

One extra paired forecast per external step is the resource bound. The supervisor
never sees an unobserved alternative action's outcome. A sleeping computation is
a private read, not another training event. The actor can change allocation but
cannot edit the pending receipt, promote an unverified rule or bypass a cap.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .rule_experience import RULE_OBSERVATIONS, rule_observations

if TYPE_CHECKING:
    from .agent import UnifiedSelfGrowingAgent
    from .kernel import FrozenStep

# These are operand addresses, not a list of conditions for sleeping or waking.
_SWITCHES = ("focus_tail", "deep_compose", "sparse_surprise", "passive_priority")
_SIGNALS = ("cost", "gap", "search_cost", "branch_count", "horizon", "leaf_value")
_SOURCES = (
    "loss", "default_loss", "short_error", "long_error", "response_credit",
    "response_gain", "previous_cost", "previous_gap", "previous_search_cost",
    "previous_branch_count", "previous_horizon", "previous_leaf_value",
    "prediction", "reference", "distance", "cost", "support", "gain", "credit",
    "uses", "dependents", "wake_count", "inactive", "retrieved", "budget", *_SWITCHES,
)


@dataclass(frozen=True)
class Review:
    port: str
    entity: str
    operation: str
    value: float
    reference: float
    cost: float
    forecast: FrozenStep
    vote: bool | None


class InternalPolicy:
    """Bounded self-observation. Only the outer learner owns one such graph."""

    def __init__(self, owner: UnifiedSelfGrowingAgent, seed: int, *, model=None,
                 enable_paired_study=True, enable_candidate_review=False):
        from .paired_study import PairedStudy
        from .agent import UnifiedSelfGrowingAgent
        from .kernel import UnifiedKernelConfig

        self.owner = owner
        sources = _SOURCES
        if owner.kernel.config.enable_rule_experience:
            sources += RULE_OBSERVATIONS
        self.model = model or UnifiedSelfGrowingAgent(
            sources, ("reuse", "study"), memory_max_slots=0, seed=seed,
            stream="internal", kernel_config=UnifiedKernelConfig(max_shadow_per_port=1),
            sparse_inputs=True,
        )
        # Restored programs refer to the original operand layout. Preserve it
        # even on older streams that already collected rule facts.
        self.observe_rules = (owner.kernel.config.enable_rule_experience
                              and set(RULE_OBSERVATIONS).issubset(self.model.graph.input_names))
        self.model.sparse_inputs = True
        self.model.editor.non_temporal_ports.update(self.model.graph.target_names)
        self.model.editor.isolate_target_ports = True
        self.model.graph.balance_history = True
        self.rng = np.random.default_rng(seed + 719)
        self.pending = {}
        self._proposal = None
        self.plans = {}
        self.counts = {}
        self.verified = {}
        self.evidence = {}
        self.last = {}
        owner.editor.control_provider = self.control
        owner.editor.on_proposal = self.proposed
        self.study = None
        if enable_paired_study and owner.activity is not None:
            self.study = PairedStudy(owner, enable_candidate_review=enable_candidate_review)
        if owner.activity is not None:
            owner.editor.on_attempt = self.attempted

    def _count(self, name):
        self.counts[name] = self.counts.get(name, 0) + 1

    def _context(self, port):
        graph = self.owner.graph
        blocks = graph.experience.latest(port)
        row = dict(loss=graph.port_err_ema[port], default_loss=graph.port_base_err_ema[port])
        if blocks:
            row["short_error"] = blocks[0].mean["error"]
            row["long_error"] = blocks[-1].mean["error"]
            for key in _SIGNALS:
                row["previous_" + key] = blocks[0].mean.get("signal." + key, 0.)
        if self.owner.passive is not None:
            sites = self.owner.passive.sites.get(port, {})
            if sites:
                row["response_credit"] = max(s.credit for s in sites.values())
                row["response_gain"] = max(s.gain for s in sites.values())
        return row

    def _trusted(self, forecast, target):
        nid = forecast.chosen_nodes[target]
        node = self.model.graph.nodes.get(nid)
        return node is not None and node.status == "consolidated"

    def review(self, node_map, rule, baseline, hits, active, costs, *, read_only):
        """Freeze one opportunity before y. Rotate private execution across candidates."""
        graph = self.owner.graph
        candidates = [(p, h.policy_id, "read") for p, h in hits.items() if h is not None]
        for nid, nd in graph.nodes.items():
            if nd.status == "consolidated" and nid in active[nd.target_port]:
                candidates.append((nd.target_port, nid, "retain"))
            elif (nd.status == "dormant" and not nd.stateful
                  and graph.all_deps_available(nd, node_map) and self.owner.kernel.permitted(nd)):
                candidates.append((nd.target_port, nid, "recall"))
        if not candidates:
            return None, 0., False
        idx = self.counts.get("opportunities", 0) % len(candidates)
        port, nid, op = candidates[idx]
        row = self._context(port)
        extra = 0.
        if op == "read":
            hit = hits[port]
            pred, ref, cost = hit.predicted_value, rule[port], hit.read_cost
            policy = graph.memory.policies[nid]
            row.update(retrieved=1., distance=hit.distance, uses=policy.live_hits,
                       credit=policy.royalty_earned, support=policy.shadow_hits)
        else:
            nd = graph.nodes[nid]
            if op == "recall":
                pred, run = graph.evaluate_node_forward(nd, node_map, trace=False)
                cost = extra = run.cost * self.owner.kernel.config.tape_step_cost
                if pred is None:
                    return None, extra, True
                pred = self.owner.kernel.bounded(port, pred)
            else:
                pred, cost = active[port][nid], costs[port][nid]
            ref = baseline[port]
            row.update(uses=nd.live_uses, credit=nd.royalty_gain, wake_count=nd.wake_count,
                       inactive=float(op == "recall"), support=len(nd.selection_losses),
                       gain=sum(b - e for e, b in nd.selection_losses) / max(1, len(nd.selection_losses)),
                       dependents=sum(n.is_active and nid in n.deps for n in graph.nodes.values()))
            if self.observe_rules:
                row.update(rule_observations(nd, graph.history))
        row.update(prediction=pred, reference=ref, cost=cost)
        fr = self.model.preview(row) if read_only else self.model.predict(row)
        sign = fr.formal_preds["reuse"] > 0.
        key = (fr.chosen_nodes["reuse"], op)
        # Until the learned choice beats the neutral prediction on subsequent
        # paired observations it has no authority. A vote is never its own label.
        vote = sign if self._trusted(fr, "reuse") and self.verified.get(key, 0.) > 0. else None
        return Review(port, nid, op, pred, ref, cost, fr, vote), extra + fr.eval_cost_spent, False

    def _train(self, fr, target, gain, *, allow_edits):
        # No intervening operation can be performed on this private graph from
        # freeze to settle. Reuse the original pre-outcome prediction verbatim.
        kernel = self.model.kernel
        before = kernel.total_cost_spent
        self.model.settle(fr, {target: gain}, allow_edits=allow_edits)
        return kernel.total_cost_spent - before

    def observe(self, trial, targets, *, allow_edits=True, failed=False):
        if failed:
            self._count("opportunities")
            self._count("unavailable")
        if trial is None:
            return 0.
        self._count("opportunities")
        p, nid, op = trial.port, trial.entity, trial.operation
        if p not in targets:
            self.model.kernel.cancel_pending()
            return 0.
        y = targets[p]
        k = self.owner.kernel
        gain = (k._selection_loss(p, y, trial.reference) - k._selection_loss(p, y, trial.value)
                - k.config.cost_weight * trial.cost)
        fr = trial.forecast
        key = (fr.chosen_nodes["reuse"], op)
        if key[0] is not None:
            forecast = fr.formal_preds["reuse"]
            self.verified[key] = self.verified.get(key, 0.) + abs(gain) - abs(gain - forecast)
        self._count(op)
        if trial.vote is not None:
            self._count("learned_" + op)
        self.last[p] = {"node": nid, "operation": op, "vote": trial.vote, "gain": gain,
                        "program": key[0], "estimate": fr.formal_preds["reuse"]}
        if op == "recall":
            self.evidence[nid] = self.evidence.get(nid, 0.) + gain
        return self._train(fr, "reuse", gain, allow_edits=allow_edits)

    def wake(self, trial, targets, removed):
        """Only a previously consolidated, independently rechecked rule can return."""
        if (trial is None or trial.operation != "recall" or trial.port not in targets
                or not trial.vote or self.evidence.get(trial.entity, 0.) <= 0.):
            return []
        g = self.owner.graph
        nd = g.nodes.get(trial.entity)
        if (not nd or nd.status != "dormant" or nd.node_id in removed
                or not all(d in g.input_names or (d in g.nodes and g.nodes[d].is_active)
                           for d in nd.deps)):
            return []
        self.owner.kernel.reactivate(nd)
        self._count("woken")
        return [nd.node_id]

    def control(self, port):
        """Select one feasible variation or use the original single-plan learner."""
        self._proposal = None
        field = self.owner.activity
        if field is None:
            return {}
        ceiling = max(1, field.config.trial_budget)
        current = self.owner.editor.bootstrap_control
        paired = self.study is not None and bool(self.owner.editor.control_context)
        if paired:
            test = self.study.choose(port, current)
            if test is not None:
                axis, challenger, estimate, mutate = test
        else:
            challenger = dict(self.plans.get(port, current))
            index = int(self.rng.integers(len(_SWITCHES) + 1))
            if index == len(_SWITCHES):
                challenger["trial_budget"] = int(self.rng.integers(field.config.rounds, ceiling + 1))
            else:
                name = _SWITCHES[index]
                challenger[name] = 1 - current[name] if name in current else int(self.rng.integers(2))
        row = self._context(port)

        def view(plan):
            return self.model.preview({**row, **{s: plan.get(s, -1.) for s in _SWITCHES},
                                      "budget": plan.get("trial_budget", 0) / ceiling})
        if paired:
            # A study label for a single successful proposal does not identify
            # the marginal effect of changing one operand. Use paired evidence.
            plan = current
            if test is not None:
                plan, other = (challenger, current) if mutate else (current, challenger)
                self.study.begin(port, axis, plan, other, estimate, mutate)
                if mutate:
                    self._count("learned_plan")
            choice = view(plan)
            cost = choice.eval_cost_spent
        else:
            a, b = view(current), view(challenger)
            cost = a.eval_cost_spent + b.eval_cost_spent
            mutate = self._trusted(b, "study") and (
                b.formal_preds["study"] > max(0., a.formal_preds["study"])
            )
            if mutate:
                self._count("learned_plan")
            plan, choice = (challenger, b) if mutate else (current, a)
        self.owner.kernel.charge_cost(cost, phase="research", kind="compare_controls", target=port)
        self._proposal = (port, dict(plan), choice, len(self.owner.kernel.ledger.ordered_refs))
        return dict(plan)

    def attempted(self, port, action, proposal):
        if self.study is None:
            self._proposal = None
            return
        if proposal is None:
            if self._proposal is None:
                return
            cost = self.owner.kernel.edit_cost_since(self._proposal[3])
            self._proposal = None
        else:
            entity = proposal.node_id if hasattr(proposal, "node_id") else proposal.policy_id
            cost = self.pending[entity][2]
        self.study.attempted(port, action, proposal, max(0., cost))

    def proposed(self, port, entity):
        if self._proposal is None:
            return
        p, plan, choice, before = self._proposal
        self._proposal = None
        if p != port:
            return
        kernel = self.model.kernel
        kernel.ensure_ready()
        if choice.step != kernel.step_clock:
            raise RuntimeError("Stale research decision")
        # Only a proposal that actually ran can earn a future research label.
        # No learning between this selection and its one-shot receipt.
        edit_cost = self.owner.kernel.edit_cost_since(before)
        accepted = self.model.predict(choice.node_values)
        self.owner.kernel.charge_cost(accepted.eval_cost_spent, phase="edit", kind="reserve_control", target=port)
        key = kernel.defer(accepted, port="study")
        self.pending[entity] = (key, plan, edit_cost)

    def feedback(self, report, *, allow_edits=True):
        kernel = self.model.kernel
        before = kernel.total_cost_spent
        measured = report.get("validation_gains", {})
        delayed = self.owner.long_credit
        for entity, _, port, reward in report.get("long_credit_records", report.get("edit_outcome_records", ())):
            if entity not in self.pending:
                continue
            key, plan, cost = self.pending.pop(entity)
            if delayed is None and entity not in measured:
                kernel.discard_deferred(key)
                continue
            gain = (measured[entity] if delayed is None else reward) - self.owner.kernel.config.cost_weight * cost
            self.model.settle(kernel.resume_delayed(key), {"study": gain}, allow_edits=allow_edits)
            self._count("settled_plan")
            if gain > 0. and (delayed is not None or entity in report["promoted"]):
                self.plans[port] = plan
        for key in tuple(self.verified):
            nd = self.model.graph.nodes.get(key[0])
            if nd is None or nd.status == "archived":
                self.verified.pop(key)
        # When a dependency vanished no result can legitimately be attributed.
        g = self.owner.graph
        for entity in list(self.pending):
            if delayed is not None and entity in delayed.pending:
                continue
            candidate = g.nodes.get(entity) or g.memory.policies.get(entity)
            if candidate is None or candidate.status != "shadow":
                kernel.discard_deferred(self.pending.pop(entity)[0])
        return kernel.total_cost_spent - before
