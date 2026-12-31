"""Learn which rules to keep and which to revise on a passive input stream.

One live continuation and one private continuation differ at a single decision.
Neither receives feedback from this comparison until both have predicted and
settled the same future facts. Do not use logged observations as counterfactual
environment transitions when predictions change the external trajectory.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
from math import fsum, isfinite
from typing import TYPE_CHECKING

from core.arch.decision_improvement import Decision, DecisionImprover
from core.arch.internal_decision import InternalAction, InternalChoice, NodeDecisionPolicy, PairedOutcome
from core.arch.provenance import OperationRef

from .operators import ExprNode
from .trace_features import TRACE_NAMES

if TYPE_CHECKING:
    from .kernel import FrozenForecast
    from .runtime import SelfGrowingRuntime


@dataclass
class _Comparison:
    origin: OperationRef
    choice: InternalChoice
    vote: Decision
    executed: bool
    start_cost: float
    other: SelfGrowingRuntime
    before: tuple
    forecast: FrozenForecast | None = None
    live_errors: list[float] = field(default_factory=list)
    other_errors: list[float] = field(default_factory=list)


def _apply(runtime, report, eid, keep):
    if not keep:
        runtime.bound_exprs[eid].status = "archived"
        report["demoted"].append(eid)


_GROWTH = ("revision_attempts", "revision_trials", "children", "child_promotions",
           "child_uses", "child_gain", "reuse_uses", "reuse_gain", "royalty_earned")
_FEATURES = ("inputs", "operations", "depth", "lifted", "trace_observed",
             *TRACE_NAMES, *_GROWTH)


def _history(runtime, origin):
    stats = runtime.kernel.ledger.growth_stats.get(origin)
    return tuple(float(getattr(stats, name, 0.)) for name in _GROWTH)


def _features(runtime, be):
    """No cell, variable, program id, task name or label is a coordinate."""
    rule = be.expr
    if isinstance(rule, ExprNode):
        structure = (len(set(rule.referenced_vars())), rule.size(), rule.depth())
    else:
        structure = (len(rule.inputs), rule.tape.size, 0)
    trace = be.trace_features
    return (*structure, len(be.lifted_parents), bool(trace),
            *(trace or (0.,) * len(TRACE_NAMES)), *_history(runtime, be.origin_ref))


def _anchor_features(runtime, be):
    return (be.recent_err_ema, be.mean_shadow_gain, be.live_uses,
            be.live_mae_gain_sum / max(1, be.live_uses), be.status == "active",
            *_features(runtime, be))


def _details(gate, choice, vote, executed, paired):
    trial = gate.candidate
    return dict(initial=vote.initial, suggested=vote.suggested, executed=executed,
                paired=paired, expected=choice.expected, rule=vote.rule, trial=vote.trial,
                candidate=trial.expression if trial else None,
                readings=tuple(zip(vote.names, vote.readings, strict=True)))


class RetentionPolicy:
    """A transferable checkpoint. Each runtime owns its private comparison.

    shadow learns while leaving the original policy in control. active also
    executes validated decisions. frozen executes without creating new trials.
    """

    modes = ("shadow", "active", "frozen")
    names = ("error", "baseline_error", "recent_error", "mean_live_gain",
             "shadow_gain", "uses", "active_count", "previous_error",
             "disagreement", "initial_keep", "revision_budget", *_FEATURES)
    anchor_names = ("error", "revision_budget", *("delta_" + name for name in
                    ("recent_error", "shadow_gain", "uses", "mean_live_gain", "active", *_FEATURES)))

    def __init__(self, *, mode="shadow", horizon=12, window=8, capacity=128, price=1.):
        if mode not in self.modes:
            raise ValueError("unknown retention mode")
        if type(horizon) is not int or horizon < 1 or not isfinite(price) or price < 0:
            raise ValueError("invalid retention horizon or cost")
        self.mode, self.horizon, self.price = mode, horizon, price
        self.value = NodeDecisionPolicy(self.names, ("retain",), capacity=capacity, limit_to_support=True)
        self.gate = DecisionImprover((*self.names, "expected_gain"), window=window, capacity=capacity)
        self.anchor_value = NodeDecisionPolicy(self.anchor_names, ("revise",), capacity=capacity,
                                               limit_to_support=True)
        self.anchor_gate = DecisionImprover((*self.anchor_names, "expected_gain"),
                                            window=window, capacity=capacity)
        self.pending: _Comparison | None = None
        self.shadow_cost = 0.

    def fork(self, *, mode=None):
        """Carry only completed learning. Both model updates return new versions."""
        out = copy(self)
        if mode is not None:
            if mode not in self.modes:
                raise ValueError("unknown retention mode")
            out.mode = mode
        out.pending = None
        out.shadow_cost = 0.
        return out

    def _continuation(self, runtime):
        # The reference policy in shadow mode is the original runtime. In
        # active mode both branches use the same fixed version until reunion.
        policy = self.fork(mode="frozen") if self.mode == "active" else None
        return deepcopy(runtime, {id(self): policy})

    @staticmethod
    def _budget(runtime):
        return (min(runtime.gcfg.revision_budget, runtime.kernel.config.max_search_trials)
                if runtime.revision_monitor is not None else 0)

    def decide(self, runtime, receipt, report):
        initial = report.pop("initial_keep")
        eid = receipt.chosen_expr_id
        be = runtime.bound_exprs[eid]
        readings = (report["formal_err"], report["baseline_err"], be.recent_err_ema,
                    be.live_mae_gain_sum / be.live_uses, be.mean_shadow_gain, float(be.live_uses),
                    float(len(runtime.store.active_exprs())), receipt.node_map["sm.surprise"],
                    abs(receipt.formal_pred - receipt.baseline_pred), float(initial),
                    self._budget(runtime), *_features(runtime, be))
        action = InternalAction("retain", (eid, be.origin_ref), readings)
        choice = self.value.choose((action,))
        vote = self.gate.decide((*readings, choice.expected), initial)
        keep = initial if self.mode == "shadow" else vote.suggested
        paired = self.mode != "frozen" and self.pending is None
        details = _details(self.gate, choice, vote, keep, paired)
        if paired:
            # No pending kernel receipt here. Fork before reset, search or wake.
            # Subsequent decisions on both branches use the same frozen policy.
            other = self._continuation(runtime)
            alternative = deepcopy(report)
            other.kernel.ledger.record(
                receipt.fact_index, "retention", "archive" if keep else "retain",
                status="shadow", parents=(be.origin_ref,), target=eid, version=vote.revision,
                details=dict(details, executed=not keep))
            _apply(other, alternative, eid, not keep)
            start = runtime.kernel.total_cost_spent
            other._finish_fact(receipt, alternative)
            self.shadow_cost += other.kernel.total_cost_spent - start
        record = runtime.kernel.ledger.record(
            receipt.fact_index, "retention", "retain" if keep else "archive",
            parents=(be.origin_ref,), target=eid, version=vote.revision, details=details)
        if paired:
            history = _history(runtime, be.origin_ref)
            self.pending = _Comparison(record.ref, choice, vote, keep, start, other, (history, history))
        _apply(runtime, report, eid, keep)
        report["retention"] = dict(details, target=eid, version=vote.revision)

    def choose_anchor(self, runtime, receipt, report, ctx_key, initial):
        """Try one other verified anchor under the ordinary revision budget.

        Both branches still owe normal holdout, shadow and capacity checks.
        Choosing a sleeping expression as a starting point never wakes it.
        """
        base = _anchor_features(runtime, initial)
        context = (report["formal_err"], self._budget(runtime))

        def alternatives():
            for be in runtime.bound_exprs.values():
                if be is initial or not be.shadow_verified or be.status not in ("active", "archived"):
                    continue
                delta = tuple(v - u for u, v in zip(base, _anchor_features(runtime, be), strict=True))
                yield InternalAction("revise", (be.expr_id, be.origin_ref, initial.expr_id, initial.origin_ref),
                                     (*context, *delta))

        choice = self.anchor_value.choose(alternatives())
        if choice is None:
            return initial
        eid, origin, _, _ = choice.action.objects
        candidate = runtime.bound_exprs[eid]
        vote = self.anchor_gate.decide((*choice.action.readings, choice.expected), False)
        switch = self.mode != "shadow" and vote.suggested
        selected, opposite = (candidate, initial) if switch else (initial, candidate)
        paired = self.mode != "frozen" and self.pending is None
        details = dict(_details(self.anchor_gate, choice, vote, switch, paired),
                       reference=initial.expr_id, alternative=eid)
        parents = (initial.origin_ref, origin)
        if paired:
            other = self._continuation(runtime)
            start = runtime.kernel.total_cost_spent
            other.kernel.ledger.record(
                receipt.fact_index, "retention", "select_anchor", status="shadow",
                parents=parents, target=opposite.expr_id, version=vote.revision,
                details=dict(details, executed=not switch))
            other._run_revision(receipt, ctx_key, other.bound_exprs[opposite.expr_id])
            self.shadow_cost += other.kernel.total_cost_spent - start
        record = runtime.kernel.ledger.record(
            receipt.fact_index, "retention", "select_anchor", parents=parents,
            target=selected.expr_id, version=vote.revision, details=details)
        if paired:
            before = tuple(_history(runtime, ref) for ref in parents)
            self.pending = _Comparison(record.ref, choice, vote, switch, start, other, before)
        report["anchor_decision"] = dict(details, target=selected.expr_id, version=vote.revision)
        return selected

    def predict_other(self, receipt):
        pair = self.pending
        if pair is None:
            return
        # Each branch derives its own working memory and instruction readings.
        store = pair.other.store
        external = {k: receipt.node_map[k] for k in (*store.obs_names, *store.context_names)}
        pair.forecast = pair.other.predict(external)
        self.shadow_cost += pair.forecast.eval_cost_spent

    def cancel(self, runtime, reason):
        """An external intervention invalidates the common continuation."""
        if self.pending is not None:
            runtime.kernel.ledger.record(
                runtime.kernel.fact_clock, "retention", "cancel_retention", status="cancelled",
                parents=(self.pending.origin,), reason=reason)
            self.pending = None

    def observe(self, runtime, receipt, report):
        if "retention" in report:
            report["retention"]["final_status"] = runtime.bound_exprs[receipt.chosen_expr_id].status
        pair = self.pending
        if pair is None or pair.origin.fact == receipt.fact_ref:
            return
        if pair.forecast is None or pair.forecast.fact_ref != receipt.fact_ref:
            raise RuntimeError("unmatched retention forecasts")
        before = pair.other.kernel.total_cost_spent
        alt = pair.other.settle(pair.forecast, report["actual_y"])
        self.shadow_cost += pair.other.kernel.total_cost_spent - before
        pair.forecast = None
        pair.live_errors.append(report["formal_err"])
        pair.other_errors.append(alt["formal_err"])
        if len(pair.live_errors) < self.horizon:
            return

        live = (fsum(pair.live_errors), runtime.kernel.total_cost_spent - pair.start_cost)
        other = (fsum(pair.other_errors), pair.other.kernel.total_cost_spent - pair.start_cost)
        alt_result, base_result = (live, other) if pair.executed else (other, live)
        outcome = PairedOutcome(pair.choice, -base_result[0] - self.price * base_result[1],
                                -alt_result[0] - self.price * alt_result[1])
        anchor = pair.choice.action.kind == "revise"
        model, judge = (self.anchor_value, self.anchor_gate) if anchor else (self.value, self.gate)
        value = model.updated(outcome)
        gate = judge.updated(pair.vote, outcome.gain)
        start = pair.origin.fact.index
        details = dict(start=start, end=receipt.fact_index, price=self.price, gain=outcome.gain,
                       expected=pair.choice.expected, residual=outcome.gain - pair.choice.expected,
                       executed=pair.executed, initial=pair.vote.initial, suggested=pair.vote.suggested)
        # These deltas explain how the branches diverged. Benefits and costs
        # already enter the paired result above and are not paid again.
        objects = pair.choice.action.objects
        hosts = (pair.other, runtime) if pair.executed else (runtime, pair.other)
        labels = ("reference", "alternative") if anchor else ("archive", "keep")
        origins = (objects[-1], objects[1])
        for name, host, origin, before, result in zip(
                labels, hosts, origins, pair.before, (base_result, alt_result), strict=True):
            details[name + "_error"], details[name + "_cost"] = result
            after = _history(host, origin)
            details[name + "_growth"] = dict(zip(_GROWTH, (b - a for a, b in zip(before, after, strict=True)),
                                                  strict=True))
        kind = "anchor" if anchor else "retention"
        runtime.kernel.ledger.record(
            receipt.fact_index, "retention", "compare_" + kind, phase="feedback",
            parents=(pair.origin,), target=pair.choice.action.objects[0],
            version=pair.vote.revision, details=details)
        if anchor:
            self.anchor_value, self.anchor_gate = value, gate
        else:
            self.value, self.gate = value, gate
        self.pending = None
        report[kind + "_feedback"] = details
