"""Bounded, prequential comparisons of edits. Never issue counterfactual rewards.

The unit of evidence is one attempted edit, not one vote per predicted frame.
An absent proposal keeps the already frozen production forecast. If both sides
are empty only the observed resource difference exists.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
from math import fsum

from .graph import GraphNode
from .memory import EpisodicMemoryBank, WritePolicy


def _private(proposal, memory):
    """Detach a candidate, including any mutable Tape or memory feedback."""
    if not isinstance(proposal, WritePolicy):
        return deepcopy(proposal)
    bank = copy(memory)
    pid = proposal.policy_id
    bank.policies = {pid: deepcopy(proposal)}
    bank.cases = {k: deepcopy(c) for k, c in memory.cases.items() if c.policy_id == pid}
    return bank


def _forecast(kernel, candidate, inputs, formal, rule):
    if candidate is None:
        return formal, 0.
    if isinstance(candidate, EpisodicMemoryBank):
        policy, = candidate.policies.values()
        if not kernel.permitted(policy) or not all(k in inputs for k in policy.key_names):
            return None, 0.
        hit = candidate.read_for_policy(policy, inputs, rule)
        value = kernel.config.bounded(policy.target_port, hit.predicted_value) if hit else formal
        return value, candidate.read_cost
    if not kernel.permitted(candidate) or not kernel.graph.all_deps_available(candidate, inputs):
        return None, 0.
    value, run = kernel.graph.evaluate_node_forward(candidate, inputs, trace=False)
    pred = None if value is None else kernel.config.bounded(candidate.target_port, value)
    return pred, run.cost * kernel.config.tape_step_cost


def _feedback(kernel, candidate, frozen, y, rule):
    if isinstance(candidate, EpisodicMemoryBank):
        policy, = candidate.policies.values()
        _, cost = candidate.maybe_write(policy, frozen.node_values, actual_y=y, base_pred=rule,
                                        step=frozen.step)
        rent, _ = candidate.charge_rent_and_evaporate(frozen.step)
        return cost + rent
    if candidate is not None and candidate.stateful:
        run = kernel.graph.step_node_feedback(candidate, frozen.node_values, y, trace=False)
        return run.cost * kernel.config.tape_step_cost
    return 0.


@dataclass
class Comparison:
    port: str
    axis: str
    # Orient gains as larger setting minus smaller setting even after a switch.
    direction: int
    estimate: float | None
    switched: bool
    live_cost: float
    other_cost: float
    live: GraphNode | EpisodicMemoryBank | None = None
    other: GraphNode | EpisodicMemoryBank | None = None
    n: int = 0
    delta: float = 0.
    cost_delta: float = 0.
    source: dict | None = None
    advantages: list[float] = field(default_factory=list)


@dataclass
class Evidence:
    attempts: int = 0
    switched: int = 0
    changed: int = 0
    cost_only: int = 0
    measured: int = 0
    censored: int = 0
    checked: int = 0
    # Forecast accuracy against predicting no effect, on subsequent trials.
    check_sign: int = 0
    checks: list[float] = field(default_factory=list)
    gains: list[float] = field(default_factory=list)

    def estimate(self, config):
        from .kernel import _lcb_and_winrate

        if len(self.gains) < max(2, config.min_shadow_trials):
            return None
        mean = fsum(self.gains) / len(self.gains)
        sign = 1 if mean > 0. else -1
        _, bound, _ = _lcb_and_winrate([sign * g for g in self.gains], config.lcb_z)
        return mean if bound > 0. else None

    def verified(self, config):
        from .kernel import _lcb_and_winrate

        prediction = self.estimate(config)
        return (prediction is not None and prediction * self.check_sign > 0.
                and len(self.checks) >= max(2, config.min_shadow_trials)
                and _lcb_and_winrate(self.checks, config.lcb_z)[1] > 0.)

    def update(self, comparison, net, config):
        limit = max(config.min_shadow_trials, config.consolidate_min_uses, 2)
        if comparison.estimate is not None:
            self.checked += 1
            sign = 1 if comparison.estimate > 0. else -1
            if self.check_sign != sign:
                self.checks.clear()
                self.check_sign = sign
            self.checks.append(abs(net) - abs(net - comparison.estimate))
            del self.checks[:-limit]
        self.gains.append(net)
        del self.gains[:-limit]


class PairedStudy:
    """At most one private edit per step and a bounded set of detached trials."""

    def __init__(self, owner, *, enable_candidate_review=False):
        from .candidate_retention import CandidateRetention

        self.owner = owner
        self.retention = CandidateRetention(owner) if enable_candidate_review else None
        self.stats = {}
        self.axes = {}
        self.pending = {}
        self.last_step = -1
        self.serial = 0
        self._attempt = None
        self.last = {}
        self._slot = None
        self._cursor = 0
        self.examples = {}

    def start_step(self, ports):
        """Rotate the single fork across ports with actual observations."""
        eligible = [p for p in ports if p not in self.owner.shortcut_ports]
        self._slot = None
        if eligible:
            self._slot = eligible[self._cursor % len(eligible)]
            self._cursor += 1

    def _add(self, name, amount=1):
        self.stats[name] = self.stats.get(name, 0) + amount

    def _axes(self, port):
        editor = self.owner.editor
        actions = editor.feasible_actions
        axes = []
        if port not in editor.balanced_sign_ports and ("compose" in actions or "branch" in actions):
            axes.append("focus_tail")
        if "compose" in actions or "tune" in actions:
            axes.append("deep_compose")
            cfg = self.owner.activity.config
            if cfg.trial_budget > cfg.rounds:
                axes.append("trial_budget")
        if "cultivate_memory" in actions:
            axes.append("sparse_surprise")
        if (self.owner.passive is not None and port not in editor.balanced_sign_ports
                and "compose" in actions and any(f.responses.get(port) for f in self.owner.graph.history)):
            axes.append("passive_priority")
        return axes

    def choose(self, port, current):
        """Plan from earlier evidence only. Rotate the one-axis interventions."""
        self._attempt = None
        k = self.owner.kernel
        axes = self._axes(port)
        if (not axes or self.last_step == k.step_clock or self._slot not in (None, port)
                or sum(c.port == port for c in self.pending.values()) >= k.config.max_shadow_per_port):
            return None
        for axis in axes:
            self.axes.setdefault((port, axis), Evidence())
        axis = min(axes, key=lambda name: self.axes[port, name].attempts)
        evidence = self.axes[port, axis]
        alternative = dict(current)
        if axis == "trial_budget":
            cfg = self.owner.activity.config
            alternative[axis] = (cfg.trial_budget if current[axis] < cfg.trial_budget
                                 else max(cfg.rounds, cfg.trial_budget // 2))
        else:
            alternative[axis] = 1 - current[axis]
        direction = 1 if alternative[axis] > current[axis] else -1
        estimate = evidence.estimate(k.config)
        switch = (estimate is not None and direction * estimate > 0. and evidence.verified(k.config))
        return axis, alternative, estimate, switch

    def begin(self, port, axis, live, other, estimate, switched):
        from .edit_fork import fork_edit

        k = self.owner.kernel
        editor = self.owner.editor
        banks = []
        action, proposal, cost = fork_edit(editor, port, other, editor.control_context, memory_out=banks)
        # Bill the experiment once, outside the live edit's plasticity window.
        k.charge_cost(cost, phase="research", kind="paired_edit", target=port)
        self._add("fork_cost", cost)
        self.last_step = k.step_clock
        direction = 1 if other[axis] > live[axis] else -1
        trial = Comparison(port, axis, direction, estimate, switched, 0., cost,
                           other=_private(proposal, banks[0] if banks else None))
        if self.retention is not None and proposal is not None:
            from .candidate_retention import discovery_source

            deps = proposal.deps if isinstance(proposal, GraphNode) else proposal.key_names
            versions = {d: k.graph.nodes[d].created_step for d in deps if d in k.graph.nodes}
            trial.source = discovery_source(
                k, port, action, other, kind="review", axis=axis, fork_id=self.stats.get("forks", 0),
                dependency_versions=versions, switched=switched, discovery_cost=cost,
            )
        self._attempt = trial, action
        ev = self.axes[port, axis]
        ev.attempts += 1
        ev.switched += int(switched)
        self._add("forks")
        if switched:
            self._add("changed_" + axis)

    def attempted(self, port, action, proposal, cost):
        self._add("attempts")
        self._add("live_edit_cost", cost)
        self._add("action_" + action)
        if proposal is None:
            self._add("empty")
            if cost > 0.:
                self._add("paid_empty")
                self._add("empty_cost", cost)
        if self._attempt is None:
            return
        trial, other_action = self._attempt
        self._attempt = None
        assert trial.port == port
        trial.live_cost = cost
        if action != other_action:
            self._add("action_changed")
        if abs(cost - trial.other_cost) > 1e-10:
            self._add("cost_changed")
        # Equal display strings are insufficient. Compare exact programs,
        # numerical parameters and initial registers before skipping execution.
        same = (isinstance(proposal, GraphNode) and isinstance(trial.other, GraphNode)
                and all(getattr(proposal, k) == getattr(trial.other, k)
                        for k in ("program", "image", "scale", "bias", "stateful", "deps")))
        if same or (trial.other is None and proposal is None):
            self.axes[port, trial.axis].cost_only += 1
            self._add("same_program" if same else "both_empty")
            self._settle(trial)
            return
        if proposal is None:
            self._add("other_only")
        elif trial.other is None:
            self._add("live_only")
        trial.live = _private(proposal, self.owner.graph.memory)
        self.pending[self.serial] = trial
        self.serial += 1

    def freeze(self, inputs, formal, rules):
        rows = []
        cost = 0.
        for key, trial in self.pending.items():
            p = trial.port
            a, ca = _forecast(self.owner.kernel, trial.live, inputs, formal[p], rules[p])
            b, cb = _forecast(self.owner.kernel, trial.other, inputs, formal[p], rules[p])
            rows.append((key, p, a, b, ca, cb, rules[p]))
            cost += ca + cb
        self._add("forecast_cost", cost)
        return tuple(rows), cost

    def check_defer(self, rows, port):
        for key, p, *_ in rows:
            if port == p:
                trial = self.pending[key]
                for candidate in (trial.live, trial.other):
                    if isinstance(candidate, EpisodicMemoryBank) or getattr(candidate, "stateful", False):
                        raise ValueError("Stateful research forecasts must settle in sequence")

    def advance(self, frozen, observed):
        """During evaluation follow the live register clock, never write memory or score."""
        cost = 0.
        for key, p, a, b, _, _, rule in frozen.study_forecasts:
            trial = self.pending.get(key)
            if trial is not None and p in observed:
                for candidate, pred in ((trial.live, a), (trial.other, b)):
                    if pred is not None and isinstance(candidate, GraphNode) and candidate.stateful:
                        cost += _feedback(self.owner.kernel, candidate, frozen, observed[p], rule)
        return cost

    def observe(self, frozen, targets, *, allow_edits=True):
        k = self.owner.kernel
        work = 0.
        for key, p, a, b, ca, cb, rule in frozen.study_forecasts:
            trial = self.pending.get(key)
            if trial is None or p not in targets:
                continue
            ev = self.axes[p, trial.axis]
            if a is None or b is None:
                ev.censored += 1
                self._add("censored")
                del self.pending[key]
                continue
            y = targets[p]
            fa = _feedback(k, trial.live, frozen, y, rule)
            fb = _feedback(k, trial.other, frozen, y, rule)
            work += fa + fb
            trial.n += 1
            trial.delta += k._selection_loss(p, y, a) - k._selection_loss(p, y, b)
            trial.cost_delta += ca + fa - cb - fb
            if trial.source is not None:
                trial.advantages.append(k._selection_loss(p, y, frozen.formal_preds[p])
                                        - k._selection_loss(p, y, b))
            if trial.n >= k.config.min_shadow_trials:
                ev.measured += 1
                self._add("measured")
                if abs(trial.delta) > 1e-10:
                    ev.changed += 1
                if trial.live is None:
                    self._add("other_only_measured")
                    if trial.delta > 0.:
                        self._add("other_only_won")
                self._settle(trial)
                if allow_edits and self.retention is not None:
                    if k.fair_review is not None:
                        k.fair_review.private(k, self.retention, trial)
                    else:
                        self.retention.offer(trial)
                del self.pending[key]
        self._add("feedback_cost", work)
        return work

    def _settle(self, trial):
        k = self.owner.kernel
        quality = trial.delta / trial.n if trial.n else None
        cost = trial.live_cost - trial.other_cost
        if trial.n:
            cost += trial.cost_delta / trial.n
        if abs(cost) < 1e-10:
            cost = 0.
        net = trial.direction * ((quality or 0.) + k.config.cost_weight * cost)
        self.axes[trial.port, trial.axis].update(trial, net, k.config)
        self.last = dict(port=trial.port, axis=trial.axis, switched=trial.switched,
                         predicted_high_minus_low=trial.estimate, high_minus_low=net,
                         alternate_error_reduction=quality, alternate_savings=cost)
        if trial.switched:
            self._add("settled_switch")
            self._add("switch_net", -net * trial.direction)
            self._add("switch_quality_measured", int(quality is not None))
            self._add("switch_quality_gain", -(quality or 0.))
            self._add("switch_savings", -cost)
            self._add("effective_switch", int(abs(net) > 1e-10))
        if trial.switched or (trial.live is None and trial.n):
            kind = "switch" if trial.switched else ("alternate_win" if quality > 0. else "alternate_nonwin")
            self.examples.setdefault(kind, dict(self.last, settled_step=k.step_clock,
                                     n=trial.n, live=self._describe(trial.live), other=self._describe(trial.other)))

    @staticmethod
    def _describe(candidate):
        if isinstance(candidate, GraphNode):
            return candidate.display()
        if candidate is not None:
            return next(iter(candidate.policies.values())).format()
        return None

    def summary(self):
        return dict(self.stats, pending=len(self.pending), last=self.last, examples=self.examples,
                    **({"retention": self.retention.summary()} if self.retention else {}),
                    axes=[dict(port=p, axis=a, **{k: v for k, v in vars(ev).items()
                                                if k not in ("checks", "gains")},
                               estimate=ev.estimate(self.owner.kernel.config),
                               verified=ev.verified(self.owner.kernel.config))
                          for (p, a), ev in self.axes.items()])

    def export(self):
        from .checkpoint import _enc_memory, _enc_node

        def encode(candidate):
            if candidate is None:
                return None
            if isinstance(candidate, GraphNode):
                return {"node": _enc_node(candidate)}
            return {"bank": _enc_memory(candidate)}

        return deepcopy(dict(stats=self.stats, last=self.last, serial=self.serial, last_step=self.last_step,
                    cursor=self._cursor, examples=self.examples,
                    **({"retention": self.retention.export()} if self.retention else {}),
                    axes=[[p, a, vars(ev)] for (p, a), ev in self.axes.items()],
                    pending=[[key, dict(vars(t), live=encode(t.live), other=encode(t.other))]
                             for key, t in self.pending.items()]))

    def restore(self, data):
        from .checkpoint import _dec_memory, _dec_node

        data = deepcopy(data)

        def decode(row):
            if row is None:
                return None
            return _dec_node(row["node"]) if "node" in row else _dec_memory(row["bank"])

        if self.retention is not None:
            self.retention.restore(data["retention"])
        self.stats = dict(data["stats"])
        self.last = dict(data["last"])
        self.serial = data["serial"]
        self.last_step = data["last_step"]
        self._cursor = data["cursor"]
        self.examples = deepcopy(data["examples"])
        self.axes = {(p, a): Evidence(**deepcopy(row)) for p, a, row in data["axes"]}
        self.pending = {key: Comparison(**dict(row, live=decode(row["live"]), other=decode(row["other"])))
                        for key, row in data["pending"]}
