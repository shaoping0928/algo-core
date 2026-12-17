"""Learn search-head routing from prior internal observations.

The supervised target is an improvement in squared prediction error on
one executed transition. Permission to affect planning is reviewed on
separate, whole episodes and expires on further learning.
"""
from copy import deepcopy
from dataclasses import dataclass

from .control_review import review_control, window_passed
from .residual_search import ResidualRuleSearch
from .search_monitor import HEADS, HeadObservation, OFF, STATE, ACTION
from .transition_kernel import FunctionTransition, TransitionResult, TransitionSpec, TransitionState


_FIELDS = tuple(k for k in HeadObservation.__dataclass_fields__ if k != "predictions")
_CONTEXT = ("operation.world_rule.support", "operation.world_rule.gain",
            "operation.beam.support", "operation.beam.arrival_mae",
            "search.planned", "search.tie_rate")
_MODES = ("off", "state", "action")


def _route(state):
    # Zero is the fixed reference. Prefer abstention on a tie with zero.
    scores = (0., *state.values["gains"])
    mode = max((OFF, STATE, ACTION), key=scores.__getitem__)
    return TransitionResult(True, state.with_values({"mode": mode}), outputs={"mode": mode})


def _review_window(state):
    passed = window_passed(state.values)
    return TransitionResult(True, state.with_values({"passed": passed}), outputs={"passed": passed})


@dataclass(frozen=True)
class RoutingProposal:
    context: tuple[float, ...]
    gains: tuple[tuple[float, float], ...]
    modes: tuple[int, ...]
    # In incremental mode the second forecast is relative to the action mean.
    # Keep the estimates separate from eligible scores, which share a reference.
    baselines: tuple[tuple[float, float], ...] = ()
    estimates: tuple[tuple[float, float], ...] = ()
    expressions: tuple[tuple[str | None, str | None], ...] = ()


def _incremental_scores(estimates, expressions, prior):
    state, delta = estimates
    state_rule, delta_rule = expressions
    # A prior can supply the common offset. It cannot authorize its own
    # mode, and an unfavorable increment must never outrank abstention.
    # A select expression may itself return its baseline branch.
    return (state if state_rule and state != prior[0] else 0.,
            state + delta if delta_rule and delta != prior[1] and delta > 0. else 0.)


class SearchReflection:
    def __init__(self, kernel, *, incremental=False, budget=None):
        self.kernel = kernel
        self.incremental = incremental
        self.budget = None
        if budget is not None:
            from .discovery_budget import DiscoveryBudget
            self.budget = DiscoveryBudget(budget)
        kernel.register(FunctionTransition(TransitionSpec(
            "reflection.control", inputs=("complete", "controlled_steps", "lower_bound"),
            outputs=("passed",)), _review_window))
        self.context = (0.,) * len(_CONTEXT)
        self.learners = {}
        for name in HEADS:
            kernel.register(FunctionTransition(
                TransitionSpec("reflection." + name, inputs=("gains",), outputs=("mode",)), _route))
            for mode in (STATE, ACTION):
                label = "action_delta" if incremental and mode == ACTION else _MODES[mode]
                target = f"reflection.{name}.{label}"
                self.learners[name, mode] = ResidualRuleSearch(
                    target=target, window=16, interval=16, width=4, trials=2,
                    capacity=8, context_selection=True)
        self.means = dict.fromkeys(self.learners, 0.)
        self.settled = 0
        self.approved_version = None
        self.trial_version = None
        self.reviewed_version = None
        self.last_review = None

    def refresh(self, monitor, operations, beam):
        """Latch evidence between episodes. No labels from the open trajectory."""
        rules = operations.report()["world_rule"]
        rows = beam.report()
        n = sum(row["labeled"] for row in rows)
        absolute = sum(row["labeled"] * (row["mae"] or 0.) for row in rows)
        self.context = (float(rules["count"]), rules["mean_gain"] or 0.,
                        float(n), absolute / max(1, n), float(monitor.planned),
                        monitor.tied / max(1, monitor.planned))

    def nodes(self):
        return dict(zip(_CONTEXT, self.context))

    def preview(self, inputs):
        context = tuple(inputs[k] for k in _CONTEXT)
        heads = tuple(tuple(inputs[f"search.{name}.{k}"] for k in _FIELDS) for name in HEADS)
        return self.propose(heads, context)

    def propose(self, heads, context):
        """Pure application of a frozen policy, including its historical means."""
        gains, modes = [], []
        baselines, estimates, expressions = [], [], []
        for name, head in zip(HEADS, heads, strict=True):
            x = head + context
            if self.incremental:
                prior = tuple(self.means[name, mode] for mode in (STATE, ACTION))
                traces = ({}, {})
                values = tuple(self.learners[name, mode].predict(x, base, trace=trace)
                               for mode, base, trace in zip((STATE, ACTION), prior, traces))
                selected = tuple(t["expression"] for t in traces)
                baselines.append(prior)
                estimates.append(values)
                expressions.append(selected)
                pair = _incremental_scores(values, selected, prior)
            else:
                pair = tuple(self.learners[name, mode].predict(x, 0.) for mode in (STATE, ACTION))
            gains.append(pair)
            modes.append(self.kernel.get("reflection." + name).apply(
                TransitionState({"gains": pair})).outputs["mode"])
        return RoutingProposal(context, tuple(gains), tuple(modes), tuple(baselines),
                               tuple(estimates), tuple(expressions))

    def issue(self, observation):
        """Open the sole factual trial before calling the environment."""
        heads = tuple(tuple(float(getattr(h, k)) for k in _FIELDS) for h in observation.heads)
        self.open_trial(heads, observation.proposal)

    def open_trial(self, heads, proposal):
        """Replay only the pre-action inputs and verify the exact issued scores."""
        if any(r.pending is not None for r in self.learners.values()):
            raise RuntimeError("settle the previous reflection trial first")
        try:
            self._issue_heads(heads, proposal)
        except Exception:
            self.cancel()
            raise

    def _issue_heads(self, heads, proposal):
        expected = proposal.estimates if self.incremental else proposal.gains
        for i, (name, head) in enumerate(zip(HEADS, heads, strict=True)):
            x = head + proposal.context
            for j, mode in enumerate((STATE, ACTION)):
                k = name, mode
                prior = proposal.baselines[i][j] if self.incremental else 0.
                trace = {} if self.incremental else None
                value = self.learners[k].predict(x, prior, learn=True, trace=trace)
                if value != expected[i][j] or (self.incremental and (
                        prior != self.means[k] or trace["expression"] != proposal.expressions[i][j])):
                    raise RuntimeError("search proposal changed before execution")

    def cancel(self):
        for learner in self.learners.values():
            learner.pending = None

    def observe(self, position, record):
        """Only called after a successful, deduplicated commit to the fact tree."""
        proposal = record["reflection"]
        gains = {}
        for name in HEADS:
            row = record[name]
            gains[name, OFF] = 0.
            gains[name, STATE] = row["state_improvement"]
            gains[name, ACTION] = row["state_improvement"] + row["action_improvement"]
        # Validate every head and branch before awarding any prediction credit.
        targets = {k: record[k[0]]["action_improvement"] if self.incremental and k[1] == ACTION
                   else gains[k] for k in self.learners}
        prepared = {k: r._prepare_settlement(targets[k]) for k, r in self.learners.items()}
        for k, learner in self.learners.items():
            learner._commit_settlement(*prepared[k])
            if self.incremental:
                self.means[k] += (targets[k] - self.means[k]) / (self.settled + 1)
        for i, name in enumerate(HEADS):
            mode = proposal["modes"][i]
            self.kernel.run("reflection." + name, TransitionState({"gains": proposal["gains"][i]}),
                            metadata=dict(episode=position[0], step=position[1],
                                          model=record["version"], action=record["action"]))
            self.kernel.observe_feedback(self.kernel.episodes[-1].episode_id, gains[name, mode],
                                         metadata=dict(mode=mode, measure="squared_error_reduction"))
        self.settled += 1
        if self.budget is not None:
            self.budget.discover(self.learners)
        else:
            for learner in self.learners.values():
                learner._discover()

    def allowed(self, version):
        return version is not None and version in (self.trial_version, self.approved_version)

    def review(self, version, worlds, run_world, *, seed_base, pairs_per_window, confidence):
        if self.reviewed_version == version:
            raise RuntimeError("this model version has already been reviewed")
        if not any(next(r.ranked_expressions(), None) is not None for r in self.learners.values()):
            return dict(version=version, approved=False, reason="no_verified_rule", windows=[], ledger=[])

        def reserve(start, count):
            # Consume the version even if an environment later fails.
            worlds.reserve(start, count)
            self.reviewed_version = version
            self.approved_version = None

        def rollout(seed, enabled):
            self.trial_version = version if enabled else None
            try:
                return run_world(seed)
            finally:
                self.trial_version = None

        result = review_control(rollout, seed_base=seed_base, pairs_per_window=pairs_per_window,
                                confidence=confidence, reserve=reserve)
        result.update(version=version, active=self.report()["active"])
        for window in result["windows"]:
            self.kernel.run("reflection.control", TransitionState(window), metadata=dict(model=version))
            if window["complete"] and window["mean_gain"] is not None:
                self.kernel.observe_feedback(self.kernel.episodes[-1].episode_id, window["mean_gain"],
                                             metadata=dict(measure="episode_net_return_difference"))
        self.last_review = deepcopy(result)
        if result["approved"]:
            self.approved_version = version
        return result

    def report(self):
        return dict(settled=self.settled, approved_version=self.approved_version,
                    fields=(*_FIELDS, *_CONTEXT), context=self.nodes(),
                    incremental=self.incremental,
                    baselines={r.target: self.means[k] for k, r in self.learners.items()},
                    discovery=self.budget.report() if self.budget is not None else None,
                    active={r.target: r.active() for r in self.learners.values()},
                    forecast_gain={name: self.kernel.stats("reflection." + name).mean_gain
                                   for name in HEADS})
