"""One bounded pool intervention, judged on subsequent paired forecasts."""
from __future__ import annotations

from collections import deque
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from itertools import chain, tee
from math import isfinite

from .decision_improvement import Decision, DecisionImprover
from .derived_pointer import formula_depth
from .feedback_timing import Assessment, EvaluationConfig, FeedbackTiming
from .internal_decision import InternalAction, InternalChoice, NodeDecisionPolicy, PairedOutcome
from .internal_lookahead import ForecastPair, SuccessorValue
from .provenance import OperationRef
from .rule_demand import same_symbol


class PairedRead:
    """Give two bounded tree scans one observation, including one-shot iterables."""

    def __init__(self, tree):
        self._tree = tree
        self._records = deque()
        self._replay = False

    @property
    def graph(self):
        return self._tree.graph

    def focused_record(self):
        if not hasattr(self, "_root"):
            self._root = self._tree.focused_record()
        else:
            self._replay = True
        return self._root

    def content(self, node):
        if self._replay:
            key, saved = self._records.popleft()
            if node.id != key:
                raise RuntimeError("observed tree changed during paired forecast")
            return saved
        content = self._tree.content(node)
        if content is None:
            self._records.append((node.id, None))
            return None
        # Each consumer still enforces its own remaining token cap.
        first, second = tee(content)
        self._records.append((node.id, second))
        return first


@dataclass(frozen=True)
class RetentionConfig:
    mode: str = "shadow"
    horizon: int = 16
    min_pairs: int = 8
    capacity: int = 128
    max_candidates: int = 64
    exploration: float = .1
    seed: int = 0
    # Offer a one-fact observation before committing to the very same pair.
    defer: bool = False
    # Shadow here leaves the direct policy in control, including its live actions.
    lookahead: str = "off"
    # Independently compare the initial decision with a discovered alternative.
    improvement: str = "off"
    evaluation: EvaluationConfig | None = None

    def __post_init__(self):
        for name in ("horizon", "min_pairs", "capacity", "max_candidates"):
            n = getattr(self, name)
            if type(n) is not int or n < 1:
                raise ValueError(f"invalid retention budget: {name}")
        if self.mode not in ("shadow", "live") or self.min_pairs > self.capacity:
            raise ValueError("invalid retention mode or evidence threshold")
        if type(self.exploration) not in (float, int) or not 0 <= self.exploration <= 1:
            raise ValueError("invalid retention exploration")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("invalid retention seed")
        if type(self.defer) is not bool or (self.defer and min(self.horizon, self.max_candidates) < 2):
            raise ValueError("deferral requires two action slots and at least two facts")
        if self.lookahead not in ("off", "shadow", "live"):
            raise ValueError("invalid retention lookahead mode")
        if self.improvement not in ("off", "shadow", "live"):
            raise ValueError("invalid retention improvement mode")
        if self.evaluation is not None and (not isinstance(self.evaluation, EvaluationConfig)
                or self.horizon not in self.evaluation.ages or self.improvement == "off"):
            raise ValueError("evaluation requires improvement and a selectable original horizon")


_NODES = (
    "history.size", "history.errors", "pool.verified", "pool.waiting", "pool.proposed",
    "old.hits", "old.misses", "old.depth", "old.gain", "new.depth", "new.waiting",
    "new.resolved", "new.hits", "new.corrections", "new.harms",
    "pair.comparable", "pair.disagreements", "pair.new_only", "pair.old_only",
)

_REVIEW = ("probe.old_read", "probe.new_read", "probe.old_hit", "probe.new_hit",
           "probe.disagree", "probe.error")

_POOL = ("size", "tested", "verified", "waiting", "pending",
         "old_present", "new_present", "old_accuracy", "new_accuracy")


def pool_transitions(bank, config, *, lookahead=False, improvement=False, evaluation=False,
                     shared=False):
    from .internal_transitions import InternalTransitions

    feedback = _PROGRESS + ("age", "gain", "stop", "selected", "closed", "late", "credit")
    return InternalTransitions(bank, config, prefix="internal.rule", fields=_POOL,
                               actions=("keep", "defer", "swap"), proposals=("defer", "swap"),
                               context=_NODES + _REVIEW, lookahead=lookahead, improvement=improvement,
                               feedback=feedback if evaluation else (), shared=shared)


def _pool_state(host, evidence, discovery, pair, pending):
    def accuracy(path):
        stats = evidence.get(path)
        return stats.hits / max(1, stats.hits + stats.misses) if stats else 0.

    old, new = pair
    return dict(size=len(evidence), tested=sum(bool(s.hits or s.misses) for s in evidence.values()),
                verified=sum(host.verified(p, evidence) for p in evidence),
                waiting=len(discovery.waiting), pending=int(pending),
                old_present=int(old in evidence), new_present=int(new in evidence),
                old_accuracy=accuracy(old), new_accuracy=accuracy(new))


def _unified_pool_utility(bank, state):
    """Score a predicted pool state by the accuracy of its present pair member."""
    ids = getattr(bank, "input_ids", {})
    values = getattr(state, "node_values", {})

    def value(name, *, bounded=False):
        node_id = ids.get("internal.rule." + name)
        if node_id is None:
            return 0.0
        raw = float(values.get(node_id, 0.0))
        if not isfinite(raw):
            return 0.0
        return float(min(1.0, max(0.0, raw))) if bounded else raw

    return sum(
        value(f"after.{side}_present", bounded=True)
        * value(f"after.{side}_accuracy", bounded=True)
        for side in ("old", "new")
    )


def _actions(host, all_paths, kept, scores, discovery, options, limit, revision):
    # Reuse the bounded screen and rotate through the waiting queue even if
    # every factual slot is occupied. Do not alter the ordinary probe order.
    incumbents = [p for p, s in kept.items()
                  if p in host.evidence and p.link is None and (s.hits or s.misses)
                  and not host.verified(p, kept)]
    if not incumbents:
        return
    n = len(discovery.waiting)
    waiting = (discovery.waiting[(revision * options.probes + i) % n]
               for i in range(min(n, options.probes)))
    incoming = list(dict.fromkeys(p for p in chain(scores, waiting)
                                  if p not in kept and p not in host.evidence and p.link is None))
    if not incoming:
        return
    history = discovery.history
    common = (len(history), sum(h.demand.needed for h in history),
              sum(host.verified(p, kept) for p in kept), len(discovery.waiting),
              len(all_paths) - len(host.evidence))
    traces = {}

    def replay(path):
        if path not in traces:
            traces[path] = tuple(h.view.resolve(path) for h in history)
        return traces[path]

    # Sample distinct pairs without materializing the Cartesian product.
    size = len(incumbents) * len(incoming)
    for offset in range(min(limit, size)):
        index = (revision * limit + offset) % size
        old, new = incumbents[index // len(incoming)], incoming[index % len(incoming)]
        a, b = replay(old), replay(new)
        compared = disagree = new_only = old_only = 0
        resolved = hits = corrections = harms = 0
        for h, left, right in zip(history, a, b):
            if right is None:
                continue
            resolved += 1
            hit = same_symbol(right.value, h.demand.actual)
            hits += hit
            corrections += hit and h.demand.needed
            harms += not hit and not h.demand.needed
            if left is not None:
                prior = same_symbol(left.value, h.demand.actual)
                compared += 1
                disagree += not same_symbol(left.value, right.value)
                new_only += hit and not prior
                old_only += prior and not hit
        s = kept[old]
        values = common + (s.hits, s.misses, formula_depth(old.formula), s.improvement,
                           formula_depth(new.formula), int(new in discovery.waiting),
                           resolved, hits, corrections, harms, compared, disagree, new_only, old_only)
        yield InternalAction("swap", (old, new), values)


def isolated_branch(host, *, bindings=None):
    """Detach mutable prediction state, preserving identities of observed symbols."""
    other = copy(host)
    other.retention = other.pending = None
    other.evidence = {p: copy(s) for p, s in host.evidence.items()}
    other.evidence_archive = host.evidence_archive.copy()
    other.discovery_state = host.discovery_state.stage()
    live = host if bindings is None else bindings
    other.discovery_binding = live.discovery_binding
    # A bound edge bank is external evidence. Preserve its current version on
    # both arms, while isolating all mutable relay evaluation and credit.
    control = host.relay_policy.control
    memo = {id(control.binding): control.binding} if control and control.binding else {}
    other.relay_policy = deepcopy(host.relay_policy, memo)
    if control is not None:
        other.relay_policy.control.binding = live.relay_policy.control.binding
    other.concepts = deepcopy(host.concepts)
    other.structure = deepcopy(host.structure)
    # InternalControl.settle already allocates independent stats, ledger and sources.
    return other


@dataclass(frozen=True)
class _Progress:
    """Observations on one path in its own branch, prior to publishing each answer."""
    first_verified: int = 0
    first_use: int = 0
    uses: int = 0
    correct_uses: int = 0

    def observe(self, age, path, host, prediction, hit):
        verified = path in host.evidence and host.verified(path)
        used = prediction.path == path
        return _Progress(self.first_verified or (age if verified else 0),
                         self.first_use or (age if used else 0),
                         self.uses + used, self.correct_uses + used * hit)

    def readings(self):
        return self.first_verified, self.first_use, self.uses, self.correct_uses


_PROGRESS = tuple(f"{arm}.{name}" for arm in ("keep", "swap")
                  for name in ("first_verified", "first_use", "uses", "correct_uses", "correct"))


@dataclass(frozen=True)
class RetentionTrial:
    choice: InternalChoice
    applied: bool
    shadow: object = None
    elapsed: int = 0
    baseline: int = 0
    alternative: int = 0
    review: InternalChoice | None = None
    reason: str = "immediate"
    shared_hit: int = 0
    # A deferred definition may lose the ordinary reserve tie-break at birth.
    # Its provenance stays private until the branch that actually admits it.
    sources: tuple = ()
    lineage: tuple = ()
    forecast: ForecastPair | None = None
    review_forecast: ForecastPair | None = None
    decision: Decision | None = None
    assessment: Assessment | None = None
    progress: tuple = (_Progress(), _Progress())
    short_outcome: PairedOutcome | None = None
    factual: object = None
    # At most the issued choice and its later review. Not part of the policy.
    origins: tuple[OperationRef, ...] = field(default=(), compare=False, repr=False)

    @property
    def waiting(self):
        return self.choice.action.kind == "defer" and self.elapsed == 0


@dataclass(frozen=True)
class PointerRetention:
    config: RetentionConfig
    policy: NodeDecisionPolicy
    active: RetentionTrial | None = None
    last: PairedOutcome | None = None
    applied: int = 0
    evaluated: int = 0
    review_policy: NodeDecisionPolicy | None = None
    last_review: PairedOutcome | None = None
    last_reason: str | None = None
    successor: SuccessorValue | None = None
    review_successor: SuccessorValue | None = None
    improver: DecisionImprover | None = None
    evaluator: FeedbackTiming | None = None
    last_evaluation: dict | None = None
    following: RetentionTrial | None = None

    @classmethod
    def create(cls, config):
        params = dict(capacity=config.capacity, seed=config.seed)
        kinds = ("swap", "defer") if config.defer else ("swap",)
        reviewer = NodeDecisionPolicy(_NODES + _REVIEW, ("swap",), **params) if config.defer else None
        successor = review_successor = None
        if config.lookahead != "off":
            successor = SuccessorValue(_POOL, **params)
            if config.defer:
                review_successor = SuccessorValue(_POOL, **params)
        improver = None
        if config.improvement != "off":
            improver = DecisionImprover(_NODES + ("expected", "preferred"),
                                        window=config.min_pairs, capacity=config.capacity)
        evaluator = None
        if config.evaluation is not None:
            evaluator = FeedbackTiming(improver.names + _PROGRESS, config.evaluation,
                                       horizon=config.horizon, window=config.min_pairs,
                                       capacity=config.capacity)
        return cls(config, NodeDecisionPolicy(_NODES, kinds, **params), review_policy=reviewer,
                   successor=successor, review_successor=review_successor, improver=improver,
                   evaluator=evaluator)

    def choose(self, host, before, kept, scores, discovery, options, *, frame=None):
        cfg = self.config
        # Charge both timings to the same bounded action budget. Never truncate
        # the second timing of a pair, even for an odd limit.
        pairs = _actions(host, before, kept, scores, discovery, options,
                         cfg.max_candidates // len(self.policy.kinds), self.policy.count)
        candidates = pairs
        if cfg.defer:
            candidates = (a for pair in pairs for a in (pair, replace(pair, kind="defer")))
        choice = self.policy.choose(candidates, limit=cfg.max_candidates,
                                    exploration=cfg.exploration)
        if choice is not None and frame is not None:
            choice = self._unified_choice(choice, frame, host, kept, discovery)
        return choice

    def _unified_choice(self, choice, frame, host, kept, discovery):
        """Let an explicitly attached unified model rescore the proposed pair."""
        model = getattr(frame.owner, "unified_model", None)
        cfg = self.config
        if (model is None or cfg.mode != "live"
                or getattr(model.config, "control_mode", "off") == "off"
                or not model.ready()
                or self.policy.count < cfg.min_pairs
                or choice.exploring
                or getattr(frame, "external_action", None) is None):
            return choice
        allowed = ["keep", "swap"] + (["defer"] if cfg.defer else [])
        candidates = tuple(name for name in allowed if name in model.internal_actions)
        if "keep" not in candidates or len(candidates) < 2:
            return choice
        before_values = _pool_state(
            host, kept, discovery, choice.action.objects, pending=False,
        )
        context = dict(zip(self.policy.names, choice.action.readings))
        base_proposal = (
            choice.action.kind
            if choice.action.kind in ("swap", "defer") else "swap"
        )
        candidate_states = {}
        for name in candidates:
            proposal = name if name in ("swap", "defer") else base_proposal
            candidate_states[name] = frame.candidate_state(
                before_values, action=name, proposal=proposal,
                review=False, shadow=False, expected=choice.expected, context=context,
            )
        result = model.choose_internal_action(
            candidate_states.get("keep", next(iter(candidate_states.values()))),
            int(frame.external_action), candidates,
            utility=lambda predicted: _unified_pool_utility(frame.owner.bank, predicted),
            candidate_states=candidate_states,
        )
        from ..self_interface.control import select_scored
        decision = select_scored(
            result["scores"],
            baseline="keep",
            margin=float(model.config.control_margin),
            mode=model.config.control_mode,
        )
        selected = decision["selected"]
        frame.control = dict(
            mode=decision["mode"],
            baseline_kind=choice.action.kind,
            baseline_preferred=bool(choice.preferred),
            selected=selected,
            scores={
                name: float(value)
                for name, value in decision["scores"].items()
            },
        )
        if not decision["applied"]:
            return choice
        if selected == "keep":
            action = choice.action
            if action.kind != "swap":
                action = replace(action, kind="swap")
            return replace(choice, action=action, preferred=False)
        return replace(
            choice,
            action=replace(choice.action, kind=selected),
            preferred=True,
        )

    def _authorized(self, choice):
        return (self.config.mode == "live" and self.policy.count >= self.config.min_pairs
                and choice.preferred and not choice.exploring)

    def _plan(self, choice, frame, host, kept, discovery, *, reviewing):
        cfg = self.config
        policy = self.review_policy if reviewing else self.policy
        value = self.review_successor if reviewing else self.successor
        if (value is None or frame is None or cfg.mode != "live" or choice.exploring
                or policy.count < cfg.min_pairs
                or (reviewing and not self._authorized(self.active.choice))):
            return choice, None
        before = _pool_state(host, kept, discovery, choice.action.objects, pending=reviewing)
        return value.plan(frame, before, policy, choice, reference="keep",
                          mode=cfg.lookahead, min_pairs=cfg.min_pairs)

    def observe_before(self, frame, host, kept, discovery, reviewing):
        """Resolve the real operation separately from the counterfactual proposal."""
        trial = self.active
        root = trial.choice
        shadow = (self.config.mode == "shadow" or root.exploring
                  or self.policy.count < self.config.min_pairs or (reviewing and not root.preferred))
        pending = reviewing and self._authorized(root)
        if shadow:
            action = "skip"
        elif trial.applied:
            action = "swap"
        elif reviewing:
            action = "keep" if trial.reason == "keep" else "skip"
        else:
            action = "defer" if trial.waiting and root.preferred else "keep"
        proposal = trial.review or root
        names = self.review_policy.names if trial.review else self.policy.names
        before = _pool_state(host, kept, discovery, root.action.objects, pending)
        frame.begin(before, action=action, proposal=proposal.action.kind, review=reviewing,
                    reason=trial.reason, shadow=shadow, expected=proposal.expected,
                    context=dict(zip(names, proposal.action.readings)))
        if trial.decision is not None:
            d = trial.decision
            frame.advice(initial=d.initial, suggested=d.suggested, candidate=d.trial,
                         rule=d.rule, mode=self.config.improvement, revision=d.revision)

    def observe_after(self, frame, host, evidence, discovery):
        trial = self.active
        pair = trial.choice.action.objects
        pending = trial.waiting and self._authorized(trial.choice)
        after = _pool_state(host, evidence, discovery, pair, pending)
        # Validate against the mappings about to be published. Admission can
        # also happen through ordinary pruning before a review.
        before = frame.record["before"]
        swapped = (before["old_present"] and not before["new_present"]
                   and not after["old_present"] and after["new_present"])
        if bool(swapped) != trial.applied:
            raise RuntimeError("committed pool disagrees with the chosen intervention")
        frame.finish(after)

    def start(self, choice, *, frame=None, host=None, kept=None, discovery=None):
        choice, forecast = self._plan(choice, frame, host, kept, discovery, reviewing=False)
        waiting = choice.action.kind == "defer"
        decision = None
        # Only an immediate proposal has the same two continuations regardless
        # of authorization. A deferred proposal may change the review itself.
        if (self.improver is not None and not waiting and self.config.mode == "live"
                and not choice.exploring and self.policy.count >= self.config.min_pairs):
            readings = choice.action.readings + (choice.expected, choice.preferred)
            decision = self.improver.decide(readings, choice.preferred)
            if self.config.improvement == "live":
                choice = replace(choice, preferred=decision.suggested)
        live = not waiting and self._authorized(choice)
        # One assessment owns the outstanding improver receipt. Intervening
        # proposals can still consult it and train the ordinary decision policy.
        assessment = (self.evaluator.start() if self.evaluator and decision
                      and self.following is None else None)
        trial = RetentionTrial(choice, live, reason="pending" if waiting else "immediate",
                               forecast=forecast, decision=decision, assessment=assessment)
        return replace(self, active=trial,
                       applied=self.applied + live, evaluated=self.evaluated + choice.evaluated)

    def probe(self, snapshot, trials):
        """Read the locked pair before seeing the answer. No vote or factual trial."""
        def value(path):
            if path in trials:
                return trials[path]
            prediction = snapshot.resolve(path)
            return prediction.value if prediction is not None else None

        return tuple(value(p) for p in self.active.choice.action.objects)

    def reconsider(self, host, kept, snapshot, result, actual, allowed, *, frame=None, discovery=None):
        """One common fact has elapsed. Recheck eligibility even on a correct answer."""
        choice = self.active.choice
        old, new = choice.action.objects
        hit = int(same_symbol(result.value, actual))
        probe = getattr(snapshot, "retention_probe", None)
        review = forecast = None
        if old not in kept:
            reason = "retired"
        elif host.verified(old, kept):
            reason = "verified"
        elif new in kept:
            reason = "entered"
        elif not allowed or probe is None:
            reason = "stopped"
        elif all(value is None for value in probe):
            reason = "unresolved"
        else:
            a, b = probe
            readings = choice.action.readings + (
                a is not None, b is not None, same_symbol(a, actual), same_symbol(b, actual),
                a is not None and b is not None and not same_symbol(a, b), 1 - hit)
            action = InternalAction("swap", (old, new), readings)
            # Even a refusal gets a counterfactual, so no exploration is
            # required at this second decision.
            review = self.review_policy.choose([action])
            if self.review_policy.count < self.config.min_pairs:
                reason = "warmup"
            else:
                review, forecast = self._plan(review, frame, host, kept, discovery, reviewing=True)
                reason = "swap" if review.preferred else "keep"
        live = reason == "swap" and self._authorized(choice)
        trial = replace(self.active, elapsed=1, baseline=hit, alternative=hit, shared_hit=hit,
                        applied=live, review=review, reason=reason, review_forecast=forecast)
        return replace(self, active=trial, applied=self.applied + live)

    def _measure(self, current, host, result, factual_hit, shadow_hit):
        age = current.elapsed
        if age > self.config.evaluation.ages[-1]:
            return current
        arms = ((host, result, factual_hit), (current.shadow, current.shadow.pending[2], shadow_hit))
        if current.applied:
            arms = arms[::-1]
        progress = tuple(p.observe(age, path, *arm) for p, path, arm in
                         zip(current.progress, current.choice.action.objects, arms))
        current = replace(current, progress=progress)
        if age in self.config.evaluation.ages:
            keep, swap = progress
            readings = (*current.decision.readings, *keep.readings(), current.baseline,
                        *swap.readings(), current.alternative)
            assessment = self.evaluator.observe(current.assessment, age,
                                                current.alternative - current.baseline, readings)
            current = replace(current, assessment=assessment)
        if age == self.config.horizon:
            short = PairedOutcome(current.choice, current.baseline, current.alternative)
            current = replace(current, short_outcome=short)
        return current

    def _score(self, trial, host, preview, result, actual):
        if (trial.shadow is None) != (preview is None):
            raise RuntimeError("paired forecast does not match the intervention")
        factual_hit = int(same_symbol(result.value, actual))
        # An ineligible pair has identical futures under both actions. Keep
        # its original deadline, with no second learner and no fabricated swap.
        shadow_hit = (int(same_symbol(preview.pending[2].value, actual))
                      if preview is not None else factual_hit)
        base, alt = (shadow_hit, factual_hit) if trial.applied else (factual_hit, shadow_hit)
        current = replace(trial, shadow=preview, elapsed=trial.elapsed + 1,
                          baseline=trial.baseline + base, alternative=trial.alternative + alt)
        if current.assessment is not None:
            current = self._measure(current, host, result, factual_hit, shadow_hit)
        return current

    def _evaluate(self, current):
        evaluator, report = self.evaluator.updated(
            current.assessment, elapsed=current.elapsed,
            cumulative_gain=current.alternative - current.baseline)
        credit = (report["credit"] if self.config.evaluation.mode == "live"
                  else current.short_outcome.gain)
        improver = self.improver.updated(current.decision, credit)
        return replace(self, evaluator=evaluator, last_evaluation=report, improver=improver)

    def follow(self, factual, shadow, actual):
        """Continue both original branches independently of subsequent live swaps."""
        current = self._score(self.following, factual, shadow, factual.pending[2], actual)
        if current.elapsed == self.config.evaluation.deadline:
            return replace(self._evaluate(current), following=None)
        return replace(self, following=replace(current, factual=factual))

    def observe_feedback(self, frame, previous):
        """Publish only measurements issued on this settlement, including passive follow-up."""
        if self.evaluator.count != previous.evaluator.count:
            report = self.last_evaluation
            age = report["selected"]
            point = report["ages"][age]
            frame.feedback = dict(age=age, selected=age, gain=point["gain"], stop=True,
                                  closed=True, late=report["late"], credit=self.improver.history[-1][2])
            inputs = point["inputs"]
        else:
            trial = self.following or self.active
            if trial is None or trial.assessment is None or trial.elapsed not in self.config.evaluation.ages:
                return
            issued = trial.assessment.observations[-1]
            frame.feedback = dict(age=issued.age, selected=trial.assessment.selected or 0,
                                  gain=issued.gain, stop=issued.stop, closed=False)
            inputs = dict(zip(self.evaluator.names, issued.inputs))
        frame.feedback.update((k, inputs[k]) for k in _PROGRESS)

    def advance(self, preview, result, actual, *, host):
        """Only a later factual settlement can advance a paired comparison."""
        current = self._score(self.active, host, preview, result, actual)
        deadline = self.config.horizon
        if current.assessment is not None and not self.config.evaluation.background:
            deadline = self.config.evaluation.deadline
        if current.elapsed == deadline:
            reviewer, raw = self.review_policy, None
            alternative = current.alternative
            if current.review is not None:
                # The follow-up learns the conditional effect of swapping from
                # the remaining facts. The first decision earns only the return
                # of the continuation it actually selected.
                raw = PairedOutcome(current.review, current.baseline - current.shared_hit,
                                    current.alternative - current.shared_hit)
                reviewer = reviewer.updated(raw)
                if current.reason != "swap":
                    alternative = current.baseline
            outcome = current.short_outcome or PairedOutcome(current.choice, current.baseline, alternative)
            successor, review_successor = self.successor, self.review_successor
            if current.forecast is not None:
                successor = successor.updated(current.forecast, outcome)
            if current.review_forecast is not None:
                review_successor = review_successor.updated(current.review_forecast, raw)
            updated = replace(self, policy=self.policy.updated(outcome), active=None, last=outcome,
                              review_policy=reviewer, last_review=raw, last_reason=current.reason,
                              successor=successor, review_successor=review_successor, last_evaluation=None)
            if current.assessment is not None:
                if self.config.evaluation.background:
                    # The next forecast forks the just-committed factual pool.
                    return replace(updated, following=current)
                return updated._evaluate(current)
            if current.decision is not None and self.evaluator is None:
                return replace(updated, improver=self.improver.updated(current.decision, outcome.gain))
            return updated
        return replace(self, active=current)
