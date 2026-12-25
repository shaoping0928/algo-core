"""A self-applicable proposal rule with online, isolated trials.

A numeric stream supplies facts independent of our predictions. An edited
policy must run a private learner on subsequent inputs, pay for its choices
and beat the live learner before it can propose its own successors.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from math import fsum, isfinite

from .frontier import frontier
from .funding import FUNDING_FIELDS, Funding, FundingConfig, Grant
from .kernel import ImmutableKernel, KernelConfig
from .nodes import UnifiedNodeStore
from .operators import ExprNode
from .rule_choice import READINGS, Offer, Rule, choose, initial_policy, valid_program


BASE = ExprNode("var", "memory.baseline")
MEMORY = ("memory.baseline", "memory.previous", "memory.prediction",
          "memory.error", "memory.available", "memory.proposals", "memory.gain")
CHOICE = tuple("choice." + k for k in READINGS)
ALLOCATION = ("funding.slots", "funding.exposure", "funding.value", "funding.cost")


@dataclass(frozen=True)
class RecursiveConfig:
    """Resource limits. A review must span at least one deployment after trial."""
    span: int = 8
    blocks: int = 3
    proposals: int = 3
    challengers: int = 3
    width: int = 24
    review_width: int = 24
    max_size: int = 11
    history: int = 32
    capacity: int = 128
    price: float = 1.

    def __post_init__(self):
        for name, value in vars(self).items():
            if name != "price" and (type(value) is not int or value < 1):
                raise ValueError("expected positive integer resource limits")
        if self.blocks < 2 or self.history < self.span or self.max_size < 3:
            raise ValueError("expected time for validation, deployment and a seed rule")
        if not isfinite(self.price) or self.price < 0:
            raise ValueError("expected a finite nonnegative cost price")


@dataclass
class _Book:
    """Bounded evidence for a decision. Never update with an untried outcome."""
    rows: OrderedDict = field(default_factory=OrderedDict)
    archive: OrderedDict = field(default_factory=OrderedDict)

    def retain(self, rule, capacity):
        key = rule.body.canonical_key()
        self.archive[key] = rule
        self.archive.move_to_end(key)
        if len(self.archive) > capacity:
            self.archive.popitem(last=False)

    def candidates(self, fields, parent, *, width, turn, max_size):
        """Reserve space for fresh edits. A revisited body must compete again."""
        key = parent.canonical_key()
        old = [r for k, r in self.archive.items() if k != key]
        revisit = {}
        for i in range(min(len(old), width // 2)):
            rule = old[(turn + i) % len(old)]
            revisit[rule.body.canonical_key()] = rule
        # A verified program also names a small set of operands worth combining.
        # Reuse that set, without excluding edits across the wider namespace.
        bodies = {key: r.body for key, r in revisit.items()}
        if self.archive:
            prior = tuple(self.archive.values())[turn % len(self.archive)].body
            names = prior.referenced_vars()
            if names and len(names) < len(fields):
                local = frontier(names, prior, limit=(width - len(bodies)) // 2,
                                 turn=turn, max_size=max_size)
                for expr in local:
                    if expr.canonical_key() != key:
                        bodies[expr.canonical_key()] = expr
        edits = frontier(fields, parent, limit=width - len(bodies), turn=turn, max_size=max_size)
        for expr in edits:
            bodies[expr.canonical_key()] = expr
        return tuple(bodies.values())

    def offer(self, body, gain=None, role="policy"):
        count, last = self.rows.get(body.canonical_key(), (0, 0.))
        return Offer(body, last if gain is None else gain, count, last, role)

    def settle(self, body, gain, capacity):
        key = body.canonical_key()
        count, _ = self.rows.pop(key, (0, 0.))
        self.rows[key] = (count + 1, gain)
        if len(self.rows) > capacity:
            self.rows.popitem(last=False)


@dataclass
class _Lane:
    policy: Rule
    answer: Rule = Rule(BASE)
    book: _Book = field(default_factory=_Book)
    history: tuple = ()
    trials: tuple = ()
    feedback: tuple = ()
    losses: list = field(default_factory=list)
    error: float = 0.
    previous: float = 0.
    gain: float = 0.
    margin: float = 0.
    actions: list = field(default_factory=list)
    cost: float = 0.
    loss: float = 0.
    support: int = 0
    choice: tuple = ()
    valid: bool = True
    funding: Funding | None = None
    allocation: tuple = ()
    trial_cost: float = 0.
    reserve: Rule | None = None
    role: str = "live"

    def fork(self, rule, *, seed=False):
        # Past rows are immutable by convention. All mutable trial state is local.
        budget = rule.role == "budget"
        book = _Book(self.book.rows.copy(), self.book.archive.copy())
        return _Lane(self.policy if budget else rule, self.answer, book, self.history,
                     error=self.error, previous=self.previous, gain=self.gain, choice=self.choice,
                     margin=self.margin, funding=deepcopy(self.funding), allocation=self.allocation,
                     reserve=rule if budget else self.reserve, role="seed" if seed else rule.role)

    @property
    def contender(self):
        return self.reserve if self.role == "budget" else self.policy

    def view(self, shared):
        return {**shared, **dict(self.choice), **dict(self.allocation),
                "memory.prediction": self.previous, "memory.error": self.error,
                "memory.proposals": float(len(self.trials)), "memory.gain": self.gain}


@dataclass(frozen=True)
class _Issued:
    nodes: dict
    outputs: tuple
    cost: float


def _parents(*refs):
    return tuple(dict.fromkeys(r for r in refs if r is not None))


class RecursiveRuntime:
    """Prediction, allocation and policy editing on one factual clock.

    Only the first lane is live. Other lanes share the exogenous inputs and
    frozen baseline but never their discoveries, histories or chosen answers.
    """
    def __init__(self, obs_names, *, config=None, kernel_config=None, seed=None,
                 stream="recursive", adapt=True, funding: FundingConfig | None = None):
        self.config = c = config or RecursiveConfig()
        k = kernel_config or KernelConfig()
        maximum = c.width * (2 + c.challengers) + c.review_width if adapt else c.width
        if funding is not None:
            if not isinstance(funding, FundingConfig):
                raise ValueError("expected FundingConfig")
            if funding.reserve.size() > c.max_size:
                raise ValueError("initial reserve exceeds expression size limit")
            if funding.learn:
                maximum += 2 * funding.edits * (c.challengers + 3 if adapt else 1)
        if maximum > k.max_search_trials or c.span < k.min_shadow_trials:
            raise ValueError("trial capacity or minimum independent support violated")
        if min(k.trial_cost, k.eval_cost) <= 0 or not all(
                map(isfinite, (k.trial_cost, k.eval_cost))):
            raise ValueError("positive finite trial and evaluation costs required")
        names = tuple(obs_names)
        reserved = ("sm.", "memory.", "choice.") + (("funding.",) if funding is not None else ())
        if (not names or len(set(names)) != len(names) or any(
                not isinstance(n, str) or not n or n.startswith(reserved)
                for n in names)):
            raise ValueError("expected distinct external names outside reserved namespaces")
        self.store = UnifiedNodeStore(names, max_short_term=c.history)
        self.lags = tuple("memory.prev." + n for n in names)
        self.store.bank.register_internal_inputs((*MEMORY, *self.lags, *CHOICE))
        self.kernel = ImmutableKernel(self.store, config=k, stream=stream)
        self.fields = (*names, *self.lags, *MEMORY, *CHOICE)
        if funding is not None:
            self.store.bank.register_internal_inputs(ALLOCATION)
            self.fields += ALLOCATION
        body = initial_policy() if seed is None else seed
        if not valid_program(body, READINGS) or body.size() > c.max_size:
            raise ValueError("invalid initial policy")
        self.seed = Rule(body)
        self.adapt = adapt
        self.live = _Lane(self.seed)
        self.funding = funding
        self.review_funding = None
        if funding is not None:
            self.live.funding = Funding()
            self.review_funding = Funding()
            self.live.reserve = Rule(funding.reserve, role="budget")
            self.reserves = _Book()
        self.shadows = []
        self.reviews = _Book()
        self.working = None
        self._pending = None
        self._turn = 0
        self._review = 0
        self._since_review = 0
        self._issued_ref = None
        self.live_cost = 0.
        self.review_cost = 0.

    @property
    def policy(self):
        return self.live.policy

    @property
    def answer(self):
        return self.live.answer

    def _debit(self, lane, cost):
        self.kernel.total_cost_spent += cost
        if lane is self.live:
            self.live_cost += cost
        else:
            self.review_cost += cost
        if lane is not None:
            lane.cost += cost

    def predict(self, obs):
        self.kernel.ensure_ready()
        state, inputs, _ = self.store.encode_working(obs, sm_overrides={"sm.surprise": self.live.error})
        vec = state.as_array()
        baseline = self.kernel.predict_v2_baseline(vec)
        prior = self.store.short_term
        shared = {name: inputs[name] for name in self.store.obs_names}
        if prior:
            shared.update(zip(self.lags, (prior[-1].node_map[n] for n in self.store.obs_names)))
        shared.update({"memory.baseline": baseline,
                       "memory.previous": prior[-1].actual_y if prior else 0.,
                       "memory.available": float(bool(prior))})
        frozen = []
        for lane in (self.live, *self.shadows):
            nodes = lane.view(shared)
            bodies = (lane.answer.body, *(t.body for t in lane.trials))
            # A recursive trial must roll forward with its own previous prediction.
            raw = [lane.answer.body.eval_dict(nodes)]
            for trial, feedback in zip(lane.trials, lane.feedback, strict=True):
                raw.append(trial.body.eval_dict({**nodes, **feedback}))
            if lane is self.live:
                fallback = raw[0] is None or self.answer.body == BASE
            outputs = tuple(baseline if value is None else value for value in raw)
            trial_units = sum(body.size() for body in bodies[1:])
            cost = (bodies[0].size() + trial_units) * self.kernel.config.eval_cost
            if lane.funding is not None:
                lane.trial_cost += trial_units * self.kernel.config.eval_cost
            frozen.append(_Issued(nodes, outputs, cost))
        issued = frozen[0]
        source = "v2_ridge" if fallback else self.answer.body.format()
        # Expose the very same readings to NodeBank clients and to the receipt.
        # Shadow branches never annotate the live working state.
        self.working = self.store.bank.annotate_inputs(state, issued.nodes)
        receipt = self.kernel.freeze_forecast(
            vec, {**inputs, **self.store.bank.input_values(self.working)}, issued.outputs[0],
            source, None, {f"trial.{i}": y for i, y in enumerate(issued.outputs[1:])},
            issued.cost, origin_ref=None if fallback else self.answer.origin)
        self._pending = tuple(frozen)
        # freeze_forecast already charged the public lane.
        self.live.cost += issued.cost
        self.live_cost += issued.cost
        for lane, shadow in zip(self.shadows, frozen[1:], strict=True):
            self._debit(lane, shadow.cost)
        self._issued_ref = self.kernel.ledger.record(
            receipt.fact_index, "run", "issue", parents=_parents(self.answer.origin, self.policy.origin),
            target=source, phase="predict", cost=sum(f.cost for f in frozen),
            details={"lanes": len(frozen), "attempt": self.answer.body.format(),
                     "outputs": tuple(f.outputs for f in frozen)}).ref
        return receipt

    def _needs_reference(self):
        return (self.policy.body != self.seed.body or
                (self.funding is not None and self.live.reserve.body != self.funding.reserve))

    def _fund(self, lane, index, *, reviewing):
        cfg, k = self.config, self.kernel.config
        bank = self.review_funding if reviewing else lane.funding
        seed_slot = int(reviewing and self._needs_reference())
        capacity = cfg.challengers + seed_slot if reviewing else cfg.proposals
        horizon = cfg.span * cfg.blocks if reviewing else cfg.span
        history = lane.history[-horizon:]
        errors = tuple(err for _, _, err in history)
        baseline = fsum(abs(nodes["memory.baseline"] - y) for nodes, y, _ in history)
        # A provisional per-fact quote for a batch of binary expressions.
        quote = cfg.width * (k.trial_cost / cfg.span + 3 * k.eval_cost)
        if not reviewing:
            quote /= capacity
        # Budget challengers are tested only on ordinary search. Their evidence
        # cannot authorize vetoing the next independent review of themselves.
        reserve = Rule(self.funding.reserve, role="budget") if reviewing else lane.reserve
        decision = bank.issue(errors, baseline / len(history), capacity=capacity, prior=quote,
                              price=cfg.price, cfg=self.funding, max_size=cfg.max_size,
                              reserve=reserve.body)
        if not reviewing:
            lane.valid &= decision["valid"]
        cost = decision["units"] * k.eval_cost + decision["edits"] * k.trial_cost
        owner = None if reviewing else lane
        self._debit(owner, cost)
        op = self.kernel.ledger.record(
            index, "budget", "allocate", target="policy" if reviewing else "answer",
            status="executed" if lane is self.live else "shadow", cost=cost,
            parents=_parents(bank.origin, self._issued_ref, lane.policy.origin, reserve.origin),
            details=decision)
        bank.pending = Grant(op.ref, decision["slots"], self.review_cost if reviewing else lane.cost)
        if not reviewing:
            readings = decision["nodes"]
            values = (float(decision["slots"]), readings["exposure"], decision["value"], readings["cost"])
            lane.allocation = tuple(zip(ALLOCATION, values, strict=True))
        return decision["slots"]

    def _payoff(self, lane, index, *, reviewing, exposure, recovered, cost):
        bank = self.review_funding if reviewing else lane.funding
        grant = bank.pending
        n = index - grant.ref.fact.index
        details = bank.settle(exposure / n, None if recovered is None else recovered / n,
                              cost / n, grant.slots, self.funding)
        details.update(start=grant.ref.fact.index + 1, support=n, slots=grant.slots)
        record = self.kernel.ledger.record(
            index, "budget", "payoff", phase="settle", target="policy" if reviewing else "answer",
            status="executed" if lane is self.live else "shadow",
            parents=_parents(grant.ref, self._issued_ref), details=details)
        bank.pending = None
        bank.origin = record.ref

    def _allocate(self, lane, index, *, reviewing=False, slots=None):
        """Both targets use the same editor, decision program, STOP and trace."""
        cfg, k = self.config, self.kernel.config
        fields = READINGS if reviewing else self.fields
        parent = lane.policy if reviewing else lane.answer
        book = self.reviews if reviewing else lane.book
        width = cfg.review_width if reviewing else cfg.width
        capacity = cfg.challengers if reviewing else cfg.proposals
        if slots is None:
            slots = capacity
        if slots == 0:
            if not reviewing:
                lane.choice = ()
                lane.actions.append(())
            return ()
        width = (width * slots + capacity - 1) // capacity
        turn = self._review if reviewing else self._turn
        share = 0
        if reviewing and self.funding and self.funding.learn and self.funding.evolve:
            share = (width + turn % 2) // 2
        bodies = book.candidates(fields, parent.body, width=width-share, turn=turn, max_size=cfg.max_size)
        offers = []
        work = 0
        recent = lane.history[-cfg.span:]
        needs_history = bool({"gain", "previous"}.intersection(lane.policy.body.referenced_vars()))
        for body in bodies:
            if reviewing:
                # The reference seed has its own control lane.
                if body.canonical_key() != self.seed.body.canonical_key():
                    offers.append(book.offer(body))
            elif body != BASE:
                # These rows are proposal evidence only. Future rows decide admission.
                gain = 0.
                if needs_history:
                    outputs = [body.eval_dict(nodes) for nodes, _, _ in recent]
                    work += len(recent) * body.size()
                    gain = fsum((err - abs((nodes["memory.baseline"] if value is None else value) - y))
                                / len(recent) for value, (nodes, y, err)
                                in zip(outputs, recent, strict=True))
                offers.append(book.offer(body, gain, "answer"))
        if share:
            # Compete for the existing slots. Never add a shadow outside the grant.
            alternatives = self.reserves.candidates(FUNDING_FIELDS, lane.reserve.body,
                                                     width=share, turn=turn, max_size=cfg.max_size)
            budgets = [self.reserves.offer(expr, role="budget") for expr in alternatives]
            parts = (budgets, offers) if turn % 2 else (offers, budgets)
            offers = [group[i] for i in range(max(map(len, parts))) for group in parts if i < len(group)]
            bodies = (*bodies, *alternatives)
        owner = None if reviewing else lane
        cost = len(bodies) * k.trial_cost + work * k.eval_cost
        self._debit(owner, cost)
        target = "policy" if reviewing else "answer"
        bank = self.review_funding if reviewing else lane.funding
        grant = bank.pending.ref if bank is not None else None
        entry = self.kernel.ledger.record(
            index, "edit", "frontier", parents=_parents(lane.policy.origin, parent.origin, self._issued_ref, grant),
            target=target, version=lane.policy.body.format(), cost=cost,
            details={"turn": turn, "width": len(bodies), "work": work, "live": lane is self.live,
                     "error": lane.error, "offers": tuple(offers) if reviewing else ()})
        steps = choose(lane.policy, tuple(offers), error=lane.error,
                       reviewing=reviewing, budget=slots)
        rules = []
        ref = entry.ref
        for step in steps:
            amount = step.work * k.eval_cost
            self._debit(owner, amount)
            body = step.offer.body if step.offer else None
            role = step.offer.role if step.offer else target
            source = self.reserves if role == "budget" else book
            past = source.archive.get(body.canonical_key()) if body else None
            row = step.nodes
            if not reviewing and not needs_history:
                # Missing evidence is not a measured zero. Never expose placeholders
                # as observations to later formulas.
                del row["gain"], row["previous"]
            record = self.kernel.ledger.record(
                index, "choice", "propose" if body else "stop", target=target,
                parents=_parents(ref, lane.policy.origin, past.origin if past else None),
                version=lane.policy.body.format(),
                cost=amount, status="executed" if lane is self.live else "shadow",
                details={"nodes": row, "score": step.score, "options": step.options,
                         "ties": step.ties, "revisit": bool(past), "role": role,
                         "body": body.format() if body else None, "after": len(rules) + int(bool(body))})
            ref = record.ref
            if not reviewing:
                lane.choice = tuple(("choice." + name, value) for name, value in row.items())
                lane.valid &= step.score is not None
            if body is not None:
                rules.append(Rule(body, ref, role))
        if not reviewing:
            lane.actions.append(tuple(r.body for r in rules))
        return tuple(rules)

    def _observe(self, lane, issued, y, index):
        lane.previous = issued.outputs[0]
        lane.error = abs(lane.previous - y)
        lane.loss += lane.error
        lane.support += 1
        lane.history = (*lane.history, (issued.nodes, y, lane.error))[-self.config.history:]
        lane.feedback = tuple({"memory.prediction": value, "memory.error": abs(value - y)}
                              for value in issued.outputs[1:])
        values = (*issued.outputs, issued.nodes["memory.baseline"])
        if not lane.losses:
            lane.losses = [0.] * len(values)
        rules = (lane.answer, *lane.trials, Rule(BASE))
        price = self.config.price * self.kernel.config.eval_cost
        losses = [abs(value - y) + price * rule.body.size()
                  for value, rule in zip(values, rules, strict=True)]
        for i, loss in enumerate(losses):
            lane.losses[i] += loss
        # The same evidence that authorized a rule must remain positive.
        # A self-referential program can amplify a bad forecast before the
        # next block boundary. Withdraw authority, never rewrite the result.
        if lane.answer.body != BASE:
            lane.margin += losses[-1] - losses[0]
            if lane.margin <= 0:
                self.kernel.ledger.record(
                    index, "verify", "withdraw", phase="settle",
                    parents=_parents(lane.answer.origin, self._issued_ref),
                    status="executed" if lane is self.live else "shadow",
                    target=lane.answer.body.format(), details={"margin": lane.margin})
                lane.answer = Rule(BASE)
                lane.margin = 0.

    def _validate(self, lane, index):
        """Select only from answers issued before each fact, including fallback."""
        cfg = self.config
        rules = (lane.answer, *lane.trials, Rule(BASE))
        scores = lane.losses
        best = min(range(len(scores)), key=scores.__getitem__)
        if scores[-1] <= scores[best]:
            best = len(scores) - 1
        if lane.funding is not None and lane.funding.pending is not None:
            # Falling back to the baseline is free even without a search.
            existing = min(scores[0], scores[-1])
            saved = existing - scores[best] if lane.trials else None
            self._payoff(lane, index, reviewing=False, exposure=scores[0],
                         recovered=saved, cost=lane.trial_cost)
        for j, rule in enumerate(lane.trials, 1):
            gain = (scores[0] - scores[j]) / cfg.span
            lane.book.settle(rule.body, gain, cfg.capacity)
        winner = rules[best]
        lane.gain = (scores[0] - scores[best]) / cfg.span
        if winner.body != lane.answer.body or lane.trials:
            record = self.kernel.ledger.record(
                index, "verify", "answer_trial", phase="settle",
                parents=_parents(lane.answer.origin, *(r.origin for r in lane.trials), self._issued_ref),
                status="executed" if lane is self.live else "shadow", target=winner.body.format(),
                version=lane.policy.body.format(),
                details={"start": index - cfg.span + 1, "scores": tuple(scores),
                         "changed": winner.body != lane.answer.body, "gain": lane.gain,
                         "previous": lane.answer.body.format(), "winner": best})
            if best and best < len(rules) - 1:
                winner = Rule(winner.body, record.ref, "answer")
                lane.book.retain(winner, cfg.capacity)
        lane.answer = winner
        lane.margin = scores[-1] - scores[best]
        lane.losses.clear()
        lane.trials = ()
        lane.feedback = ()
        lane.trial_cost = 0.

    def _review_policies(self, index):
        """Only the winning policy transfers. Private discoveries never transfer."""
        live = self.live
        lanes = [live, *self.shadows]
        scores = [lane.loss + self.config.price * lane.cost for lane in lanes]
        eligible = [i for i, lane in enumerate(lanes) if lane.valid or i == 0]
        best = min(eligible, key=scores.__getitem__)
        if self.review_funding is not None:
            spent = self.review_cost - self.review_funding.pending.start_cost
            recovered = scores[0] - scores[best] if len(eligible) > 1 else None
            self._payoff(live, index, reviewing=True, exposure=scores[0],
                         recovered=recovered, cost=spent)
        for lane, score in zip(self.shadows, scores[1:], strict=True):
            if lane.valid:
                book = self.reserves if lane.role == "budget" else self.reviews
                book.settle(lane.contender.body, (scores[0] - score) / live.support, self.config.capacity)
        winner = lanes[best]
        prior = live.reserve if winner.role == "budget" else live.policy
        details = dict(start=index - live.support + 1, support=live.support,
                       previous=prior.body.format(), winner=best,
                       scores=tuple(scores), eligible=tuple(eligible), costs=tuple(l.cost for l in lanes),
                       errors=tuple(l.loss for l in lanes),
                       policies=tuple(l.policy.body.format() for l in lanes),
                       roles=tuple(l.role for l in lanes),
                       reserves=tuple(l.reserve.body.format() if l.reserve else None for l in lanes),
                       paths=tuple(tuple(tuple(p.format() for p in block) for block in l.actions)
                                   for l in lanes))
        record = self.kernel.ledger.record(
            index, "verify", "policy_trial", phase="settle",
            parents=_parents(*(l.contender.origin for l in lanes),
                             live.reserve.origin if live.reserve else None, self._issued_ref),
            target=winner.contender.body.format(), details=details)
        if winner.role == "budget":
            live.reserve = Rule(winner.reserve.body, record.ref, "budget")
            self.reserves.retain(live.reserve, self.config.capacity)
        elif best:
            live.policy = Rule(winner.policy.body, record.ref)
            if winner.role == "seed" and self.funding is not None:
                live.reserve = Rule(self.funding.reserve, record.ref, "budget")
            if live.policy.body != self.seed.body:
                self.reviews.retain(live.policy, self.config.capacity)
        self.shadows.clear()
        self._since_review = 0
        return details

    def _begin_review(self, index):
        live = self.live
        live.cost = live.loss = 0.
        live.support = 0
        live.valid = True
        live.actions.clear()
        if self.adapt:
            reserve = self._needs_reference()
            slots = self.config.challengers
            if self.review_funding is not None:
                total = self._fund(live, index, reviewing=True)
                reserve = reserve and total > 0
                slots = total - int(reserve)
            proposals = self._allocate(live, index, reviewing=True, slots=slots)
            self.shadows = [live.fork(rule) for rule in proposals]
            # Keep one independent seed control even when all edits abstain.
            if reserve:
                control = live.fork(self.seed, seed=True)
                if self.funding is not None:
                    control.reserve = Rule(self.funding.reserve, role="budget")
                self.shadows.append(control)
            self._review += 1

    def settle(self, receipt, actual_y):
        report = self.kernel.commit_fact(receipt, actual_y)
        index = receipt.fact_index
        for lane, issued in zip((self.live, *self.shadows), self._pending, strict=True):
            self._observe(lane, issued, report["actual_y"], index)
        self._pending = None
        if (index + 1) % self.config.span == 0:
            for lane in (self.live, *self.shadows):
                self._validate(lane, index)
            if self._turn:
                self._since_review += 1
                if self._since_review == self.config.blocks:
                    if self.adapt:
                        report["review"] = self._review_policies(index)
                    else:
                        self._since_review = 0
            if not self._since_review:
                self._begin_review(index)
            for lane in (self.live, *self.shadows):
                slots = self._fund(lane, index, reviewing=False) if lane.funding is not None else None
                lane.trials = self._allocate(lane, index, slots=slots)
                if lane.funding is not None:
                    lane.trial_cost = lane.cost - lane.funding.pending.start_cost
                lane.feedback = tuple({} for _ in lane.trials)
            self._turn += 1
        report["policy"] = self.policy.body.format()
        report["answer"] = self.answer.body.format()
        report["trials"] = tuple(t.body.format() for t in self.live.trials)
        if self.funding is not None:
            report["allocation"] = dict(self.live.allocation)
        return report
