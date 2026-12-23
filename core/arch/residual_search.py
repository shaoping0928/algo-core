"""Online, target-directed search over scalar nodes and focused memory.

One learner owns one target coordinate. Only a settled forecast can trigger
a search. Discovery scores allocate trials, never outcome credit. Frozen
predictions read active rules without changing history or evidence.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from math import fsum, hypot, isfinite
from numbers import Real
import json
import operator

from .edges import EdgeBank
from .discovery_budget import AdaptiveProposalConfig
from .macro_rules import (AtomicRule, MacroRule, MacroRuleProposer, RuleLibrary,
                          RuleSlot, RuleStep, StepResult)
from .operand_selection import select_operands
from .regional_proposals import covered, find_region, repairs
from .rule_archive import RuleArchive
from .rule_budget import MAX_RULE_STEPS, fits_rule_budget
from .rule_demand import DiscoveryDemand
from .rule_meeting import MAX_RATIO, arithmetic_meetings, ratio_meetings
from .rule_selection import boolean_terms, modulated_residuals, propose_selection
from .rule_specialization import RuleSpecialization
from .transition_adapters import RuleTransition
from .transition_kernel import TransitionKernel, TransitionState
from .transition_operators import TransitionOperatorBank, bindings_for
from .transition_runtime import TransitionSession
from .weighted_predictions import Forecast, combine


def _number(x):
    return isinstance(x, Real) and not isinstance(x, bool)


def _loss(value, target):
    if _number(target) and _number(value):
        # Overflow produces infinity, which the factual preflight rejects
        # and the speculative search can discard without losing a fact.
        delta = float(value) - float(target)
        return delta * delta
    return float(type(value) is not type(target) or value != target)


def _supported_gain(increments):
    """One-sided screen on paired forecasts, never on a retrospective fit."""
    delta = fsum(increments) / len(increments)
    standard_error = hypot(*(d - delta for d in increments)) / len(increments)
    return delta > 3 * standard_error


def _links(tree):
    """Extract uniquely most frequent successors in the focused tree."""
    votes = defaultdict(Counter)
    if tree is not None:
        for row in tree.records():
            for x, y in zip(row, row[1:]):
                votes[x][y] += 1
    links = {}
    for x, counts in votes.items():
        top = counts.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            links[x] = top[0][0]
    return links


_BINARY = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv,
           "xor": operator.xor, "and": operator.and_, "or": operator.or_}
_CONTEXT = {"le": ("a", "b"), "eq": ("a", "b"), "select": ("a", "b", "c")}


def _apply(op, args, links):
    if None in args:
        return None
    if op == "read":
        return links.get(args[0])
    if op == "copy":
        return args[0]
    if op == "not":
        return not args[0] if isinstance(args[0], bool) else None
    if op == "select":
        if not isinstance(args[0], bool):
            return None
        return args[1] if args[0] else args[2]
    if op == "le":
        return bool(args[0] <= args[1]) if all(map(_number, args)) else None
    if op == "eq":
        return type(args[0]) is type(args[1]) and bool(args[0] == args[1])
    if op in ("xor", "and", "or"):
        if not all(isinstance(x, bool) for x in args):
            return None
    elif not all(_number(x) for x in args):
        return None
    if op == "div":
        a, b = map(float, args)
        if not b or not (isfinite(a) and isfinite(b)):
            return None
        quotient = a / b
        return quotient if abs(quotient) <= MAX_RATIO else None
    result = _BINARY[op](*args)
    return result if isfinite(result) else None


def joint_key(binding, context):
    """A lossless composite key, including the identity of each component."""
    return StepResult({"out": (binding.get("a"), binding.get("b"))})


def _step(op, binding, context):
    args = tuple(binding.get(k) for k in _arguments(op))
    value = _apply(op, args, context)
    if value is None:
        return StepResult(success=False, reason="missing_operand")
    return StepResult({"out": value})


def _arguments(op):
    return _CONTEXT.get(op, ("a", "b") if op in _BINARY or op == "pair" else ("a",))


def _show(expr):
    if isinstance(expr, float):
        return f"{expr:.6g}"
    if isinstance(expr, str):
        return expr
    return f"{expr[0]}({','.join(map(_show, expr[1:]))})"


@dataclass(frozen=True)
class _Fact:
    inputs: dict
    baseline: object
    links: dict
    actual: object
    error: float
    checks: tuple = ()
    episode: int | None = None
    demand: DiscoveryDemand | None = None
    baseline_loss: float | None = None
    issued_by: tuple | None = None
    forecasts: dict | None = None


class _OpportunityTrial:
    """Two-window event-driven trial for guarded conditional rules.

    Every frame (quiet or triggered) is accumulated into the active window so
    false alarms on ordinary frames are charged immediately. A window closes
    only after at least one real prediction change, and the second window must
    contain a trigger from a distinct episode when episode IDs are available.
    """

    def __init__(self):
        self.completed = []
        self.increments = []
        self.gains = []
        self.margins = []
        self.triggers = 0
        self.episodes = set()
        self.steps = 0
        self.any_trigger = False

    def observe(self, increment, gain, margins, changed, episode):
        self.steps += 1
        self.increments.append(increment)
        self.gains.append(gain)
        if margins:
            if not self.margins:
                self.margins = [[] for _ in margins]
            for series, m in zip(self.margins, margins):
                series.append(m)
        if changed:
            self.triggers += 1
            self.any_trigger = True
            if episode is not None:
                self.episodes.add(episode)
        if self.triggers >= 1:
            if self.completed:
                prev_eps = self.completed[-1][3]
                distinct_ok = (episode is None or not prev_eps
                               or bool(self.episodes - prev_eps))
            else:
                distinct_ok = True
            if distinct_ok:
                self.completed.append((
                    self.increments, self.gains, self.margins, set(self.episodes),
                ))
                self.increments = []
                self.gains = []
                self.margins = []
                self.triggers = 0
                self.episodes = set()


@dataclass(frozen=True)
class _TrialScore:
    rule: MacroRule
    episode: int
    resolved: bool
    gain: float
    increment: float
    margins: tuple
    changed: bool = False


def _required(op, target, right, links):
    """Backward constraint on the left argument of an operation."""
    if op == "read":
        return {x for x, y in links.items() if y == target}
    if op == "copy":
        return {target}
    if op in ("and", "or", "xor"):
        return {x for x in (False, True) if _apply(op, (x, right), links) == target}
    if not _number(target) or not _number(right):
        return set()
    if op == "add":
        return {target - right}
    if op == "sub":
        return {target + right}
    if op == "div":
        return {target * right} if right and abs(target) <= MAX_RATIO else set()
    if op != "mul":
        raise ValueError(f"no inverse for {op}")
    if right == 0:
        return None if target == 0 else set()
    return {target / right}


class ResidualRuleSearch:
    """Bounded forward expansion and inverse matching, independent of task names."""

    def __init__(self, *, target="next", window=32, width=32, trials=4,
                 confirmations=6, interval=16, capacity=24, memory_hops=4, loss=_loss,
                 context_selection=False, fit_baseline=False, specialize=False, property_slots=0,
                 quick_screen=False, opportunity_windows=False, operator_config=None,
                 proposal_config=None, weighted_predictions=False):
        if type(weighted_predictions) is not bool:
            raise ValueError("weighted_predictions must be boolean")
        self.weighted_predictions = weighted_predictions
        if proposal_config is not None and not isinstance(proposal_config, AdaptiveProposalConfig):
            raise TypeError("expected AdaptiveProposalConfig")
        self.proposal_config = proposal_config
        self.proposal_stats = Counter()
        self.regional_plan = None
        if any(type(n) is not int or n < 1 for n in
               (window, width, trials, confirmations, interval, capacity, memory_hops)):
            raise ValueError("positive search budgets required")
        self.target, self.window, self.width = target, window, width
        if type(property_slots) is not int or property_slots < 0:
            raise ValueError("property_slots must be a non-negative integer")
        self.property_slots = property_slots
        self.trials, self.interval, self.capacity = trials, interval, capacity + property_slots
        if memory_hops > 8:
            raise ValueError("memory_hops exceeds the macro step budget")
        self.memory_hops = memory_hops
        self.loss = loss
        self.context_selection = context_selection or specialize
        self.specialization = RuleSpecialization(window, capacity) if specialize else None
        self.quick_screen = None
        if quick_screen:
            from .rule_quick_screen import RuleQuickScreen
            self.quick_screen = RuleQuickScreen(window, interval, capacity)
        self.opportunity_windows = bool(opportunity_windows)
        self._opp_windows = {}
        self.fit_baseline = fit_baseline
        self.branch_gains = {}
        self.history = deque(maxlen=window)
        self.events = deque(maxlen=256)
        self.session = TransitionSession(kernel=TransitionKernel(
            max_episodes=max(512, capacity), max_feedback=max(512, capacity)))
        operators = ("copy", "read", *_BINARY, "not", "le", "eq")
        if self.context_selection or (proposal_config is not None and proposal_config.regional):
            operators += ("select",)
        self.library = RuleLibrary(min_confirmations=confirmations, max_rules=self.capacity+len(operators)+1)
        for name in operators:
            self.library.register_atomic(AtomicRule(name, _arguments(name), ("out",), partial(_step, name)))
        self.library.register_atomic(AtomicRule("pair", ("a", "b"), ("out",), joint_key))
        self.proposer = MacroRuleProposer(self.library, max_proposals=self.capacity)
        self._reserve_definitions()
        self.binding = None
        self.pending = None
        self.clock = 0
        self._interaction_round = 0
        self._operand_turn = 0
        # Expiry is measured in settled facts. The macro itself stays retired:
        # it may supply a pinned operand, never a standalone forecast or credit.
        self._dormant = {}
        self.archive = RuleArchive(2 * capacity)
        self.operator_bank = TransitionOperatorBank(operator_config) if operator_config is not None else None
        self.serial = 0
        self.expressions = {}
        self.seen = deque(maxlen=capacity * 2)
        self.recent = defaultdict(partial(deque, maxlen=window))
        self.increment = defaultdict(partial(deque, maxlen=2 * window))
        self.feedback_count = 0

    def _reserve_definitions(self):
        if self.property_slots:
            # Registered definitions include pinned dependencies, dormant
            # subroutines and one suspended alternative. They cannot issue
            # trials. The two live budgets are enforced by available_slots.
            definitions = MAX_RULE_STEPS * (self.capacity + min(self.width, self.capacity) + 1)
            self.proposer.max_proposals = definitions
            self.library.max_rules = definitions + len(self.library.atomic_rules())

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.binding is not None and self.binding[1][-1] is None:
            # A world's graph is external evidence. Rebuilding it during
            # replay cannot change a frozen rule snapshot.
            _, ids, target = self.binding
            state["binding"] = None, ids, target
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("operator_bank", None)
        self.__dict__.setdefault("weighted_predictions", False)
        self.__dict__.setdefault("proposal_config", None)
        self.__dict__.setdefault("proposal_stats", Counter())
        self.__dict__.setdefault("regional_plan", None)
        self.__dict__.setdefault("_dormant", {})
        self.__dict__.setdefault("_operand_turn", 0)
        self.__dict__.setdefault("fit_baseline", False)
        self.__dict__.setdefault("specialization", None)
        self.__dict__.setdefault("quick_screen", None)
        self.__dict__.setdefault("opportunity_windows", False)
        self.__dict__.setdefault("_opp_windows", {})
        self.__dict__.setdefault("property_slots", 0)
        if not hasattr(self, "archive"):
            self.archive = RuleArchive(2 * self.capacity)
            if self.history:
                for rule in self.library.macro_rules():
                    if rule.status == "active" or (rule.rule_id, rule.version) in self._dormant:
                        self._remember(rule, self.history[-1])
        # Keep the same macro budget on snapshots from before standalone
        # predicates. Existing pinned steps and their evidence are untouched.
        present = {rule.rule_id for rule in self.library.atomic_rules()}
        for name in ("not", "le", "eq", "div"):
            if name not in present:
                self.library.max_rules += 1
                self.library.register_atomic(AtomicRule(name, _arguments(name), ("out",), partial(_step, name)))
        self._reserve_definitions()

    def bind_associations(self, bank, node_ids, target_node, *, action_column=False):
        """Read-only graph hints, never a source of confirmation credit."""
        ids = tuple(node_ids)
        if (not isinstance(bank, EdgeBank) or not ids
                or not all(type(i) is int for i in (*ids, target_node))
                or (not action_column and len(set(ids)) != len(ids))):
            raise ValueError("expected distinct input node ids and an EdgeBank")
        if self.history or self.pending:
            raise RuntimeError("bind a stable schema before training")
        self.binding = bank, ids + (None,) if action_column else ids, target_node

    def _related(self):
        if self.binding is None or self.binding[0] is None:
            return {}
        bank, ids, target = self.binding
        links = defaultdict(list)
        # For physical prediction only the declared input layout may act
        # as a relay. This excludes value, pain and other feedback nodes.
        physical = set(ids[:-1]) if ids[-1] is None else None
        for edge in bank.edges_of(kind="association"):
            if physical is not None and (edge.source not in physical or edge.target not in physical):
                continue
            if edge.support:
                links[edge.target].append((edge.source, edge.support))
                links[edge.source].append((edge.target, edge.support))
        # Walk back through relay nodes. Limit expansion at each depth.
        scores = {target: 1.}
        frontier = [target]
        for _ in range(self.memory_hops):
            fresh = {}
            for node in frontier:
                for other, support in links[node]:
                    if other not in scores:
                        value = scores[node] * support / (1 + support)
                        fresh[other] = max(value, fresh.get(other, 0.))
            frontier = sorted(fresh, key=fresh.get, reverse=True)[:self.width]
            scores.update((n, fresh[n]) for n in frontier)
            if not frontier:
                break
        if physical is not None:
            # Use evidence for different actions on the target itself.
            # No action can acquire a state node's score by ID collision.
            actions = defaultdict(int)
            for edge in bank.edges_of(kind="action", source=target, target=target):
                if edge.action is not None and edge.support:
                    actions[edge.action] += edge.support
            if len(actions) > 1:
                support = sum(actions.values()) - max(actions.values())
                scores[None] = support / (1 + support)
        return {f"x{i}": scores.get(n, 0.) for i, n in enumerate(ids)}

    def _operands(self):
        """Resolve by version. A live definition supersedes its old operand."""
        known = {}
        for rid, version in self._dormant:
            known[self.expressions[rid]] = self.library.get_rule(rid, version)
        for rule in self.library.macro_rules():
            if rule.status == "active":
                known[self.expressions[rule.rule_id]] = rule
        return known

    def _remember(self, rule, fact):
        rule.metadata["verified_step"] = self.clock
        rule.metadata["verified_revision"] = self.archive.revision
        self.archive.remember(rule, self.expressions[rule.rule_id], self.clock, fact)

    def _compile(self, expr, *, output_kind="value", bindings=None):
        """Compile the meeting path. Reuse a promoted subexpression as one step."""
        steps, slots, cache = [], {}, {}
        known = self._operands()
        calls = []

        def emit(term):
            if isinstance(term, float):
                term = "#" + term.hex()
            if isinstance(term, str):
                slots[term] = RuleSlot(term)
                return term
            if term in cache:
                return cache[term]
            rebound = None
            if bindings and term in bindings:
                template, args = bindings[term]
                mapping = dict(zip((k for k, _ in template.slots), args))
                # Top-level rebindings stay flat to avoid chains of aliases.
                # A proper subterm can call a still-present source by version.
                if term != expr and self.expressions.get(template.source[0]) == template.term:
                    child = self.library.get_rule(*template.source)
                    if child.status != "shadow":
                        rebound = child
                calls.append(dict(source=template.source, revision=template.revision,
                                  binding=tuple(mapping.items()), uses=template.uses,
                                  mean_gain=template.mean_gain, positive_rate=template.positive_rate,
                                  since=template.since, pinned=rebound is not None))
            # Revalidating an entire expression must not add an identity
            # wrapper around the previous trial on every change of context.
            if rebound is not None:
                operation, version = template.source
                inputs = {s.name: emit(mapping.get(s.name, s.name)) for s in rebound.slots}
                output = rebound.outputs[0]
            elif term != expr and term in known:
                child = known[term]
                for slot in child.slots:
                    slots[slot.name] = slot
                operation = child.rule_id
                version = child.version
                inputs = {slot.name: slot.name for slot in child.slots}
                output = child.outputs[0]
            else:
                version = None
                operation, *args = term
                inputs = {key: emit(arg) for key, arg in zip(_arguments(operation), args)}
                output = "out"
            name = f"_v{len(steps)}"
            steps.append(RuleStep(name, operation, inputs, {output: name}, version))
            cache[term] = name
            return name

        final = emit(expr)
        self.serial += 1
        rule = MacroRule(f"learned_{self.serial}", tuple(slots.values()), tuple(steps),
                         (final,), metadata={"expression": _show(expr), "born": self.clock},
                         output_kinds=(output_kind,))
        if calls:
            rule.metadata["transition_operators"] = tuple(calls)
        return self.proposer.propose(rule)

    def _demands(self):
        for row in self.history:
            # Older snapshots stored the loss but not the issued prediction.
            yield row.demand or DiscoveryDemand(self.target, None, row.actual, row.error)

    def _signature(self, expr, rows):
        return tuple(round(v, 12) if _number(v) else v
                     for v in (self._evaluate(expr, f) for f in rows))

    def _regional_trial(self):
        """Use one existing slot for a repair. Fall back if none is suitable."""
        plan = self.regional_plan
        rows = list(self.history)
        live = {self.expressions[r.rule_id] for r in self.library.macro_rules()
                if r.status in ("active", "candidate") or "paused_by" in r.metadata}
        if self.quick_screen is not None:
            live.update(ticket.term for ticket in self.quick_screen.batch)
        blocked = live | {expr for end, expr in self.seen if end > self.clock}
        signatures = {self._signature(expr, rows) for expr in live}
        threshold = 0.
        for expr, rule in self._operands().items():
            if rule.status == "active":
                values = [self._evaluate(expr, row) for row in rows]
                gain = sum(r.baseline_loss - self.loss(v, r.actual)
                           for r, v in zip(rows, values) if v is not None) / len(rows)
                threshold = max(threshold, gain)
        choice = None
        for expr in repairs(self, plan):
            if expr in blocked or self._signature(expr, rows) in signatures:
                continue
            option = expr[2] if plan.repair_left else expr[3]
            gains = [[], []]
            parent_gains = [[], []]
            total = 0.
            for i, (row, weak) in enumerate(zip(rows, plan.mask)):
                # Both branches run even on the trusted side. Check the
                # option before calling a potentially numeric-only loss.
                value = self._evaluate(option, row)
                if value is None or _number(value) != _number(row.actual):
                    break
                loss = self.loss(value, row.actual)
                if not isfinite(loss):
                    break
                half = int(i >= len(rows) // 2)
                if weak:
                    gains[half].append(row.error - loss)
                else:
                    parent_gains[half].append(loss - row.error)
                    loss = row.error
                total += row.baseline_loss - loss
            else:
                gain = total / len(rows)
                if (isfinite(gain) and gain > threshold + 1e-15
                        and all(fsum(block) > 0 for block in gains)):
                    # If the best replacement also works on the trusted side,
                    # let ordinary search try it without a redundant condition.
                    threshold = gain
                    choice = expr if all(fsum(block) > 0 for block in parent_gains) else None
        if choice is None:
            return False
        if self.quick_screen is not None:
            self.quick_screen.waiting.pop(choice, None)
        rule = self._compile(choice)
        self.expressions[rule.rule_id] = choice
        info = dict(source=plan.source[1:], revision=plan.source[0],
                    predicate=plan.predicate, repair_left=plan.repair_left,
                    support=sum(plan.mask), contrast=plan.contrast)
        rule.metadata["regional"] = info
        self._record_proposal(rule, dict(step=self.clock, action="propose", target=self.target,
                                         expression=_show(choice), regional=info.copy(),
                                         discovery_gain=threshold))
        self.proposal_stats["regional_proposed"] += 1
        return True

    def _search(self, shared=None, *, on_budget_miss=None, on_shortlist=None, bonus=0):
        # Expire rejections by factual time, even when no other expressions
        # have appeared. A missing branch in one cohort can reappear later.
        while self.seen and self.seen[0][0] <= self.clock:
            self.seen.popleft()
        cooling = {expr for _, expr in self.seen}
        rows = list(self.history)
        screen = self.quick_screen
        if screen is not None and len(screen.history) < self.window:
            screen = None  # no pooled evidence across background versions
        # Keep correct observations in the inverse constraints too. A new
        # explanation must account for the entire window that triggered it.
        target = [d.actual for d in self._demands()]
        baseline = [self.loss(r.baseline, y) for r, y in zip(rows, target)]
        inputs = {key: [r.inputs[key] for r in rows] for key in rows[0].inputs}
        available = inputs.copy()
        known = self._operands()
        for expr in known:
            available[expr] = [self._evaluate(expr, f) for f in rows]
        live = {self.expressions[r.rule_id] for r in self.library.macro_rules()
                if r.status in ("candidate", "active") or "paused_by" in r.metadata}
        if self.quick_screen is not None:
            live.update(t.term for t in self.quick_screen.batch)
        # Pruning operands must never lower the admission threshold. A
        # missing forecast contributes zero improvement on that fact.
        active_gains = {
            key: sum(b - self.loss(v, y) for b, v, y in zip(baseline, values, target)
                     if v is not None) / len(rows)
            for key, values in available.items() if key in known and known[key].status == "active"
        }
        best_active = max(active_gains.values(), default=0.)
        # Graph hints rank operands only under a binding budget. Actual
        # predictive gain still controls admission and future confirmation.
        related = self._related()
        ranked = list(available)
        if len(ranked) > self.width:
            def affinity(key):
                vals = available[key]
                return (-related.get(key, 0.), sum(self.loss(v, y) for v, y in zip(vals, target)))
            ranked.sort(key=affinity)
        protected = [max(active_gains, key=active_gains.get)] if active_gains else []
        dormant = [expr for expr, rule in known.items() if rule.status == "retired"]
        if dormant and len(protected) + 1 < self.width:
            protected.append(dormant[self._operand_turn % len(dormant)])
        # Do not spend two slots on a verified copy and its input.
        aliases = {expr[1] for expr in protected if expr[0] == "copy"}
        pool = [key for key in ranked if key not in aliases]
        keys = select_operands(pool, self.width, self._operand_turn, protected=protected)
        self._operand_turn += 1
        columns = {k: available[k] for k in keys}
        ops = ["copy"]
        if any(r.links for r in rows):
            ops.append("read")
        if all(_number(v) for v in target):
            ops.extend(("sub", "add", "mul"))
        if all(isinstance(v, bool) for v in target):
            ops.extend(("xor", "and", "or"))

        forecasts = [row.baseline for row in rows]
        correctable = ("add" in ops and all(map(_number, forecasts)) and any(forecasts)
                       and forecasts not in columns.values())
        # Propagate a numeric residual through an existing concept. Fit
        # only on past observations; parameters become pinned input slots.
        fitted = []
        if "add" in ops:
            numeric = {key: values for key, values in inputs.items() if all(map(_number, values))}
            # Fit on bounded, independent parent/input pools. Even a single
            # frontier slot can then refine an active parent using a raw input.
            parents = [k for k in sorted(active_gains, key=active_gains.get, reverse=True)
                       if all(map(_number, available[k]))][:self.width]
            if self.fit_baseline and correctable and not parents:
                # A cold learner has no verified parent yet. The background
                # is already an issued estimate, so fit its error directly.
                available["baseline"] = forecasts
                parents.append("baseline")
            regressors = [key for key in ranked if key in numeric][:self.width]
            for parent in parents:
                residual = [t - est for t, est in zip(target, available[parent])]
                if self.context_selection and parent != "baseline":
                    fitted.extend(modulated_residuals(parent, numeric, residual,
                                                      width=self.width, turn=self._interaction_round))
                avg = sum(residual) / len(rows)
                for key in regressors:
                    values = numeric[key]
                    center = sum(values) / len(rows)
                    var = sum((x - center) * (x - center) for x in values)
                    if not isfinite(var) or var <= 1e-15:
                        continue
                    slope = sum((x - center)*(r - avg) for x, r in zip(values, residual)) / var
                    intercept = avg - slope * center
                    if not isfinite(slope) or not isfinite(intercept):
                        continue
                    fitted.append(("add", parent, ("add", float(intercept),
                                                    ("mul", float(slope), key))))
            if self.context_selection and active_gains and numeric:
                self._interaction_round += 1

        # Each demand is a vector of possible predecessors, one per fact.
        demands = []
        for op in ops:
            for rhs in (columns if op in _BINARY else (None,)):
                right = columns[rhs] if rhs is not None else [None] * len(rows)
                needs = [_required(op, y, b, f.links) for y, b, f in zip(target, right, rows)]
                if any(needs):
                    demands.append((op, rhs, needs))

        # Keep the issued forecast read-only. Search for a correction alongside
        # whole replacements without displacing a raw input in the frontier.
        if correctable:
            for op in ("add", "sub", "mul"):
                needs = [{b - y} if op == "sub" else _required(op, y, b, {})
                         for y, b in zip(target, forecasts)]
                demands.append((op, "baseline", needs))

        # Propagate demands beyond a two-hop meeting, even when none of
        # the intermediate results is itself a useful prediction.
        if "read" in ops:
            predecessors = [{y} for y in target]
            for depth in range(1, self.memory_hops):
                predecessors = [{x for x, y in row.links.items() if y in wanted}
                                for row, wanted in zip(rows, predecessors)]
                if not any(predecessors):
                    break
                if depth > 1:
                    demands.append((depth, None, predecessors))

        # Only retain intermediate nodes closest to a backward demand.
        def distance(vals, needs):
            return sum(0. if wanted is None else
                       min((self.loss(v, w) for w in wanted), default=1.)
                       for v, wanted in zip(vals, needs))

        frontier = dict(columns)
        for op in ops:
            if op == "copy":
                continue
            for args in product(columns, repeat=2 if op in _BINARY else 1):
                if len(args) == 2 and op != "sub" and _show(args[0]) > _show(args[1]):
                    continue
                if len(args) == 2 and args[0] == args[1] and op in ("or", "and"):
                    continue
                expression = (op, *args)
                vals = [_apply(op, values, row.links) for row, values in
                        zip(rows, zip(*(columns[a] for a in args)))]
                if any(v is not None for v in vals):
                    frontier[expression] = vals
        # Learned operations compete in the ordinary forward/inverse search.
        # Keep fully expanded syntax for live planning, budgets and replay.
        bindings = {}
        if self.operator_bank is not None:
            for expression, call in self.operator_bank.bindings(self.clock, columns, self.memory_hops):
                if expression in frontier or expression in known:
                    continue
                values = [self._evaluate(expression, row) for row in rows]
                if any(v is not None for v in values):
                    frontier[expression] = values
                    bindings[expression] = call
                    self.operator_bank.stats["expanded"] += 1
        best = {}
        alternatives = {}

        def measure(expr, predicted):
            # A type mismatch has a categorical loss of one. It must not
            # appear to improve a squared error larger than one.
            if any(_number(v) != _number(y) for v, y in zip(predicted, target) if v is not None):
                return -float("inf")
            gains = [b - self.loss(v, y) if v is not None else 0.
                     for b, v, y in zip(baseline, predicted, target)]
            if not all(map(isfinite, gains)):
                return -float("inf")
            if (self.context_selection and all(v is not None for v in predicted)
                    and any(g > 0 for g in gains)):
                alternatives[expr] = gains
            return sum(gains) / len(rows)

        if self.context_selection:
            for expr, vals in columns.items():
                measure(expr, vals)
        # Use the observed payoff of earlier internal choices to break
        # ties in a limited proposal budget. No label from a future step.
        evidence = defaultdict(list)
        for rule in self.library.macro_rules():
            if (rule.status == "retired" or "specialization" in rule.metadata
                    or ("property" in rule.metadata and rule.status != "active")):
                continue
            ev = self.library.evidence_for(rule.rule_id)
            if ev.tries:
                evidence[self.expressions[rule.rule_id][0]].append(ev.mean_gain)
        measured_bindings = set()

        def consider(expr):
            if expr in best or expr in cooling or expr in live:
                return
            if not fits_rule_budget(expr, self.memory_hops):
                return
            predicted = [self._evaluate(expr, row) for row in rows]
            gain = measure(expr, predicted)
            if bindings and expr not in measured_bindings and bindings_for(expr, bindings):
                measured_bindings.add(expr)
                stats = self.operator_bank.stats
                stats["evaluated"] += 1
                stats["positive"] += int(gain > 0)
                stats["competitive"] += int(gain > 0 and gain > best_active + 1e-15)
            if gain > 0:
                best[expr] = gain

        for expr in dormant:
            consider(expr)
        for expr in fitted:
            consider(expr)
        for op, rhs, needs in demands:
            ranked = sorted(frontier, key=lambda term: distance(frontier[term], needs))
            for lhs in ranked[:self.width]:
                if isinstance(op, int):
                    expr = lhs
                    for _ in range(op):
                        expr = ("read", expr)
                    consider(expr)
                    continue
                if op in ("or", "and") and lhs == rhs:
                    continue
                if rhs == "baseline":
                    expr = (op, rhs, lhs)
                else:
                    expr = (op, lhs) if rhs is None else (op, lhs, rhs)
                consider(lhs if op == "copy" and isinstance(lhs, tuple) else expr)

        if "add" in ops and max(best.values(), default=best_active) < sum(baseline) / len(rows):
            for expr in arithmetic_meetings(columns, frontier, target, limit=self.width,
                                             baseline=forecasts if correctable else None):
                consider(expr)
            for expr in ratio_meetings(columns, target, limit=self.width):
                consider(expr)

        if "xor" in ops:
            for expr in boolean_terms(columns, frontier):
                consider(expr)
        rare = [] if screen is not None else None
        if self.context_selection:
            route = propose_selection(
                columns, alternatives, width=self.width, frontier=frontier, measure=measure,
                minimum=max(2, self.library.min_confirmations // 2),
                rare=rare,
                incumbent=sum(b - r.error for b, r in zip(baseline, rows)))
            if route is not None:
                consider(route)

        # Restore syntax, not a live library entry. Direct rediscoveries
        # already in best are not reported as a successful archive lookup.
        recalled = {}
        def recall(past):
            for item in past:
                if item.term not in best:
                    consider(item.term)
                    if item.term in best:
                        recalled[item.term] = item.trace("restore", self.archive.revision)
            if (past and "add" in ops and self.loss is _loss
                    and max(best.values(), default=best_active) < sum(baseline) / len(rows)):
                edit = self.archive.adaptation(past, rows, columns, self.width,
                                               self._operand_turn - 1, self._evaluate)
                if edit is not None and edit[0] not in best:
                    expr, origin = edit
                    consider(expr)
                    if expr in best:
                        recalled[expr] = origin

        if self.archive.entries:
            recall(list(self.archive.compatible(rows, live | set(known) | cooling)))

        def uses_operand(expr):
            return isinstance(expr, tuple) and (
                expr in known or any(uses_operand(child) for child in expr[1:]))

        def rank(expr):
            prior = evidence[expr[0]]
            reuse = bool(known) and uses_operand(expr)
            return (-best[expr], not reuse, -sum(prior) / (1 + len(prior)), len(_show(expr)), _show(expr))

        # Screen against current knowledge on identical prefixes. Do not
        # spend multiple trials on empirically identical paths.
        def signature(expr):
            return self._signature(expr, rows)

        signatures = {signature(expr) for expr in live}

        def eligible(expr):
            sig = signature(expr)
            if sig in signatures or best[expr] <= best_active + 1e-15:
                return False
            signatures.add(sig)
            return True

        def issue(expr, source=None):
            rule = self._compile(expr, bindings=bindings)
            self.expressions[rule.rule_id] = expr
            event = dict(step=self.clock, action="propose", target=self.target,
                         expression=_show(expr), discovery_gain=best[expr])
            if expr in recalled:
                rule.metadata["recall"] = recalled[expr]
                event["recall"] = recalled[expr].copy()
            if source is not None:
                rule.metadata["specialization"] = source
                event["specialization"] = source.copy()
            if screen is not None and source is None and expr not in recalled:
                screen.track(rule, expr, self.clock, best[expr],
                             operator_bindings=bindings_for(expr, bindings))
            self._record_proposal(rule, event)

        # Plan the local cohort before cross-target discovery. Keep the
        # ordinary leader, any local recall and the separate retry budget.
        retry = self.specialization
        trials = self.trials + bonus
        reserve = retry is not None and retry.reserve_trial and trials > 1
        budget = min(trials, self.available_slots())
        slots = min(trials - int(reserve), budget)
        planned = []
        borrowed = False
        ordered = sorted(best, key=rank)
        for expr in ordered:
            if len(planned) >= slots:
                break
            if borrowed and expr in recalled:
                continue
            if eligible(expr):
                planned.append(expr)
                borrowed |= expr in recalled
        if on_shortlist is not None:
            on_shortlist(tuple((t, best[t], t in recalled) for t in ordered),
                         tuple(planned), best_active)
        # Explain the local shortlist before a loan, retry or screen can
        # change it. A duplicate prediction can be selected under other syntax.
        if measured_bindings:
            for expr in measured_bindings.intersection(best):
                if best[expr] <= best_active + 1e-15:
                    continue
                if expr in planned:
                    outcome = "local_selected"
                elif signature(expr) in signatures:
                    outcome = "local_duplicate"
                elif borrowed and expr in recalled:
                    outcome = "local_recall_limit"
                else:
                    outcome = "local_budget"
                    if on_budget_miss is not None:
                        # Immutable syntax and pre-trial scores only. The observer
                        # cannot spend a slot or participate in winner selection.
                        on_budget_miss(
                            term=expr, rank=ordered.index(expr) + 1,
                            gain=best[expr], active_gain=best_active,
                            selected=tuple(planned), selected_gains=tuple(best[t] for t in planned),
                            operators=bindings_for(expr, bindings))
                self.operator_bank.stats[outcome] += 1
        if (shared is not None and not borrowed and (len(planned) < slots or slots > 1)
                and max(best.values(), default=best_active) < sum(baseline) / len(rows)):
            local = set(recalled)
            recall(list(shared.borrow(self)))
            extra = recalled.keys() - local
            deferred = None
            for expr in sorted(extra, key=rank):
                if len(planned) == slots:
                    # A better mean alone can destroy a useful local lineage.
                    # Replace the last trial only on pointwise dominance over
                    # it and a strict mean improvement over the best local fit.
                    if best[expr] <= best[planned[-1]]:
                        break
                    leader = best[expr] > best[planned[0]]
                    dominates = (expr in alternatives and planned[-1] in alternatives
                                 and all(a >= b for a, b in zip(alternatives[expr],
                                                                alternatives[planned[-1]])))
                    if not leader or not dominates:
                        if deferred is None and signature(expr) not in signatures:
                            deferred = dict(step=self.clock, action="defer", target=self.target,
                                            expression=_show(expr), term=expr, recall=recalled[expr].copy(),
                                            discovery_gain=best[expr], beats_leader=leader,
                                            dominates_last=dominates)
                        continue
                if eligible(expr):
                    if len(planned) == slots:
                        signatures.remove(signature(planned.pop()))
                    planned.append(expr)
                    break
            if deferred is not None:
                self.events.append(deferred)
            # A declined loan must not block an independent local retry.
            for expr in extra.difference(planned):
                del best[expr], recalled[expr]
        if screen is not None and not screen.batch:
            def make_ticket(expr):
                return screen.ticket(self, expr, best[expr],
                                     operator_bindings=bindings_for(expr, bindings))

            # Protect the ordinary leader, explicit transfers and any
            # specialization reservation. Only the last local slot competes.
            contenders = planned if trials == 1 else planned[1:]
            tail = next((e for e in reversed(contenders) if e not in recalled), None)
            if len(planned) < slots:
                tail = None
            can_compete = tail is not None or len(planned) < slots
            ready = sorted(screen.ready(), key=lambda t: -t.gain)
            for ticket in ready if can_compete else ():
                expr = ticket.term
                if expr in live or expr in recalled or expr in planned:
                    continue
                consider(expr)
                if expr in best and eligible(expr):
                    if tail is not None:
                        planned.remove(tail)
                    screen.waiting.pop(expr)
                    self._issue_screened(ticket, "wake")
                    budget -= 1
                    can_compete = False
                    break
            if rare:
                expr = rare[0]
                if expr not in screen.waiting and expr not in planned:
                    consider(expr)
                    if expr in best and expr not in recalled and eligible(expr):
                        ticket = make_ticket(expr)
                        screen.stats["rare"] += 1
                        if can_compete:
                            screen.batch.append(ticket)
                        else:
                            screen.park(ticket, self.clock)
            if can_compete:
                # Bound historical scoring to one additional runner-up.
                for expr in sorted(best, key=rank):
                    if expr not in recalled and expr not in screen.waiting and eligible(expr):
                        screen.batch.append(make_ticket(expr))
                        break
                if screen.batch:
                    if tail is not None:
                        planned.remove(tail)
                        screen.batch.insert(0, make_ticket(tail))
                    screen.stats["batches"] += 1
                    budget -= 1
        for expr in planned:
            if screen is not None:
                screen.waiting.pop(expr, None)
            issue(expr)
        if retry is None:
            return
        if len(planned) >= budget:
            retry.rejected.clear()
            return
        repairs = {}
        minimum = max(2, self.library.min_confirmations // 2)
        for expr, source in retry.proposals(columns, minimum, self._evaluate):
            if expr in best:
                continue
            consider(expr)
            if expr in best:
                repairs[expr] = source
        for expr, source in sorted(repairs.items(), key=lambda pair: -pair[1]["margin"]):
            if eligible(expr):
                issue(expr, source)
                break

    def _record_proposal(self, rule, event):
        if "transition_operators" in rule.metadata:
            event["transition_operators"] = rule.metadata["transition_operators"]
            self.operator_bank.stats["proposed"] += 1
        self.events.append(event)

    def _issue_screened(self, ticket, reason):
        """Nothing seen during scheduling counts toward either formal window."""
        screen = self.quick_screen
        if self.available_slots() <= 0 or ticket.term in self.expressions.values():
            screen.stats["blocked"] += 1
            return
        rule = self._compile(ticket.term, bindings=dict(ticket.operator_bindings))
        self.expressions[rule.rule_id] = ticket.term
        rule.metadata["screen_revision"] = screen.revision
        screen.track(rule, ticket.term, ticket.born, ticket.gain,
                     operator_bindings=ticket.operator_bindings)
        screen.stats[reason] += 1
        screen.events.append((self.clock, reason, ticket.term))
        self._record_proposal(rule, dict(
            step=self.clock, action="propose", target=self.target,
            expression=rule.metadata["expression"], discovery_gain=ticket.gain, screen=reason))

    def _evaluate(self, term, fact):
        if isinstance(term, float):
            return term
        if isinstance(term, str):
            if term == "baseline":
                return fact.baseline
            if term.startswith("$"):
                return json.loads(term[1:])
            return fact.inputs[term]
        return _apply(term[0], tuple(self._evaluate(x, fact) for x in term[1:]), fact.links)

    def _score(self, rule):
        if rule.metadata.get("resuming"):
            return 0.
        gains = self.recent.get(rule.rule_id)
        return sum(gains) / len(gains) if gains else 0.

    def _rank(self, rule):
        # Recent errors take priority. When equivalent transfers again tie
        # after a quiet window, retain the earlier distinguishing evidence.
        recent = self._score(rule)
        if recent > 0 and "property_null" in rule.metadata:
            # A fitted concept passed against the incumbent at issuance.
            # Another rule may have improved since. Compare both forecasts
            # on their common factual window before replacing that rule.
            peers = (r for r in self.library.macro_rules() if r.status == "active"
                     and "property_null" not in r.metadata)
            peer = max(peers, key=self._score, default=None)
            reference = self._score(peer) if peer is not None else 0.
            if 0. < reference <= recent:
                a, b = self.recent[rule.rule_id], self.recent[peer.rule_id]
                if (min(len(a), len(b)) < self.window
                        or not _supported_gain([x-y for x, y in zip(a, b)])):
                    return reference, -1, 0.
        if "property" in rule.metadata:
            return recent, 0, self.library.evidence_for(rule.rule_id).mean_gain
        return recent, 1, 0.

    def ranked_expressions(self):
        """Read-only order for the numeric batch evaluator, ties by library order."""
        live = (r for r in self.library.macro_rules() if r.status == "active")
        for rule in sorted(live, key=self._rank, reverse=True):
            if self._score(rule) <= 0:
                break
            yield self.expressions[rule.rule_id]

    def _inputs(self, inputs):
        inputs = {f"x{i}": x for i, x in enumerate(inputs)}
        if not inputs or (self.history and inputs.keys() != self.history[0].inputs.keys()):
            raise ValueError("one stable input schema per target")
        if self.binding is not None and len(inputs) != len(self.binding[1]):
            raise ValueError("node binding does not match inputs")
        return inputs

    @staticmethod
    def _rule_state(rule, inputs, baseline, links):
        values = inputs.copy()
        for slot in rule.slots:
            if slot.name.startswith("#"):
                values[slot.name] = float.fromhex(slot.name[1:])
            elif slot.name.startswith("$"):
                values[slot.name] = json.loads(slot.name[1:])
            elif slot.name == "baseline":
                values[slot.name] = baseline
        return TransitionState(values=values, context=links)

    def alternatives(self, inputs, baseline, *, memory=None):
        """Read resolved positive-credit forecasts without picking or averaging.

        Suitable as a lazy field provider for DemandPredictor. This call
        creates no factual trial and never treats the baseline as a vote.
        """
        inputs = self._inputs(inputs)
        links = _links(memory)
        outputs = {}
        for rule in self.library.macro_rules():
            if rule.status != "active" or self._score(rule) <= 0:
                continue
            state = self._rule_state(rule, inputs, baseline, links)
            result = RuleTransition(self.library, rule).apply(state)
            value = result.metadata.get("value") if result.success else None
            if value is not None and (not _number(value) or isfinite(value)):
                outputs[rule.rule_id, rule.version] = value
        return outputs

    def predict(self, inputs, baseline, *, memory=None, learn=False, trace=None):
        if learn and self.pending is not None:
            raise RuntimeError("settle the previous forecast first")
        inputs = self._inputs(inputs)
        links = _links(memory)
        trials = []
        voters = []
        prediction, winner, best = baseline, None, (0., 0, 0.)
        for rule in self.library.macro_rules():
            if rule.status != "active" and not (learn and rule.status == "candidate"):
                continue
            state = self._rule_state(rule, inputs, baseline, links)
            transition = RuleTransition(self.library, rule)
            if learn:
                result = self.session.run(transition, state, advance=False,
                                          metadata={"target": self.target, "step": self.clock})
                episode = self.session.last_episode_id
            else:
                result = transition.apply(state)
            value = result.metadata.get("value") if result.success else None
            if learn:
                branches = ()
                expr = self.expressions[rule.rule_id]
                if rule.status == "candidate" and expr[0] == "select":
                    fact = _Fact(inputs, baseline, links, None, 0.)
                    branches = tuple(self._evaluate(term, fact) for term in expr[2:])
                if rule.status == "candidate" and "property" in rule.metadata:
                    # Issue the unmodified property on the same inputs before
                    # observing the successor, even if it is no longer live.
                    fact = _Fact(inputs, baseline, links, None, 0.)
                    if "property_null" in rule.metadata:
                        branches += (self._evaluate(rule.metadata["property_null"], fact),)
                    branches += (self._evaluate(rule.metadata["property_child"], fact),)
                trials.append((rule, episode, value, branches))
            if rule.status == "active" and value is not None:
                if self.weighted_predictions:
                    credit = self._score(rule)
                    if credit > 0:
                        voters.append((rule, value, credit))
                    continue
                score = self._rank(rule)
                if score[0] > 0 and score > best:
                    prediction, winner, best = value, rule.rule_id, score
        members = ()
        if self.weighted_predictions:
            prediction, members = combine(self, voters, baseline)
            if len(members) == 1:
                winner = members[0][0]
            if trace is not None:
                outputs = {rule.rule_id: value for rule, value, _ in voters}
                trace["votes"] = tuple(dict(rule_id=rid, version=version, weight=weight,
                                            prediction=outputs[rid], expression=_show(self.expressions[rid]))
                                       for rid, version, weight in members)
        if learn:
            if self.quick_screen is not None:
                self.quick_screen.preview(self, _Fact(inputs, baseline, links, None, 0.))
            # Freeze the pre-feedback vote. Caller-owned trace dictionaries
            # must never be able to change the pending predictions or weights.
            issuer = members if len(members) > 1 else winner
            self.pending = inputs, baseline, links, prediction, issuer, trials
        if trace is not None:
            trace.update(winner=winner, expression=_show(self.expressions[winner]) if winner else None)
        return prediction

    def settle(self, actual, *, episode=None):
        fact, scores = self._prepare_settlement(actual, env_episode=episode)
        self._commit_settlement(fact, scores)
        self._discover()
        return fact.error

    def _prepare_settlement(self, actual, *, env_episode=None):
        """Run every loss callback before writing any evidence or advancing time."""
        if self.pending is None:
            raise RuntimeError("a factual prediction is required")
        inputs, baseline, links, prediction, issuer, trials = self.pending
        ensemble = isinstance(issuer, tuple)
        weights = ({rid: weight for rid, _, weight in issuer} if ensemble
                   else {issuer: 1.} if issuer is not None else {})
        forecasts = {} if self.weighted_predictions else None

        def checked_loss(value):
            try:
                result = float(self.loss(value, actual))
            except OverflowError as exc:
                raise ValueError("non-finite loss") from exc
            if not isfinite(result):
                raise ValueError("non-finite loss")
            return result

        base_loss = checked_loss(baseline)
        residual = checked_loss(prediction)
        demand = DiscoveryDemand(self.target, prediction, actual, residual)
        scores = []
        for rule, episode, value, branches in trials:
            loss = checked_loss(value) if value is not None else base_loss
            gain, increment = base_loss - loss, residual - loss
            margins = tuple(checked_loss(other) - loss if value is not None and other is not None
                            else 0. for other in branches)
            evidence = self.library.evidence_for(rule.rule_id)
            if not all(map(isfinite, (gain, increment, *margins, evidence.gain_square_sum + gain * gain))):
                raise ValueError("non-finite loss difference or accumulated evidence")
            scores.append(_TrialScore(rule, episode, value is not None, gain, increment, margins,
                                      value is not None and value != baseline))
            if forecasts is not None:
                forecasts[rule.rule_id] = Forecast(rule.version, value, weights.get(rule.rule_id, 0.),
                                                   loss, gain)
        checks = ()
        if self.quick_screen is not None:
            checks = tuple(self.quick_screen.prepare(
                baseline, base_loss, residual, checked_loss, episode=env_episode,
            ))
        issued_by = None
        if issuer is not None and self.proposal_config is not None:
            if ensemble:
                issued_by = self.archive.revision, tuple(sorted((rid, v) for rid, v, _ in issuer))
            else:
                issued_by = self.archive.revision, issuer, self.library.get_rule(issuer).version
        return _Fact(inputs, baseline, links, demand.actual, demand.error,
                     checks, env_episode, demand, base_loss, issued_by, forecasts), scores

    def _same_fit(self, rule):
        """Keep both validation blocks on the background that issued the trial."""
        meta = rule.metadata
        source = meta.get("specialization")
        if source is not None and source["revision"] != self.specialization.revision:
            return False
        if "screen_revision" in meta and meta["screen_revision"] != self.quick_screen.revision:
            return False
        for key in ("recall", "property", "regional"):
            if key in meta and meta[key]["revision"] != self.archive.revision:
                return False
        return all(call["revision"] == self.archive.revision
                   for call in meta.get("transition_operators", ()))

    def _commit_settlement(self, fact, scores):
        _, _, _, _, issuer, _ = self.pending
        selected = ({rid for rid, _, _ in issuer} if isinstance(issuer, tuple)
                    else {issuer} if issuer is not None else set())
        self.pending = None
        self.clock += 1
        if self.operator_bank is not None:
            # A contributor earns its own paired gain, never the aggregate gain.
            uses = ((s, self.expressions[s.rule.rule_id]) for s in scores
                    if s.rule.rule_id in selected and s.rule.status == "active"
                    and s.resolved and (s.changed or s.gain != 0.))
            self.operator_bank.observe_many(self.clock, self.archive.revision, fact, uses)
        ticket = None
        if self.quick_screen is not None:
            checks = fact.checks
            if checks:
                fact = replace(fact, checks=())
            ticket = self.quick_screen.observe(self.clock, fact, checks)
        if self.specialization is not None:
            self.specialization.rows.append(fact)
        # Compare challengers on the same facts as the incumbent. Wait for
        # two disjoint blocks so a single lucky run cannot promote a rule.
        promotions, property_promotions = [], []
        for score in scores:
            rule, gain = score.rule, score.gain
            self.session.kernel.observe_feedback(score.episode, gain, metadata={
                "selected": rule.rule_id in selected, "resolved": score.resolved})
            before = rule.status
            self.feedback_count += 1
            ev = self.library.evidence_for(rule.rule_id)
            ev.observe(gain)
            self.recent[rule.rule_id].append(gain)
            if before == "candidate":
                if "screen_guard" in rule.metadata and (score.changed or not score.resolved):
                    rule.metadata["screen_observed"] = True
                expr = self.expressions[rule.rule_id]
                prop = rule.metadata.get("property")
                from .rule_quick_screen import guarded as _is_guarded
                use_opp = (getattr(self, "opportunity_windows", False)
                           and prop is None and _is_guarded(expr))
                if use_opp:
                    opp = self._opp_windows.setdefault(rule.rule_id, _OpportunityTrial())
                    opp.observe(score.increment, gain, score.margins,
                                score.changed and score.resolved, fact.episode)
                    max_steps = 4 * 2 * self.window
                    if len(opp.completed) >= 2:
                        self._opp_windows.pop(rule.rule_id, None)
                        self.increment.pop(rule.rule_id, None)
                        self.branch_gains.pop(rule.rule_id, None)
                        w1, w2 = opp.completed[0], opp.completed[1]
                        improves = (fsum(w1[0]) > 0 and fsum(w2[0]) > 0
                                    and fsum(w1[1]) > 0 and fsum(w2[1]) > 0)
                        supported = all(
                            fsum(s1) > 0 and fsum(s2) > 0
                            for s1, s2 in zip(w1[2], w2[2])
                        ) if (w1[2] and w2[2]) else True
                        all_inc = w1[0] + w2[0]
                        delta = fsum(all_inc) / max(1, len(all_inc))
                        if self._same_fit(rule) and supported and improves and ev.hits > ev.misses:
                            promotions.append((delta, rule))
                        else:
                            self.library.retire(rule.rule_id)
                            if self.quick_screen is not None and not opp.any_trigger:
                                self.quick_screen.return_unseen(rule, expr, self.clock)
                    elif opp.steps >= max_steps or (len(opp.completed) == 1
                                                    and (fsum(opp.completed[0][0]) <= 0
                                                         or fsum(opp.completed[0][1]) <= 0)):
                        self._opp_windows.pop(rule.rule_id, None)
                        self.increment.pop(rule.rule_id, None)
                        self.branch_gains.pop(rule.rule_id, None)
                        self.library.retire(rule.rule_id)
                        if self.quick_screen is not None and not opp.any_trigger:
                            self.quick_screen.return_unseen(rule, expr, self.clock)
                else:
                    paired = self.increment[rule.rule_id]
                    paired.append((score.increment, gain))
                    if score.margins:
                        # Both arms must beat using the other arm everywhere.
                        # Never grant branch evidence on an unresolved lookup.
                        margins = self.branch_gains.setdefault(rule.rule_id, [[] for _ in score.margins])
                        for series, margin in zip(margins, score.margins):
                            series.append(margin)
                    if ev.tries == 2 * self.window:
                        # A failing incumbent can be worse than the baseline.
                        # Beat both independently in both windows. Subtracting
                        # one window from the total can erase a small gain.
                        increments, gains = zip(*self.increment.pop(rule.rule_id))
                        improves = all(fsum(series[:self.window]) > 0 and fsum(series[self.window:]) > 0
                                       for series in (increments, gains))
                        delta = fsum(increments) / len(increments)
                        comparisons = self.branch_gains.pop(rule.rule_id, ())
                        if prop is not None:
                            child = comparisons.pop()
                            halves = fsum(child[:self.window]), fsum(child[self.window:])
                            rule.metadata["child_gains"] = halves
                            improves &= min(halves) >= 0 and max(halves) > 0
                            if "property_null" in rule.metadata:
                                null = comparisons[-1]
                                rule.metadata["concept_gains"] = (fsum(null[:self.window]),
                                                                  fsum(null[self.window:]))
                        supported = all(min(sum(s[:self.window]), sum(s[self.window:])) > 0
                                        and sum(x > 0 for x in s) >= self.library.min_confirmations
                                        for s in comparisons)
                        if (self._same_fit(rule) and supported and improves
                                and ev.hits - ev.misses >= self.library.min_confirmations
                                and _supported_gain(increments)):
                            if prop is None:
                                promotions.append((delta, rule))
                            else:
                                property_promotions.append((delta, rule))
                        else:
                            self.library.retire(rule.rule_id)
                            if self.quick_screen is not None:
                                self.quick_screen.return_unseen(rule, self.expressions[rule.rule_id], self.clock)
                            if (self.specialization is not None and prop is None
                                    and "specialization" not in rule.metadata):
                                self.specialization.remember(rule, self.expressions[rule.rule_id], gains)
            elif rule.metadata.get("resuming") and len(self.recent[rule.rule_id]) < self.window:
                continue
            elif sum(self.recent[rule.rule_id]) < 0:
                self.library.retire(rule.rule_id)
                if self.capacity > 1:
                    self._dormant[rule.rule_id, rule.version] = (
                        self.clock + max(self.interval, 2 * self.window))
            elif before == "active":
                rule.metadata.pop("resuming", None)
            if rule.status != before:
                self.events.append(dict(step=self.clock, action=rule.status, target=self.target,
                                        expression=rule.metadata["expression"], gain=ev.mean_gain))
        promoted = []
        for cohort in (promotions, property_promotions):
            if not cohort:
                continue
            _, chosen = max(cohort, key=lambda item: item[0])
            trace = chosen.metadata.get("trial_predictions")
            for delta, rule in cohort:
                # Distinct structures that independently passed both windows
                # and predicted identically remain live until facts separate them.
                other = rule.metadata.pop("trial_predictions", None)
                keep = rule is chosen or (trace is not None and len(trace) == 2*self.window
                                           and None not in trace and trace == other)
                rule.status = "active" if keep else "retired"
                if keep:
                    self._remember(rule, fact)
                    if "regional" in rule.metadata:
                        self.proposal_stats["regional_validated"] += 1
                    if "transition_operators" in rule.metadata:
                        self.operator_bank.stats["validated"] += 1
                    if self.property_slots:
                        promoted.append(self.archive.entries[self.expressions[rule.rule_id]])
                self.events.append(dict(step=self.clock, action=rule.status,
                                        target=self.target, expression=rule.metadata["expression"],
                                        paired_gain=delta))
        # A paused version keeps its original evidence. A failed replacement
        # (including a refit mid-trial) cannot evict that version.
        for score in scores:
            challenger = score.rule
            if challenger.status == "candidate":
                continue
            key = challenger.metadata.pop("replaces", None)
            if key is not None:
                old = self.library.get_rule(*key)
                del old.metadata["paused_by"]
                if challenger.status != "active":
                    old.status = "active"
                    # Previous gains refer to a different slice of reality.
                    # Keep lifetime evidence but wait for a comparable window.
                    self.recent[old.rule_id].clear()
                    old.metadata["resuming"] = True
                self.events.append(dict(step=self.clock, target=self.target,
                                        action="replace" if challenger.status == "active" else "resume",
                                        expression=old.metadata["expression"], challenger=challenger.rule_id))
        self._collect()
        self.history.append(fact)
        if ticket is not None:
            self._issue_screened(ticket, "issued")
        self.regional_plan = None
        cfg = self.proposal_config
        if (cfg is not None and cfg.regional and self.clock % self.interval == 0
                and self.clock // self.interval % cfg.review_every != 0):
            self.regional_plan = find_region(self)
        return promoted

    def available_slots(self, *, properties=False):
        reserved = int(self.quick_screen is not None and bool(self.quick_screen.batch))
        if not self.property_slots:
            return 0 if properties else self.capacity - len(self.expressions) - reserved
        rules = self.library.macro_rules()
        if properties:
            return self.property_slots - sum("property" in r.metadata and r.status in ("active", "candidate")
                                             for r in rules)
        return self.capacity - self.property_slots - reserved - sum("property" not in r.metadata for r in rules)

    def replaceable_property(self):
        """One alternate may lend its slot. Never suspend the best prediction."""
        rules = self.library.macro_rules()
        if any("paused_by" in r.metadata or (r.status == "active" and r.metadata.get("resuming"))
               for r in rules):
            return None
        choices = [r for r in rules if r.status == "active" and "property" in r.metadata]
        if len(choices) >= 2:
            return sorted(choices, key=self._rank, reverse=True)[-1]
        return None

    def search_opportunity(self):
        return (len(self.history) == self.window and self.clock % self.interval == 0
                and any(d.needed and d.error > 1e-15 for d in self._demands())
                and self.available_slots() > 0)

    def defer_proposals(self):
        return self.proposal_config is not None and self.proposal_config.assess(self) == "defer"

    def discovery_due(self):
        """Check eligibility without spending a proposal slot or advancing time."""
        return self.search_opportunity() and not self.defer_proposals()

    def _discover(self, shared=None, *, bonus=0):
        if not self.search_opportunity():
            return
        if self.defer_proposals():
            self.proposal_stats["deferred"] += 1
            return
        if self.regional_plan is not None and self.proposal_config.assess(self) == "regional":
            self.proposal_stats["regional"] += 1
            if covered(self, self.regional_plan):
                self.proposal_stats["regional_covered"] += 1
                return
            if self._regional_trial():
                return
            self.proposal_stats["regional_fallback"] += 1
        self.proposal_stats["searched"] += 1
        if bonus:
            self.proposal_stats["last_bonus"] = self.clock
            self.proposal_stats["bonus_slots"] += bonus
            self._search(shared, bonus=bonus)
        else:
            self._search(shared)

    def _collect(self):
        """Recycle retired rules only after their last live dependent is gone."""
        for key, expiry in tuple(self._dormant.items()):
            if self.clock > expiry:
                del self._dormant[key]
        while len(self._dormant) > min(self.width, self.capacity - 1):
            del self._dormant[next(iter(self._dormant))]
        # Parents are always registered after their dependencies. Release
        # parents first, including across numeric ID boundaries (9 -> 10).
        for rule in reversed(tuple(self.proposer.proposals)):
            if (rule.status != "retired" or "paused_by" in rule.metadata
                    or (rule.rule_id, rule.version) in self._dormant):
                continue
            self._discard(rule)
        # Leave room for a new trial even in a small library.
        if self.available_slots() <= 0:
            for key in tuple(self._dormant):
                rule = self.library.get_rule(*key)
                if "property" not in rule.metadata and self._discard(rule):
                    del self._dormant[key]
                    break

    def _discard(self, rule):
        if not self.library.discard_retired(rule):
            return False
        self.recent.pop(rule.rule_id, None)
        self.increment.pop(rule.rule_id, None)
        self.branch_gains.pop(rule.rule_id, None)
        self.proposer.proposals.remove(rule)
        expr = self.expressions.pop(rule.rule_id)
        if "verified_step" not in rule.metadata and not rule.metadata.get("screen_returned"):
            self.seen.append((self.clock + 2 * self.window, expr))
        return True

    def active(self):
        return [r.metadata["expression"] for r in self.library.macro_rules()
                if r.status == "active"]
