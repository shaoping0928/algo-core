"""Online, target-directed search over scalar nodes and focused memory.

One learner owns one target coordinate. Only a settled forecast can trigger
a search. Discovery scores allocate trials, never outcome credit. A frozen
call reads the winning active rule without changing history or evidence.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import partial
from itertools import product
from math import fsum, hypot, isfinite
from numbers import Real
import json
import operator

from .edges import EdgeBank
from .macro_rules import (AtomicRule, MacroRule, MacroRuleProposer, RuleLibrary,
                          RuleSlot, RuleStep, StepResult)
from .rule_selection import modulated_residuals, propose_selection
from .transition_adapters import RuleTransition
from .transition_kernel import TransitionKernel, TransitionState
from .transition_runtime import TransitionSession


def _number(x):
    return isinstance(x, Real) and not isinstance(x, bool)


def _loss(value, target):
    if _number(target) and _number(value):
        # Overflow produces infinity, which the factual preflight rejects
        # and the speculative search can discard without losing a fact.
        delta = float(value) - float(target)
        return delta * delta
    return float(type(value) is not type(target) or value != target)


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


_BINARY = {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
           "xor": operator.xor, "and": operator.and_, "or": operator.or_}
_CONTEXT = {"le": ("a", "b"), "eq": ("a", "b"), "select": ("a", "b", "c")}


def _apply(op, args, links):
    if None in args:
        return None
    if op == "read":
        return links.get(args[0])
    if op == "copy":
        return args[0]
    if op == "select":
        if not isinstance(args[0], bool):
            return None
        return args[1] if args[0] else args[2]
    if op == "le":
        return bool(args[0] <= args[1]) if all(map(_number, args)) else None
    if op == "eq":
        return type(args[0]) is type(args[1]) and args[0] == args[1]
    if op in ("xor", "and", "or"):
        if not all(isinstance(x, bool) for x in args):
            return None
    elif not all(_number(x) for x in args):
        return None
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


@dataclass(frozen=True)
class _TrialScore:
    rule: MacroRule
    episode: int
    resolved: bool
    gain: float
    increment: float
    margins: tuple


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
    if right == 0:
        return None if target == 0 else set()
    return {target / right}


class ResidualRuleSearch:
    """Bounded forward expansion and inverse matching, independent of task names."""

    def __init__(self, *, target="next", window=32, width=32, trials=4,
                 confirmations=6, interval=16, capacity=24, memory_hops=4, loss=_loss,
                 context_selection=False):
        if any(type(n) is not int or n < 1 for n in
               (window, width, trials, confirmations, interval, capacity, memory_hops)):
            raise ValueError("positive search budgets required")
        self.target, self.window, self.width = target, window, width
        self.trials, self.interval, self.capacity = trials, interval, capacity
        if memory_hops > 8:
            raise ValueError("memory_hops exceeds the macro step budget")
        self.memory_hops = memory_hops
        self.loss = loss
        self.context_selection = context_selection
        self.branch_gains = {}
        self.history = deque(maxlen=window)
        self.events = deque(maxlen=256)
        self.session = TransitionSession(kernel=TransitionKernel(
            max_episodes=max(512, capacity), max_feedback=max(512, capacity)))
        operators = ("copy", "read", *_BINARY, *(_CONTEXT if context_selection else ()))
        self.library = RuleLibrary(min_confirmations=confirmations, max_rules=capacity+len(operators)+1)
        for name in operators:
            self.library.register_atomic(AtomicRule(name, _arguments(name), ("out",), partial(_step, name)))
        self.library.register_atomic(AtomicRule("pair", ("a", "b"), ("out",), joint_key))
        self.proposer = MacroRuleProposer(self.library, max_proposals=capacity)
        self.binding = None
        self.pending = None
        self.clock = 0
        self._interaction_round = 0
        self.serial = 0
        self.expressions = {}
        self.seen = deque(maxlen=capacity * 2)
        self.recent = defaultdict(partial(deque, maxlen=window))
        self.increment = defaultdict(partial(deque, maxlen=2 * window))
        self.feedback_count = 0

    def bind_associations(self, bank, node_ids, target_node):
        """Read-only graph hints, never a source of confirmation credit."""
        ids = tuple(node_ids)
        if (not isinstance(bank, EdgeBank) or not ids
                or not all(type(i) is int for i in (*ids, target_node))
                or len(set(ids)) != len(ids)):
            raise ValueError("expected distinct input node ids and an EdgeBank")
        if self.history or self.pending:
            raise RuntimeError("bind a stable schema before training")
        self.binding = bank, ids, target_node

    def _related(self):
        if self.binding is None:
            return {}
        bank, ids, target = self.binding
        links = defaultdict(list)
        for edge in bank.edges_of(kind="association"):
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
        return {f"x{i}": scores.get(n, 0.) for i, n in enumerate(ids)}

    def _compile(self, expr, *, output_kind="value"):
        """Compile the meeting path. Reuse a promoted subexpression as one step."""
        steps, slots, cache = [], {}, {}
        known = {self.expressions[r.rule_id]: r for r in self.library.macro_rules()
                 if r.status == "active"}

        def emit(term):
            if isinstance(term, float):
                term = "#" + term.hex()
            if isinstance(term, str):
                slots[term] = RuleSlot(term)
                return term
            if term in cache:
                return cache[term]
            if term in known:
                child = known[term]
                for slot in child.slots:
                    slots[slot.name] = slot
                operation = child.rule_id
                inputs = {slot.name: slot.name for slot in child.slots}
                output = child.outputs[0]
            else:
                operation, *args = term
                inputs = {key: emit(arg) for key, arg in zip(_arguments(operation), args)}
                output = "out"
            name = f"_v{len(steps)}"
            steps.append(RuleStep(name, operation, inputs, {output: name}))
            cache[term] = name
            return name

        final = emit(expr)
        self.serial += 1
        rule = MacroRule(f"learned_{self.serial}", tuple(slots.values()), tuple(steps),
                         (final,), metadata={"expression": _show(expr), "born": self.clock},
                         output_kinds=(output_kind,))
        return self.proposer.propose(rule)

    def _search(self):
        # Expire rejections by factual time, even when no other expressions
        # have appeared. A missing branch in one cohort can reappear later.
        while self.seen and self.seen[0][0] <= self.clock:
            self.seen.popleft()
        cooling = {expr for _, expr in self.seen}
        rows = list(self.history)
        target = [r.actual for r in rows]
        baseline = [self.loss(r.baseline, r.actual) for r in rows]
        inputs = {key: [r.inputs[key] for r in rows] for key in rows[0].inputs}
        available = inputs.copy()
        for r in self.library.macro_rules():
            if r.status == "active":
                expr = self.expressions[r.rule_id]
                available[expr] = [self._evaluate(expr, f) for f in rows]
        # Pruning operands must never lower the admission threshold. A
        # missing forecast contributes zero improvement on that fact.
        active_gains = {
            key: sum(b - self.loss(v, y) for b, v, y in zip(baseline, values, target)
                     if v is not None) / len(rows)
            for key, values in available.items() if isinstance(key, tuple)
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
        keys = ranked[:self.width]
        if active_gains and not any(k in active_gains for k in keys):
            # Preserve one verified operand even when all raw inputs have
            # graph support. Replace its own copy before losing a new input.
            parent = max(active_gains, key=active_gains.get)
            slot = keys.index(parent[1]) if parent[0] == "copy" and parent[1] in keys else -1
            keys[slot] = parent
        columns = {k: available[k] for k in keys}
        ops = ["copy"]
        if any(r.links for r in rows):
            ops.append("read")
        if all(_number(v) for v in target):
            ops.extend(("sub", "add", "mul"))
        if all(isinstance(v, bool) for v in target):
            ops.extend(("xor", "and", "or"))

        # Propagate a numeric residual through an existing concept. Fit
        # only on past observations; parameters become pinned input slots.
        fitted = []
        if "add" in ops:
            numeric = {key: values for key, values in inputs.items() if all(map(_number, values))}
            # Fit on bounded, independent parent/input pools. Even a single
            # frontier slot can then refine an active parent using a raw input.
            parents = [k for k in sorted(active_gains, key=active_gains.get, reverse=True)
                       if all(map(_number, available[k]))][:self.width]
            regressors = [key for key in ranked if key in numeric][:self.width]
            for parent in parents:
                residual = [t - est for t, est in zip(target, available[parent])]
                if self.context_selection:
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
            if self.context_selection and parents and numeric:
                self._interaction_round += 1

        # Each demand is a vector of possible predecessors, one per fact.
        demands = []
        for op in ops:
            for rhs in (columns if op in _BINARY else (None,)):
                right = columns[rhs] if rhs is not None else [None] * len(rows)
                needs = [_required(op, y, b, f.links) for y, b, f in zip(target, right, rows)]
                if any(needs):
                    demands.append((op, rhs, needs))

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
            ev = self.library.evidence_for(rule.rule_id)
            if ev.tries:
                evidence[self.expressions[rule.rule_id][0]].append(ev.mean_gain)
        def consider(expr):
            if _show(expr).count("read(") > self.memory_hops:
                return
            if expr in best or expr in cooling or expr in self.expressions.values():
                return
            if _show(expr).count("(") > 8:
                return
            predicted = [self._evaluate(expr, row) for row in rows]
            gain = measure(expr, predicted)
            if gain > 0:
                best[expr] = gain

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
                expr = (op, lhs) if rhs is None else (op, lhs, rhs)
                consider(lhs if op == "copy" and isinstance(lhs, tuple) else expr)

        if self.context_selection:
            route = propose_selection(
                columns, alternatives, width=self.width,
                minimum=max(2, self.library.min_confirmations // 2),
                incumbent=sum(b - r.error for b, r in zip(baseline, rows)))
            if route is not None:
                consider(route)

        def rank(expr):
            prior = evidence[expr[0]]
            return (-best[expr], -sum(prior) / (1 + len(prior)), len(_show(expr)), _show(expr))

        # Screen against current knowledge on identical prefixes. Do not
        # spend multiple trials on empirically identical paths.
        def signature(expr):
            return tuple(round(v, 12) if _number(v) else v
                         for v in (self._evaluate(expr, f) for f in rows))

        signatures = {signature(expr) for expr in self.expressions.values()}
        count = 0
        for expr in sorted(best, key=rank):
            sig = signature(expr)
            if sig in signatures or best[expr] <= best_active + 1e-15:
                continue
            signatures.add(sig)
            if count == self.trials:
                break
            count += 1
            if len(self.expressions) >= self.capacity:
                break
            rule = self._compile(expr)
            self.expressions[rule.rule_id] = expr
            self.events.append(dict(step=self.clock, action="propose", target=self.target,
                                    expression=_show(expr), discovery_gain=best[expr]))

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
        gains = self.recent.get(rule.rule_id)
        return sum(gains) / len(gains) if gains else 0.

    def ranked_expressions(self):
        """Read-only order for the numeric batch evaluator, ties by library order."""
        live = (r for r in self.library.macro_rules() if r.status == "active")
        for rule in sorted(live, key=self._score, reverse=True):
            if self._score(rule) <= 0:
                break
            yield self.expressions[rule.rule_id]

    def predict(self, inputs, baseline, *, memory=None, learn=False, trace=None):
        if learn and self.pending is not None:
            raise RuntimeError("settle the previous forecast first")
        inputs = {f"x{i}": x for i, x in enumerate(inputs)}
        if not inputs or (self.history and inputs.keys() != self.history[0].inputs.keys()):
            raise ValueError("one stable input schema per target")
        if self.binding is not None and len(inputs) != len(self.binding[1]):
            raise ValueError("node binding does not match inputs")
        links = _links(memory)
        trials = []
        prediction, winner, best = baseline, None, 0.
        for rule in self.library.macro_rules():
            if rule.status != "active" and not (learn and rule.status == "candidate"):
                continue
            values = inputs.copy()
            for slot in rule.slots:
                if slot.name.startswith("#"):
                    values[slot.name] = float.fromhex(slot.name[1:])
                elif slot.name.startswith("$"):
                    values[slot.name] = json.loads(slot.name[1:])
                elif slot.name == "baseline":
                    values[slot.name] = baseline
            state = TransitionState(values=values, context=links)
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
                trials.append((rule, episode, value, branches))
            if rule.status == "active" and value is not None:
                score = self._score(rule)
                if score > best:
                    prediction, winner, best = value, rule.rule_id, score
        if learn:
            self.pending = inputs, baseline, links, prediction, winner, trials
        if trace is not None:
            trace.update(winner=winner, expression=_show(self.expressions[winner]) if winner else None)
        return prediction

    def settle(self, actual):
        fact, scores = self._prepare_settlement(actual)
        self._commit_settlement(fact, scores)
        self._discover()
        return fact.error

    def _prepare_settlement(self, actual):
        """Run every loss callback before writing any evidence or advancing time."""
        if self.pending is None:
            raise RuntimeError("a factual prediction is required")
        inputs, baseline, links, prediction, _, trials = self.pending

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
        scores = []
        for rule, episode, value, branches in trials:
            loss = checked_loss(value) if value is not None else base_loss
            gain, increment = base_loss - loss, residual - loss
            margins = tuple(checked_loss(other) - loss if value is not None and other is not None
                            else 0. for other in branches)
            evidence = self.library.evidence_for(rule.rule_id)
            if not all(map(isfinite, (gain, increment, *margins, evidence.gain_square_sum + gain * gain))):
                raise ValueError("non-finite loss difference or accumulated evidence")
            scores.append(_TrialScore(rule, episode, value is not None, gain, increment, margins))
        return _Fact(inputs, baseline, links, actual, residual), scores

    def _commit_settlement(self, fact, scores):
        _, _, _, _, winner, _ = self.pending
        self.pending = None
        self.clock += 1
        # Compare challengers on the same facts as the incumbent. Wait for
        # two disjoint blocks so a single lucky run cannot promote a rule.
        promotions = []
        for score in scores:
            rule, gain = score.rule, score.gain
            self.session.kernel.observe_feedback(score.episode, gain, metadata={
                "selected": rule.rule_id == winner, "resolved": score.resolved})
            before = rule.status
            self.feedback_count += 1
            ev = self.library.evidence_for(rule.rule_id)
            ev.observe(gain)
            self.recent[rule.rule_id].append(gain)
            if before == "candidate":
                paired = self.increment[rule.rule_id]
                paired.append((score.increment, gain))
                if score.margins:
                    # Both arms must beat using the other arm everywhere.
                    # Never grant branch evidence on an unresolved lookup.
                    margins = self.branch_gains.setdefault(rule.rule_id, [[], []])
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
                    standard_error = hypot(*(d - delta for d in increments)) / len(increments)
                    comparisons = self.branch_gains.pop(rule.rule_id, ())
                    supported = all(min(sum(s[:self.window]), sum(s[self.window:])) > 0
                                    and sum(x > 0 for x in s) >= self.library.min_confirmations
                                    for s in comparisons)
                    if (supported and improves
                            and ev.hits - ev.misses >= self.library.min_confirmations
                            and delta > 3 * standard_error):
                        promotions.append((delta, rule))
                    else:
                        self.library.retire(rule.rule_id)
            elif sum(self.recent[rule.rule_id]) < 0:
                self.library.retire(rule.rule_id)
            if rule.status != before:
                self.events.append(dict(step=self.clock, action=rule.status, target=self.target,
                                        expression=rule.metadata["expression"], gain=ev.mean_gain))
        if promotions:
            # A single slot per target and cohort limits redundant variants.
            _, chosen = max(promotions, key=lambda item: item[0])
            for delta, rule in promotions:
                rule.status = "active" if rule is chosen else "retired"
                self.events.append(dict(step=self.clock, action=rule.status,
                                        target=self.target, expression=rule.metadata["expression"],
                                        paired_gain=delta))
        self._collect()
        self.history.append(fact)

    def discovery_due(self):
        """Check eligibility without spending a proposal slot or advancing time."""
        return (len(self.history) == self.window and self.clock % self.interval == 0
                and any(row.error > 1e-15 for row in self.history)
                and len(self.expressions) < self.capacity)

    def _discover(self):
        # Discovery happens strictly after scoring all outstanding trials.
        if self.discovery_due():
            self._search()

    def _collect(self):
        """Recycle retired rules only after their last live dependent is gone."""
        for rule in reversed(self.library.macro_rules()):
            if rule.status != "retired":
                continue
            if not self.library.discard_retired(rule):
                continue
            self.recent.pop(rule.rule_id, None)
            self.increment.pop(rule.rule_id, None)
            self.branch_gains.pop(rule.rule_id, None)
            self.proposer.proposals.remove(rule)
            self.seen.append((self.clock + 2 * self.window, self.expressions.pop(rule.rule_id)))

    def active(self):
        return [r.metadata["expression"] for r in self.library.macro_rules()
                if r.status == "active"]
