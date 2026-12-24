"""Let confirmed experience change both the available operations and their use.

A host supplies observable values, an optional callable initial strategy and/or
legal replies. No task-specific observation layout or fitted rule is required.
Only the bootstrap estimates and factual accounting run unconditionally.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real
from random import Random
from statistics import fmean

from .decision_runtime import DecisionRuntime, RuntimeRun, _Staged, _bound
from .internal_decision import InternalAction
from .runtime_induction import MIN_FACTS, evaluate, induce
from .sequential_decision import DecisionOption, DecisionStep, DecisionTrace, SequentialDecisionPolicy
from .transition_kernel import TransitionOperator, TransitionState, validate_transition
from .transition_runtime import TransitionSession


def _address(value):
    # Durable choice keys must survive both a checkpoint and a JSON receipt.
    return (value is None or type(value) in (str, int, bool)
            or (type(value) is float and isfinite(value))
            or (type(value) is tuple and all(map(_address, value))))


@dataclass(frozen=True)
class RuntimeBinding:
    """A request-local operation and its stable argument addresses.

    The operator supplies the implementation, including any bound arguments.
    Only its ID, version and immutable address enter the decision history.
    """

    operation: TransitionOperator
    objects: tuple = ()
    initial: bool = False

    def __post_init__(self):
        validate_transition(self.operation)
        if type(self.objects) is not tuple or not _address(self.objects):
            raise ValueError("expected stable scalar or tuple addresses in objects")
        if type(self.initial) is not bool:
            raise ValueError("initial must be a boolean")


def _values(mapping):
    return {k: v if type(v) in (int, float, bool) else float(v)
            for k, v in mapping.items() if isinstance(v, Real) and isfinite(v)}


def _key(kind, objects, previous):
    # Stopping with a computed answer and stopping on entry have different
    # meanings. A choice of object is an actual binding, not a numeric feature.
    if kind == "learn" and objects[0] == "policy":
        # Treat studies of studies as the same kind of experience. Never
        # build a recursively growing address from its own past address.
        target = objects[1]
        if target[0] in ("learn", "stop"):
            objects = ("policy", target[0])
    if kind == "stop" and previous and previous[0] == "learn":
        previous = ("learn", previous[1][:1])
    return kind, objects, previous if kind == "stop" else None


class _BindingPolicy(SequentialDecisionPolicy):
    """Use factual returns for bound choices. Optional rules refine their means."""

    def __init__(self, kinds, **kwargs):
        super().__init__(("runtime.last", "runtime.success"), kinds, **kwargs)
        self.history = ()
        self.conditions = {}
        self.staged_bank = None

    def samples(self):
        groups = defaultdict(list)
        for key, nodes, value, _ in self.history:
            groups[key].append((nodes, value))
        return groups

    def decide(self, available, previous, nodes, groups, conditions, remaining, rng,
               *, initial=()):
        numeric = {k: float(v) for k, v in nodes.items()}
        options = []
        forecasts = {}
        by_binding = defaultdict(list)
        for (binding, term), gains in conditions.items():
            by_binding[binding].append((term, gains))
        for kind, objects in available:
            key = _key(kind, objects, previous)
            samples = groups.get(key, ())
            estimate = rule = None
            if samples:
                recent = [y for _, y in samples[-self.window:]]
                baseline = estimate = fmean(recent)
                best = 0.
                candidates = []
                for term, gains in by_binding[key]:
                    predicted = evaluate(term, numeric)
                    if predicted is not None:
                        candidates.append((term, baseline, float(predicted)))
                        score = sum(gains)
                        if score > best:
                            estimate, rule, best = float(predicted), term, score
                forecasts[key] = tuple(candidates)
            options.append(DecisionOption(kind, objects, estimate, len(samples), rule))
        options = tuple(options)
        known = [o for o in options if o.value is not None]
        unseen = [o for o in options if o.value is None]
        if len(options) == 1:
            choice, reason = options[0], "budget" if not remaining else "exhausted"
        elif rng is not None and self.count and rng.random() < self.exploration:
            choice = rng.choice(unseen or options)
            reason = "trial" if unseen else "explore"
        elif not known:
            choice = next((o for o in options if o.kind == "plan"), None)
            if choice is None:
                choice = next((o for o in options if o.kind == "call" and o.objects in initial),
                              options[0])
            reason = "initial"
        else:
            choice, reason = max(known, key=lambda o: o.value), "greedy"
        selected = _key(choice.kind, choice.objects, previous)
        return choice, reason, options, forecasts.get(selected, ())

    def cancel(self, trace):
        super().cancel(trace)
        self.staged_bank = None

    def settle(self, trace, utility):
        self._check(trace)
        if not isfinite(utility) or not isfinite(utility - trace.cost):
            raise ValueError("expected finite feedback")
        bank = self.staged_bank
        _, rows = self._transitions(trace, utility, bank=bank)
        additions = []
        previous = None
        for step, row in zip(trace.steps, rows):
            action = step.action
            row.state.info["binding"] = action.objects
            # The terminal signal is recorded once. Estimate a return only
            # for choices that were actually made, including the remaining cost.
            if len(step.options) > 1:
                value = utility - (step.remaining - trace.steps[-1].remaining) * self.cost
                key = _key(action.kind, action.objects, previous)
                additions.append((key, bank.input_values(row.state), value, (self.count, row.step)))
            previous = action.kind, action.objects
        self.history = (*self.history, *additions)[-self.capacity:]
        self.bank, self.staged_bank = bank, None
        self.count += 1
        self.pending = None
        return rows


@dataclass
class _AdaptiveStage(_Staged):
    bank: object
    expressions: tuple
    conditions: dict
    forecasts: list
    studies: dict


class AdaptiveRuntime(DecisionRuntime):
    """A decision stream whose learning operations can change its own policy.

    Use a fresh instance per stream. Only a scalar observation is treated as an
    output example. Host signals score the chosen action, never label any other
    action. A frozen request can use existing rules and the initial strategy.
    """

    autonomous = True
    feedback = True
    output = "output"
    routines = None
    readings = ()

    def __init__(self, operations=(), *, budget=3, cost=.05, seed=0,
                 exploration=.15, capacity=256, retain=(), window=32):
        if type(budget) is not int or budget < 1 or not isfinite(budget * cost):
            raise ValueError("expected a positive, finite work budget")
        self.budget = budget
        self.retain = frozenset(retain)
        if (isinstance(retain, str) or self.retain.intersection(("runtime.feedback", "actions"))
                or any(not isinstance(k, str) or not k for k in self.retain)):
            raise ValueError("invalid retained artifact names")
        builtins = ("plan", "emit", "learn", "apply")
        self.operations = {}
        for op in operations:
            name = validate_transition(op).transition_id
            if name in (*builtins, "call", "stop") or name in self.operations:
                raise ValueError("reserved or duplicate operation")
            self.operations[name] = op
        self.policy = _BindingPolicy((*builtins, *self.operations, "call"), cost=cost, seed=seed,
                                     exploration=exploration, capacity=capacity, window=window)
        self.pending = self._staged = self._previous = None
        self._memory = {}
        self._facts = self.expressions = ()
        self._origins = {}

    @property
    def conditions(self):
        return self.policy.conditions

    def forget_policy(self):
        """Ablate decision experience without deleting learned computations."""
        if self.pending is not None:
            raise RuntimeError("pending decision")
        self.policy.history = ()
        self.policy.conditions = {}

    def forget_expressions(self):
        if self.pending is not None:
            raise RuntimeError("pending decision")
        self.expressions = ()

    def _observe(self, current, remaining, last, success, expressions):
        values = _values(current.values)
        if self._previous is not None:
            values["runtime.feedback.utility"] = self._previous.utility
            values["runtime.feedback.cost"] = self._previous.cost
        values.update({"runtime.remaining": remaining, "runtime.last": last,
                       "runtime.success": success, "runtime.rules": len(expressions)})
        return values

    def _calls(self, provider, current):
        calls = {}
        for binding in provider(deepcopy(current)):
            if not isinstance(binding, RuntimeBinding):
                raise TypeError("bindings must yield RuntimeBinding instances")
            spec = binding.operation.spec
            address = (spec.transition_id, spec.version, *binding.objects)
            if spec.transition_id in self.policy.actions or address in calls:
                raise ValueError("reserved or duplicate dynamic operation address")
            calls[address] = binding
        return {a: b for a, b in calls.items() if _bound(b.operation, current)}

    def issue(self, state, *, learn=True, plan=None, bindings=None):
        """Rebind request-local operations on a snapshot before each paid choice.

        A provider may offer multiple addresses for one operation. Marking an
        address initial only breaks cold-start ties after an available plan.
        """
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous request")
        if not isinstance(state, TransitionState) or (plan is not None and not callable(plan)):
            raise TypeError("expected a transition state and optional callable plan")
        if bindings is not None:
            if not callable(bindings):
                raise TypeError("expected a callable binding provider")
            if "call" not in self.policy.actions or "call" in self.operations:
                raise ValueError("this checkpoint has no dynamic operation slot")
        if (any(k.startswith("runtime.") for k in (*state.values, *state.artifacts))
                or self._memory.keys() & (state.artifacts.keys() | state.values.keys())):
            raise ValueError("input shadows a runtime node or retained artifact")
        replies = tuple(state.artifacts.get("actions", ()))
        if any(type(v) is not int for v in replies) or len(set(replies)) != len(replies):
            raise ValueError("expected distinct integer actions")
        if not replies and self.output not in state.values and plan is None and bindings is None:
            raise ValueError("provide an output, legal actions or initial strategy")
        extra = dict(self._memory)
        if self._previous is not None:
            extra["runtime.feedback"] = self._previous
        current = deepcopy(state.with_artifacts(extra))
        policy = self.policy
        bank = policy.bank
        groups = policy.samples()
        # Every binding with a factual history is itself a research target.
        # A study costs one call to the same inducer, whatever its target.
        studies = {("policy", key): rows for key, rows in groups.items()} if learn else {}
        if learn and self._facts:
            studies["output",] = [(nodes, target) for nodes, target, _ in self._facts]
        expressions, conditions = self.expressions, dict(self.conditions)
        rng = Random(policy.seed + policy.count) if learn else None
        remaining, last, success = self.budget, 0, -1
        previous = None
        steps, outputs, used, forecasts = [], [current.values.get(self.output)], set(), []
        studies_run = {}
        session = TransitionSession()
        while True:
            nodes = self._observe(current, remaining, last, success, expressions)
            missing = sorted(nodes.keys() - bank.input_ids.keys())
            if missing:
                if bank is policy.bank:
                    bank = deepcopy(bank)
                bank.register_internal_inputs(missing)
            inputs = tuple((bank.input_ids[k], float(v)) for k, v in nodes.items())
            available, calls = [], {}
            answered = self.output in current.values
            if answered:
                available.append(("stop", ()))
            if previous is None or previous[0] != "emit":
                available.extend(("emit", (v,)) for v in replies)
                if remaining:
                    if plan is not None:
                        available.append(("plan", ()))
                    available.extend((k, (op.spec.version,)) for k, op in self.operations.items()
                                     if _bound(op, current))
                    available.extend(("learn", target) for target, rows in studies.items()
                                     if min(len(rows), policy.window) >= MIN_FACTS)
                    available.extend(("apply", (term,)) for term in expressions)
                    if bindings is not None:
                        calls = self._calls(bindings, current)
                        available.extend(("call", address) for address in calls)
            available = [a for a in available if a not in used]
            if not answered and not replies and remaining == 1:
                available = [a for a in available if a[0] == "plan" or (
                    a[0] == "call" and a[1] in calls
                    and self.output in calls[a[1]].operation.spec.outputs)]
            if not available:
                raise ValueError("no legal reply")
            choice, reason, options, predictions = policy.decide(
                available, previous, nodes, groups, conditions, remaining, rng,
                initial={address for address, b in calls.items() if b.initial})
            kind, objects = choice.kind, choice.objects
            if len(options) > 1 and predictions:
                forecasts.append((_key(kind, objects, previous), remaining, predictions))
            action = InternalAction(kind, objects, (float(last), float(success)))
            if kind == "stop":
                steps.append(DecisionStep(action, remaining, options, reason, (), inputs))
                break

            ok, result, source = True, "ok", ()
            if kind == "emit":
                current = current.with_values({self.output: objects[0]})
            elif kind == "plan":
                current = current.with_values({self.output: plan()})
            elif kind == "learn":
                term = induce(studies[objects][-policy.window:])
                studies_run[len(steps)] = term
                if objects[0] == "output":
                    ok = term is not None and term not in expressions
                    if ok:
                        expressions = (*expressions, term)[-policy.capacity:]
                else:
                    key = objects[1]
                    ok = term is not None and (key, term) not in conditions
                    if ok:
                        conditions[key, term] = ()
                        if len(conditions) > policy.capacity:
                            del conditions[next(iter(conditions))]
                result = "updated" if ok else "unchanged"
            elif kind == "apply":
                prediction = evaluate(objects[0], nodes)
                ok = prediction is not None and (not replies or (
                    type(prediction) is not bool and prediction in replies))
                if ok:
                    if replies:
                        prediction = replies[replies.index(prediction)]
                    current = current.with_values({self.output: prediction})
                else:
                    result = "unbound"
            else:
                operation = (calls[objects].operation if kind == "call" and objects in calls
                             else self.operations[kind])
                source = ((operation.spec.transition_id, operation.spec.version),)
                outcome = session.run(operation, deepcopy(current), advance=False)
                ok, result = outcome.success, outcome.reason
                if ok:
                    current = outcome.state
                    if answered and self.output not in current.values:
                        raise ValueError("operation lost the available output")
            steps.append(DecisionStep(action, remaining, options, reason, (ok, result, source), inputs))
            outputs.append(current.values.get(self.output))
            previous = kind, objects
            used.add(previous)
            remaining -= int(kind != "emit")
            last, success = policy.actions.index(kind), int(ok)
        trace = DecisionTrace(policy.count, tuple(steps), (self.budget - remaining) * policy.cost)
        run = RuntimeRun(current, current.values[self.output], trace)
        if learn:
            saved = {k: current.artifacts[k] for k in self.retain if k in current.artifacts}
            self._staged = _AdaptiveStage(deepcopy(state.values), deepcopy(outputs), deepcopy(saved),
                                           (), (), bank, expressions, conditions, forecasts, studies_run)
            self.pending = run
            policy.pending, policy.staged_bank = trace, bank
        return run

    def _records(self, batch, trace, utility):
        for receipt in super()._records(batch, trace, utility):
            if receipt.kind != "learn":
                yield receipt
                continue
            target = trace.steps[receipt.ref.index].action.objects
            if target[0] == "output":
                addresses = [(n, None) for _, _, n in self._facts]
            else:
                addresses = [addr for key, _, _, addr in self.policy.history if key == target[1]]
            addresses = addresses[-self.policy.window:]
            parents, reads = list(receipt.parents), set(receipt.reads)
            for n, step in addresses:
                fact = self._origins.get(n)
                if fact and fact.stream == batch.fact.stream and fact.index < batch.fact.index:
                    reads.add((fact.index, fact.index + 1))
                    if step is not None:
                        parents.append(fact.op("runtime", step))
            details = dict(receipt.details, samples=len(addresses),
                           candidate=self._staged.studies[receipt.ref.index])
            yield replace(receipt, parents=tuple(parents), reads=tuple(sorted(reads)), details=details)

    def settle(self, run, utility, *, observation=None, provenance=None, **kwargs):
        self._check(run)
        stage = self._staged
        facts = self._facts
        if type(observation) in (bool, float, int) and isfinite(observation):
            sample = (_values(stage.inputs), observation, self.policy.count)
            facts = (*facts, sample)[-self.policy.capacity:]
        # Compare predictions issued for the chosen binding on the *same*
        # later fact. An untried operation has no outcome. A newly induced
        # model cannot inherit credit from its fit or evict its predecessor.
        conditions = dict(stage.conditions)
        for key, remaining, predictions in stage.forecasts:
            actual = float(utility) - (remaining - run.trace.steps[-1].remaining) * self.policy.cost
            for term, baseline, forecast in predictions:
                pair = key, term
                if pair in self.conditions and pair in conditions:
                    gain = abs(baseline - actual) - abs(forecast - actual)
                    if isfinite(gain):
                        conditions[pair] = (*conditions[pair], gain)[-self.policy.window:]
        rows = super().settle(run, utility, observation=observation, provenance=provenance, **kwargs)
        if provenance is not None:
            self._origins[run.trace.revision] = provenance.fact
            if len(self._origins) > self.policy.capacity:
                del self._origins[next(iter(self._origins))]
        self.expressions, self.policy.conditions = stage.expressions, conditions
        self._facts = facts
        return rows
