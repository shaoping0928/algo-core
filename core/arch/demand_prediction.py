"""Ask for more predictive detail only when it can change a downstream answer.

A field provider is a pure, zero-argument function returning source -> value.
All alternatives refer to the same issue time, action and horizon. Queries are
pure functions of the named fields. None is reserved for an unresolved answer.
"""
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from math import isfinite, prod
from typing import Callable

from .coarse_decision import CoarseDecision, _scalar
from .residual_search import _loss
from .rule_demand import symbol_key
from .sequential_decision import DecisionTrace, SequentialDecisionPolicy


@dataclass(frozen=True)
class OutcomeQuery:
    name: str
    fields: tuple
    evaluate: Callable

    def __post_init__(self):
        if (not self.name or not isinstance(self.fields, tuple) or not self.fields
                or len(set(self.fields)) != len(self.fields) or not callable(self.evaluate)):
            raise ValueError("a query needs a name, distinct fields and a callable")

    def answer(self, *values):
        return _scalar(self.evaluate(*values), label=True)


@dataclass(frozen=True)
class DemandReport:
    answers: dict
    possible: dict
    direct: tuple
    opened: tuple
    refined: tuple
    initial: dict
    influences: dict
    blocked: dict
    trace: DecisionTrace | None = None


@dataclass(frozen=True)
class DemandFeedback:
    actual: dict
    correct: dict
    errors: dict
    changed: dict
    transitions: tuple = ()


@dataclass(frozen=True)
class _Analysis:
    possible: tuple
    sensitive: tuple = ()
    blocked: str | None = None


def _analyze(query, values, limit):
    """Vary exactly one attribute at a time, holding the others fixed."""
    missing = tuple(f for f in query.fields if not values[f])
    if missing:
        return _Analysis((), missing, "missing")
    axes = [values[f] for f in query.fields]
    if prod(map(len, axes)) > limit:
        return _Analysis((), (), "limit")
    results = {}
    by_axis = [{} for _ in axes]
    sensitive = set()
    for indices in product(*(range(len(axis)) for axis in axes)):
        result = query.answer(*(axis[i] for axis, i in zip(axes, indices)))
        label = symbol_key(result)
        results[label] = result
        for i, field in enumerate(query.fields):
            if len(axes[i]) == 1 or field in sensitive:
                continue
            rest = indices[:i] + indices[i+1:]
            if by_axis[i].setdefault(rest, label) != label:
                sensitive.add(field)
    return _Analysis(tuple(results.values()), tuple(f for f in query.fields if f in sensitive))


class DemandPredictor:
    """One decision panel for a stable set of questions, with optional feedback.

    A validated direct answer bypasses field providers entirely. Otherwise
    compare the coarse alternatives. By default only refine fields that
    affect an answer. Setting sequential_cost lets a policy decide whether
    to refine any opened field, even one that currently looks unanimous.
    Unresolved disagreements never force an arbitrary choice.
    """

    policy = None  # Checkpoints predating sequential refinement.

    def __init__(self, queries, *, window=64, min_support=8, max_combinations=256,
                 validation_blocks=2, sequential_cost=None, exploration=.15, seed=0):
        self.queries = tuple(queries)
        if not self.queries or len({q.name for q in self.queries}) != len(self.queries):
            raise ValueError("expected nonempty queries with distinct names")
        if type(max_combinations) is not int or max_combinations < 1:
            raise ValueError("max_combinations must be a positive integer")
        self.max_combinations = max_combinations
        self.fields = tuple(dict.fromkeys(f for q in self.queries for f in q.fields))
        self.decisions = {q.name: CoarseDecision(window=window, min_support=min_support,
                                                validation_blocks=validation_blocks)
                          for q in self.queries}
        self.history = deque(maxlen=window)
        self.pending = None
        if sequential_cost is not None:
            names = [f"field.{i}.choices" for i in range(len(self.fields))]
            names.extend(f"field.{i}.refined" for i in range(len(self.fields)))
            for i, q in enumerate(self.queries):
                names.extend((f"query.{i}.direct", f"query.{i}.answers", f"query.{i}.limit"))
                names.extend(f"query.{i}.sensitive.{j}" for j in range(len(q.fields)))
            kinds = [f"refine.{i}" for i in range(len(self.fields))]
            self.policy = SequentialDecisionPolicy(names, kinds, cost=sequential_cost,
                                                   exploration=exploration, seed=seed, window=window)

    def _priority(self, field, affected):
        # Resolve the most open questions first. Break ties using only past
        # observations where this field actually changed one of those answers.
        flips = trials = 0
        for row in self.history:
            for (level, name, _), changed in row.changed.items():
                if level == "coarse" and name == field:
                    flips += len(affected.intersection(changed))
                    trials += len(affected)
        return len(affected), flips / trials if trials else 0.

    def predict(self, coarse, *, refine=None, context=None, budget=None, learn=False):
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous forecast first")
        refine = {} if refine is None else refine
        if budget is None:
            budget = len(refine)
        if type(budget) is not int or budget < 0:
            raise ValueError("budget must be a non-negative integer")
        if context is not None:
            context = tuple(_scalar(v) for v in context)
        values, issued, analyses = {}, {}, {}
        shortcuts, direct, opened, refined = [], [], [], []

        def read(field, providers, level):
            provider = providers.get(field, {})
            readings = provider() if callable(provider) else provider
            if not isinstance(readings, Mapping):
                raise TypeError("a field provider must return a mapping of source to value")
            choices = {}
            for source, value in readings.items():
                if value is None:
                    continue
                value = _scalar(value)
                issued[level, field, source] = value
                choices[symbol_key(value)] = value
            if choices or field not in values:
                values[field] = tuple(choices.values())
            return tuple(choices.values())

        for q in self.queries:
            result = self.decisions[q.name].predict(context) if context is not None else None
            if result is not None:
                shortcuts.append(q)
                analyses[q.name] = _Analysis((result,))
                continue
            for field in q.fields:
                if field not in values:
                    read(field, coarse, "coarse")
                    opened.append(field)
            analyses[q.name] = _analyze(q, values, self.max_combinations)

        # A shortcut saves no field work if other questions have already
        # acquired all of its inputs. Reuse those forecasts, independently
        # of question order. Retain the shortcut if analysis is unavailable.
        for q in shortcuts:
            if not all(values.get(f) for f in q.fields):
                direct.append(q.name)
            else:
                shared = _analyze(q, values, self.max_combinations)
                if shared.blocked:
                    direct.append(q.name)
                else:
                    analyses[q.name] = shared

        initial = {key: a.possible for key, a in analyses.items()}
        influences = {key: a.sensitive for key, a in analyses.items()}

        def refine_one(field):
            result = read(field, refine, "fine")
            refined.append(field)
            # A finer estimate can fall outside the original alternatives.
            # Re-evaluate even previously unanimous queries sharing this field.
            for q in self.queries:
                if q.name not in direct and field in q.fields:
                    analyses[q.name] = _analyze(q, values, self.max_combinations)
            return result

        def observe():
            readings = [len(values.get(f, ())) for f in self.fields]
            readings.extend(f in refined for f in self.fields)
            for q in self.queries:
                a = analyses[q.name]
                readings.extend((q.name in direct, len(a.possible), a.blocked == "limit"))
                readings.extend(f in a.sensitive for f in q.fields)
            # Keep availability independent of current agreement. The policy
            # can learn to check a consensus or leave a disagreement open.
            bindings = {k: (f,) for k, f in zip(self.policy.kinds, self.fields)
                        if f in values and f in refine and f not in refined}
            return readings, bindings

        trace = None
        if self.policy is not None:
            trace = self.policy.run(observe, lambda action: refine_one(*action.objects),
                                    budget=budget, learn=learn)
        else:
            while len(refined) < budget:
                demand = {}
                for key, analysis in analyses.items():
                    for field in analysis.sensitive:
                        if field in refine and field not in refined:
                            demand.setdefault(field, set()).add(key)
                if not demand:
                    break
                field = (next(iter(demand)) if len(demand) == 1 else
                         max(demand, key=lambda f: self._priority(f, demand[f])))
                refine_one(field)

        possible = {key: a.possible for key, a in analyses.items()}
        answers = {key: opts[0] if len(opts) == 1 else None for key, opts in possible.items()}
        blocked = {key: a.blocked or "disagreement" for key, a in analyses.items()
                   if answers[key] is None}
        if learn:
            self.pending = context, answers.copy(), issued
            if trace is not None:
                self.pending += (trace,)
        return DemandReport(answers, possible, tuple(direct), tuple(opened), tuple(refined),
                            initial, influences, blocked, trace)

    def settle(self, observed, *, utility=None):
        """Score the decisions and the raw forecasts on independent scales.

        For each source also measure whether substituting its prediction for
        just that observed field would change the real downstream answer.
        This attribution is retrospective and never used on the issuing step.
        Sequential refinement defaults to the mean of +1 correct, -1 wrong,
        0 unanswered. The caller may supply measured utility before read costs.
        """
        if self.pending is None:
            raise RuntimeError("no factual prediction to settle")
        context, answers, issued = self.pending[:3]
        if any(f not in observed for f in self.fields):
            raise ValueError("incomplete observed state")
        state = {f: _scalar(observed[f]) for f in self.fields}
        actual, correct, errors, changed = {}, {}, {}, {}
        for q in self.queries:
            result = actual[q.name] = q.answer(*(state[f] for f in q.fields))
            answer = answers[q.name]
            correct[q.name] = None if answer is None else symbol_key(answer) == symbol_key(result)
            if context is not None:
                self.decisions[q.name].validate(context, result)
        for key, value in issued.items():
            _, field, _ = key
            error = _loss(value, state[field])
            if not isfinite(error):
                raise ValueError("non-finite field loss")
            errors[key] = error
            different = []
            for q in self.queries:
                if field not in q.fields:
                    continue
                result = q.answer(*(value if f == field else state[f] for f in q.fields))
                if symbol_key(result) != symbol_key(actual[q.name]):
                    different.append(q.name)
            changed[key] = tuple(different)
        transitions = ()
        if self.policy is not None:
            if utility is None:
                utility = sum(1 if hit else -1 for hit in correct.values()
                              if hit is not None) / len(correct)
            transitions = self.policy.settle(self.pending[3], utility)
        elif utility is not None:
            raise ValueError("utility requires sequential refinement")
        if context is not None:
            for name, result in actual.items():
                self.decisions[name].observe(context, result)
        self.history.append(DemandFeedback(actual.copy(), correct.copy(), errors.copy(), changed.copy()))
        self.pending = None
        return DemandFeedback(actual, correct, errors, changed, transitions)

    def cancel(self):
        if self.policy is not None and self.pending is not None:
            self.policy.cancel(self.pending[3])
        self.pending = None
