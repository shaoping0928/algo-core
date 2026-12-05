"""Discrete transition rules and hierarchical requests.

This module is the first slice of the transition design in
``docs/discrete-rule-transition.md``:

    rule = select(level, state, desired_outcome)
    next_state = rule.effect

A rule is a discrete entity with a condition, an effect, an optional primitive
action, and optional child rules.  ``RuleBank`` stores rules and retrieves the
ones whose condition matches the current state.  ``RuleSelector`` ranks those
candidates by condition match, effect match to the desired outcome, reliability
and cost.  ``RuleExecutor`` expands a composite rule into a lower-level request;
the lower level selects its own rules.  ``RuleLearner`` creates, updates,
splits, composes and prunes rules from real feedback only.

The contract intentionally contains no task vocabulary.  Conditions are
predicates over ``State`` plus a context mapping; effects are target/delta
vectors or terminal flags.  Task adapters decide how to build conditions and
primitive callbacks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import numpy as np

from .types import Signal, State


class RuleCondition(Protocol):
    """A discrete predicate over the current state and context."""

    def matches(self, state: State, context: Mapping[str, Any]) -> bool:
        ...

    def key(self) -> object:
        ...


@dataclass(frozen=True)
class AlwaysCondition:
    """A condition that matches every state; useful as a fallback."""

    def matches(self, state: State, context: Mapping[str, Any]) -> bool:
        return True

    def key(self) -> object:
        return ("always",)


@dataclass(frozen=True)
class VectorCondition:
    """Match a state (or a coordinate subset) inside a radius."""

    center: np.ndarray
    radius: float
    indices: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=float).reshape(-1)
        indices = (
            None if self.indices is None
            else np.asarray(self.indices, dtype=int).reshape(-1)
        )
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "radius", max(float(self.radius), 0.0))

    def matches(self, state: State, context: Mapping[str, Any]) -> bool:
        values = state.as_array()
        if self.indices is not None:
            if self.indices.size:
                if int(self.indices.min()) < 0:
                    return False
                if int(self.indices.max()) >= values.size:
                    return False
            values = values[self.indices]
        if values.size != self.center.size:
            return False
        return float(np.linalg.norm(values - self.center)) <= self.radius

    def key(self) -> object:
        indices = (
            None if self.indices is None else tuple(int(i) for i in self.indices)
        )
        return (
            "vector", indices, tuple(float(v) for v in self.center),
            float(self.radius),
        )


@dataclass(frozen=True)
class ContextCondition:
    """Match one entry of the context mapping (for example a stage id)."""

    name: str
    value: object

    def matches(self, state: State, context: Mapping[str, Any]) -> bool:
        return context.get(self.name) == self.value

    def key(self) -> object:
        return ("context", str(self.name), repr(self.value))


@dataclass(frozen=True)
class RuleEffect:
    """The discrete result of applying a rule.

    ``target`` jumps to an absolute state.  ``delta`` adds a displacement to
    the current state.  ``indices`` restricts target/delta to a coordinate
    subset, which is how a macro effect updates only the macro coordinates and
    a frame effect updates only the frame coordinates.  ``terminal``/``goal``
    describe the transition result.
    """

    target: Optional[np.ndarray] = None
    delta: Optional[np.ndarray] = None
    terminal: bool = False
    goal: bool = False
    duration: int = 1
    indices: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        target = (
            None if self.target is None
            else np.asarray(self.target, dtype=float).reshape(-1)
        )
        delta = (
            None if self.delta is None
            else np.asarray(self.delta, dtype=float).reshape(-1)
        )
        indices = (
            None if self.indices is None
            else np.asarray(self.indices, dtype=int).reshape(-1)
        )
        if target is not None and delta is not None:
            raise ValueError("a rule effect cannot have both target and delta")
        if target is not None and target.size == 0:
            raise ValueError("target effect cannot be empty")
        if delta is not None and delta.size == 0:
            raise ValueError("delta effect cannot be empty")
        if indices is not None:
            if indices.size == 0:
                raise ValueError("effect indices cannot be empty")
            if target is not None and target.size != indices.size:
                raise ValueError(
                    "target size must match effect indices"
                )
            if delta is not None and delta.size != indices.size:
                raise ValueError(
                    "delta size must match effect indices"
                )
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "delta", delta)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "duration", max(int(self.duration), 1))

    def outcome(self, state: State) -> np.ndarray:
        values = state.as_array().copy()
        if self.target is not None:
            if self.indices is None:
                if self.target.size != state.dim:
                    raise ValueError(
                        "target effect dim %d does not match state dim %d"
                        % (self.target.size, state.dim)
                    )
                return self.target.copy()
            if int(self.indices.max()) >= state.dim:
                raise ValueError("effect indices exceed the state dimension")
            values[self.indices] = self.target
            return values
        if self.delta is not None:
            if self.indices is None:
                if self.delta.size != state.dim:
                    raise ValueError(
                        "delta effect dim %d does not match state dim %d"
                        % (self.delta.size, state.dim)
                    )
                return values + self.delta
            if int(self.indices.max()) >= state.dim:
                raise ValueError("effect indices exceed the state dimension")
            values[self.indices] += self.delta
            return values
        return values

    def distance(
        self, state: State, desired: Optional[np.ndarray],
        mask: Optional[np.ndarray] = None,
    ) -> float:
        if desired is None:
            return 0.0
        predicted = self.outcome(state)
        desired = np.asarray(desired, dtype=float).reshape(-1)
        if desired.size == predicted.size:
            difference = predicted - desired
            if mask is not None:
                mask = np.asarray(mask, dtype=bool).reshape(-1)
                if mask.size != difference.size:
                    return float("inf")
                difference = difference[mask]
            return float(np.linalg.norm(difference))
        if self.indices is not None and desired.size == self.indices.size:
            difference = predicted[self.indices] - desired
            if mask is not None:
                mask = np.asarray(mask, dtype=bool).reshape(-1)
                if mask.size == predicted.size:
                    mask = mask[self.indices]
                if mask.size != difference.size:
                    return float("inf")
                difference = difference[mask]
            return float(np.linalg.norm(difference))
        return float("inf")

    def match(
        self, desired: Optional[np.ndarray], state: State,
        scale: float = 1.0, mask: Optional[np.ndarray] = None,
    ) -> float:
        if desired is None:
            return 1.0
        distance = self.distance(state, desired, mask=mask)
        if not np.isfinite(distance):
            return 0.0
        scale = max(float(scale), 1e-9)
        return 1.0 / (1.0 + distance / scale)


def state_distance(
    state: State, target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Distance between an achieved state and a target vector."""
    values = state.as_array()
    target = np.asarray(target, dtype=float).reshape(-1)
    if values.size != target.size:
        return float("inf")
    difference = values - target
    if mask is not None:
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if mask.size != difference.size:
            return float("inf")
        difference = difference[mask]
    return float(np.linalg.norm(difference))


@dataclass
class Rule:
    """One discrete transition rule."""

    level: int
    condition: RuleCondition
    effect: RuleEffect
    action: Optional[int] = None
    children: Tuple[int, ...] = ()
    id: int = -1
    support: int = 0
    successes: float = 0.0
    failures: float = 0.0
    error_sum: float = 0.0
    cost: float = 1.0
    created: int = 0
    last_used: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    requirement: Optional[RuleEffect] = None

    def __post_init__(self) -> None:
        self.level = max(int(self.level), 0)
        self.children = tuple(int(item) for item in self.children)
        self.support = max(int(self.support), 0)
        self.cost = max(float(self.cost), 0.0)

    @property
    def primitive(self) -> bool:
        return not self.children

    @property
    def reliability(self) -> float:
        """Laplace-smoothed success rate."""
        return (float(self.successes) + 1.0) / (float(self.support) + 2.0)

    @property
    def mean_error(self) -> float:
        return float(self.error_sum) / float(max(self.support, 1))


@dataclass
class TransitionRequest:
    """A temporary requirement passed from a higher to a lower level."""

    level: int
    desired: Optional[np.ndarray] = None
    desired_mask: Optional[np.ndarray] = None
    terminal: Optional[bool] = None
    goal: Optional[bool] = None
    context: Dict[str, Any] = field(default_factory=dict)
    deadline: Optional[int] = None
    parent_rule: Optional[int] = None

    def __post_init__(self) -> None:
        self.level = int(self.level)
        if self.desired is not None:
            self.desired = np.asarray(
                self.desired, dtype=float,
            ).reshape(-1)
        if self.desired_mask is not None:
            mask = np.asarray(self.desired_mask, dtype=bool).reshape(-1)
            if self.desired is not None and mask.size != self.desired.size:
                raise ValueError(
                    "desired_mask must match the desired outcome shape"
                )
            self.desired_mask = mask
        if self.deadline is not None:
            self.deadline = max(int(self.deadline), 1)


@dataclass
class RuleSelection:
    rule: Optional[Rule]
    score: float = 0.0
    candidates: Tuple[Tuple[float, Rule], ...] = ()


@dataclass
class RuleOutcome:
    state: State
    signal: Signal = field(default_factory=Signal)
    success: bool = True
    error: float = 0.0
    rule_ids: Tuple[int, ...] = ()
    steps: int = 1
    level: int = 0
    abstained: bool = False
    actions: Tuple[int, ...] = ()
    states: Tuple[State, ...] = ()


class RuleBank:
    """A bounded store of discrete rules indexed by level."""

    def __init__(self, max_rules: int = 10_000):
        self.max_rules = max(int(max_rules), 1)
        self._rules: Dict[int, Rule] = {}
        self._by_level: Dict[int, set] = {}
        self._next_id = 0
        self._clock = 0

    def __len__(self) -> int:
        return len(self._rules)

    def __contains__(self, rule_id: int) -> bool:
        return int(rule_id) in self._rules

    def get(self, rule_id: int) -> Rule:
        rule_id = int(rule_id)
        if rule_id not in self._rules:
            raise KeyError(rule_id)
        return self._rules[rule_id]

    def rules(self, level: Optional[int] = None) -> Tuple[Rule, ...]:
        if level is None:
            items = self._rules.values()
        else:
            ids = self._by_level.get(int(level), set())
            items = (self._rules[item] for item in ids)
        return tuple(sorted(items, key=lambda rule: rule.id))

    def add(self, rule: Rule) -> Rule:
        if rule.id < 0:
            while self._next_id in self._rules:
                self._next_id += 1
            rule.id = self._next_id
            self._next_id += 1
        if rule.id in self._rules:
            raise ValueError("duplicate rule id %s" % rule.id)
        if len(self._rules) >= self.max_rules:
            self._make_room()
        rule.created = self._clock
        self._clock += 1
        self._rules[rule.id] = rule
        self._by_level.setdefault(rule.level, set()).add(rule.id)
        return rule

    def remove(self, rule_id: int) -> bool:
        rule_id = int(rule_id)
        rule = self._rules.pop(rule_id, None)
        if rule is None:
            return False
        level_ids = self._by_level.get(rule.level)
        if level_ids is not None:
            level_ids.discard(rule_id)
            if not level_ids:
                self._by_level.pop(rule.level, None)
        return True

    def _drop_orphan_composites(self) -> int:
        removed = 0
        changed = True
        while changed:
            changed = False
            for rule in list(self._rules.values()):
                if rule.children and any(
                    child not in self._rules for child in rule.children
                ):
                    self.remove(rule.id)
                    removed += 1
                    changed = True
        return removed

    def _make_room(self) -> None:
        candidates = [
            rule for rule in self._rules.values()
            if not rule.effect.terminal
        ]
        if not candidates:
            candidates = list(self._rules.values())
        victim = min(
            candidates,
            key=lambda rule: (
                rule.support, rule.reliability, rule.last_used, -rule.id,
            ),
        )
        self.remove(victim.id)
        self._drop_orphan_composites()

    def match(
        self, level: int, state: State,
        context: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Rule, ...]:
        context = context or {}
        return tuple(
            rule for rule in self.rules(level)
            if rule.condition.matches(state, context)
        )

    def retrieve(
        self, level: int, state: State, request: TransitionRequest,
        selector: "RuleSelector", top_k: int = 1,
    ) -> RuleSelection:
        return selector.select(self, level, state, request, top_k=top_k)

    def update(
        self, rule_id: int, success: bool, error: float = 0.0,
    ) -> Rule:
        rule = self.get(rule_id)
        rule.support += 1
        if success:
            rule.successes += 1.0
        else:
            rule.failures += 1.0
        rule.error_sum += max(float(error), 0.0)
        rule.last_used = self._clock
        self._clock += 1
        return rule

    def compose(
        self,
        children: Sequence[int],
        level: int,
        condition: RuleCondition,
        effect: RuleEffect,
        cost: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
        requirement: Optional[RuleEffect] = None,
    ) -> Rule:
        children = tuple(int(item) for item in children)
        if not children:
            raise ValueError("a composite rule needs children")
        for child in children:
            child_rule = self.get(child)
            if child_rule.level >= int(level):
                raise ValueError(
                    "child rule level must be below the composite level"
                )
        rule = Rule(
            level=int(level),
            condition=condition,
            effect=effect,
            children=children,
            cost=float(cost),
            metadata=dict(metadata or {}),
            requirement=requirement,
        )
        return self.add(rule)

    def split(
        self, rule_id: int, conditions: Sequence[RuleCondition],
    ) -> Tuple[Rule, ...]:
        original = self.get(rule_id)
        new_rules = []
        for condition in conditions:
            new_rules.append(self.add(Rule(
                level=original.level,
                condition=condition,
                effect=original.effect,
                action=original.action,
                children=original.children,
                cost=original.cost,
                metadata=dict(original.metadata),
                requirement=original.requirement,
            )))
        self.remove(original.id)
        return tuple(new_rules)

    def prune(
        self, min_support: int = 2, min_reliability: float = 0.0,
    ) -> int:
        before = len(self._rules)
        victims = [
            rule.id for rule in self._rules.values()
            if not rule.effect.terminal
            and (
                rule.support < int(min_support)
                or rule.reliability < float(min_reliability)
            )
        ]
        for rule_id in victims:
            self.remove(rule_id)
        self._drop_orphan_composites()
        return before - len(self._rules)

    def summary(self) -> Dict[str, Any]:
        by_level: Dict[int, int] = {}
        for rule in self._rules.values():
            by_level[rule.level] = by_level.get(rule.level, 0) + 1
        return {
            "rules": len(self._rules),
            "max_rules": int(self.max_rules),
            "by_level": by_level,
            "composite": sum(
                1 for rule in self._rules.values() if not rule.primitive
            ),
            "mean_support": (
                float(np.mean([
                    rule.support for rule in self._rules.values()
                ])) if self._rules else 0.0
            ),
        }


class RuleSelector:
    """Rank rules by condition, desired outcome, reliability and cost."""

    def __init__(
        self,
        outcome_scale: float = 1.0,
        min_score: float = 0.0,
        cost_weight: float = 0.1,
    ):
        self.outcome_scale = max(float(outcome_scale), 1e-9)
        self.min_score = float(min_score)
        self.cost_weight = max(float(cost_weight), 0.0)

    def score(
        self, rule: Rule, state: State, request: TransitionRequest,
    ) -> float:
        if rule.level != request.level:
            return 0.0
        if not rule.condition.matches(state, request.context):
            return 0.0
        if (
            request.terminal is not None
            and bool(rule.effect.terminal) != bool(request.terminal)
        ):
            return 0.0
        if (
            request.goal is not None
            and bool(rule.effect.goal) != bool(request.goal)
        ):
            return 0.0
        outcome_match = rule.effect.match(
            request.desired, state, self.outcome_scale,
            mask=request.desired_mask,
        )
        if outcome_match <= 0.0:
            return 0.0
        reliability = rule.reliability
        cost_factor = 1.0 / (1.0 + self.cost_weight * rule.cost)
        return float(outcome_match * reliability * cost_factor)

    def select(
        self, bank: RuleBank, level: int, state: State,
        request: TransitionRequest, top_k: int = 1,
    ) -> RuleSelection:
        candidates = []
        for rule in bank.rules(level):
            score = self.score(rule, state, request)
            if score > 0.0:
                candidates.append((score, rule))
        candidates.sort(
            key=lambda item: (
                item[0], item[1].reliability, item[1].support, -item[1].id,
            ),
            reverse=True,
        )
        top = tuple(candidates[:max(int(top_k), 1)])
        selected = None
        if top and top[0][0] >= self.min_score:
            selected = top[0][1]
        return RuleSelection(
            rule=selected,
            score=float(top[0][0]) if top else 0.0,
            candidates=top,
        )


class RuleExecutor:
    """Expand a request through the rule hierarchy.

    A composite rule turns its effect into a lower-level request; the lower
    level selects its own rules, repeatedly if the composite rule allows a
    multi-step duration.  ``learn=False`` is the imagined path: the executor
    reads rules but never updates their reliability or effect.
    """

    def __init__(
        self,
        bank: RuleBank,
        selector: RuleSelector,
        primitive: Optional[Callable[[State, Rule, TransitionRequest], RuleOutcome]] = None,
        learn: bool = True,
        tolerance: float = 1e-6,
        max_depth: int = 8,
    ):
        self.bank = bank
        self.selector = selector
        self.primitive = primitive or self._apply_effect
        self.learn = bool(learn)
        self.tolerance = max(float(tolerance), 0.0)
        self.max_depth = max(int(max_depth), 1)

    @staticmethod
    def _apply_effect(
        state: State, rule: Rule, request: TransitionRequest,
    ) -> RuleOutcome:
        next_state = State(
            rule.effect.outcome(state),
            info=dict(state.info),
            node_ids=state.node_ids.copy(),
            observed_mask=state.observed_mask.copy(),
        )
        return RuleOutcome(
            state=next_state,
            success=True,
            error=0.0,
            rule_ids=(rule.id,),
            steps=1,
            level=rule.level,
            actions=(
                () if rule.action is None else (int(rule.action),)
            ),
            states=(next_state,),
        )

    def _subrequest(
        self, rule: Rule, parent: TransitionRequest, desired: np.ndarray,
        desired_mask: Optional[np.ndarray], deadline: int,
    ) -> TransitionRequest:
        return TransitionRequest(
            level=parent.level - 1,
            desired=desired,
            desired_mask=desired_mask,
            deadline=deadline,
            context=dict(parent.context),
            parent_rule=rule.id,
        )

    def execute(
        self, state: State, request: TransitionRequest,
        depth: int = 0, learn: Optional[bool] = None,
        *, rule: Optional[Rule] = None,
    ) -> RuleOutcome:
        """Execute a request, optionally evaluating a specific candidate rule."""
        do_learn = self.learn if learn is None else bool(learn)
        if 0 <= request.level and depth <= self.max_depth:
            if rule is None:
                rule = self.selector.select(
                    self.bank, request.level, state, request,
                ).rule
            elif self.selector.score(rule, state, request) <= 0.0:
                rule = None
        else:
            rule = None
        if rule is None:
            return RuleOutcome(
                state=state, success=False, error=float("inf"),
                steps=0, abstained=True, level=request.level,
            )
        if rule.primitive:
            outcome = self.primitive(state, rule, request)
            if not outcome.rule_ids:
                outcome.rule_ids = (rule.id,)
            if not outcome.states:
                outcome.states = (outcome.state,)
            if not outcome.actions and rule.action is not None:
                outcome.actions = (int(rule.action),)
            if do_learn:
                self.bank.update(
                    rule.id, outcome.success, outcome.error,
                )
            return outcome
        requirement = (
            rule.effect if rule.requirement is None else rule.requirement
        )
        target = requirement.outcome(state)
        if requirement.indices is not None:
            desired_mask = np.zeros(state.dim, dtype=bool)
            desired_mask[requirement.indices] = True
        else:
            desired_mask = request.desired_mask
        deadline = rule.effect.duration
        if request.deadline is not None:
            deadline = min(deadline, request.deadline)
        current = state
        collected = []
        actions = []
        states = []
        total_error = float("inf")
        success = False
        steps = 0
        signal = Signal()
        while steps < deadline:
            remaining = deadline - steps
            subrequest = self._subrequest(
                rule, request, target, desired_mask, remaining,
            )
            sub = self.execute(
                current, subrequest, depth=depth + 1, learn=do_learn,
            )
            collected.extend(sub.rule_ids)
            actions.extend(sub.actions)
            states.extend(sub.states)
            current = sub.state
            signal = sub.signal
            consumed = max(sub.steps, len(sub.actions))
            steps += consumed
            total_error = state_distance(
                current, target, mask=desired_mask,
            )
            if sub.abstained or not sub.success or not 0 < consumed <= remaining:
                break
            if total_error <= self.tolerance:
                success = True
                break
            if signal.done:
                break
        if success and rule.requirement is not None:
            current = State(
                rule.effect.outcome(current),
                info=dict(current.info),
                node_ids=current.node_ids.copy(),
                observed_mask=current.observed_mask.copy(),
            )
        outcome = RuleOutcome(
            state=current,
            signal=signal,
            success=success,
            error=total_error,
            rule_ids=(rule.id,) + tuple(collected),
            steps=steps,
            level=rule.level,
            actions=tuple(actions),
            states=tuple(states),
        )
        if do_learn:
            self.bank.update(rule.id, success, total_error)
        return outcome


class RuleLearner:
    """Create, update, split, compose and prune discrete rules.

    Creation is opt-in: the caller supplies a ``condition_factory`` that turns
    a real state/context into a condition.  A new rule is created only when no
    matching rule exists.  Matching rules are reinforced; a high prediction
    error moves their delta toward the observed transition.
    """

    def __init__(
        self,
        bank: RuleBank,
        error_threshold: float = 0.05,
        effect_rate: float = 0.5,
        condition_factory: Optional[
            Callable[[State, Mapping[str, Any]], RuleCondition]
        ] = None,
        min_support: int = 2,
        min_reliability: float = 0.0,
    ):
        self.bank = bank
        self.error_threshold = max(float(error_threshold), 0.0)
        self.effect_rate = float(np.clip(effect_rate, 0.0, 1.0))
        self.condition_factory = condition_factory
        self.min_support = max(int(min_support), 0)
        self.min_reliability = float(min_reliability)

    def observe(
        self,
        level: int,
        state: State,
        action: Optional[int],
        next_state: State,
        signal: Signal,
        context: Optional[Mapping[str, Any]] = None,
        condition: Optional[RuleCondition] = None,
        prediction_error: float = 0.0,
        effect_indices: Optional[np.ndarray] = None,
    ) -> Optional[Rule]:
        context = context or {}
        indices = (
            None if effect_indices is None
            else np.asarray(effect_indices, dtype=int).reshape(-1)
        )
        delta = next_state.as_array() - state.as_array()
        effect_delta = delta if indices is None else delta[indices]
        effect = RuleEffect(
            delta=effect_delta,
            terminal=bool(signal.done),
            goal=bool(signal.dopamine > 0.5),
            indices=indices,
        )
        matches = [
            rule for rule in self.bank.match(level, state, context)
            if rule.action is None or action is None
            or int(rule.action) == int(action)
        ]
        if matches:
            rule = max(
                matches,
                key=lambda item: (item.reliability, item.support, -item.id),
            )
            success = float(prediction_error) <= self.error_threshold
            self.bank.update(
                rule.id, success, float(prediction_error),
            )
            if not success and rule.effect.delta is not None:
                observed = (
                    delta if rule.effect.indices is None
                    else delta[rule.effect.indices]
                )
                if rule.effect.delta.size == observed.size:
                    updated = (
                        rule.effect.delta
                        + self.effect_rate * (
                            observed - rule.effect.delta
                        )
                    )
                    rule.effect = RuleEffect(
                        delta=updated,
                        terminal=bool(signal.done),
                        goal=bool(signal.dopamine > 0.5),
                        indices=rule.effect.indices,
                    )
            return rule
        if condition is None and self.condition_factory is not None:
            condition = self.condition_factory(state, context)
        if condition is None:
            return None
        rule = Rule(
            level=int(level),
            condition=condition,
            effect=effect,
            action=None if action is None else int(action),
        )
        return self.bank.add(rule)

    def reinforce(
        self, rule_id: int, success: bool, error: float = 0.0,
    ) -> Rule:
        return self.bank.update(rule_id, success, error)

    def compose_if_better(
        self,
        children: Sequence[int],
        level: int,
        condition: RuleCondition,
        effect: RuleEffect,
        validate: Callable[[Rule], bool],
        cost: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
        requirement: Optional[RuleEffect] = None,
    ) -> Optional[Rule]:
        candidate = Rule(
            level=int(level),
            condition=condition,
            effect=effect,
            children=tuple(int(item) for item in children),
            cost=float(cost),
            metadata=dict(metadata or {}),
            requirement=requirement,
        )
        if not validate(candidate):
            return None
        return self.bank.compose(
            children, level, condition, effect,
            cost=cost, metadata=metadata, requirement=requirement,
        )

    def split(
        self, rule_id: int, conditions: Sequence[RuleCondition],
    ) -> Tuple[Rule, ...]:
        return self.bank.split(rule_id, conditions)

    def prune(self) -> int:
        return self.bank.prune(
            min_support=self.min_support,
            min_reliability=self.min_reliability,
        )
