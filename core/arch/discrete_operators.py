"""Turn independently confirmed discrete state transitions into action operators.

Each row represents a partial function of state. Qualification is local to
the row, so a frequent transition cannot lend support to an unseen input.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json

from .macro_rules import AtomicRule, StepResult


def discrete_state(value):
    """Only JSON-stable discrete keys, avoiding Python's True == 1 == 1.0."""
    if not isinstance(value, (tuple, list)) or any(type(v) not in (int, str) for v in value):
        raise ValueError("operator states must be sequences of Python int or str")
    return tuple(value)


def discrete_action(value):
    if type(value) is not int:
        raise ValueError("operator actions must be Python ints")
    return value


def settle_operator(rule, prediction, actual, cfg):
    """Score the mode frozen before observing actual, never the fitted mode."""
    if prediction is None or prediction != rule.mode_next:
        # This observation changed the definition. It cannot verify its replacement.
        rule.operator_gains = ()
        return
    previous = rule.operator_gains
    gain = 1 if prediction == actual else -1
    rule.operator_gains = (*previous, gain)[-cfg.window:]
    if cfg.qualifies(rule.operator_gains) and not cfg.qualifies(previous):
        # Requalification must not reactivate a macro's old usage evidence.
        rule.operator_epoch += 1


@dataclass(frozen=True)
class _ActionTable:
    # Canonical JSON keys permit deterministic binary search for mixed int/str states.
    keys: tuple[str, ...]
    targets: tuple[tuple, ...]

    def __call__(self, binding, context):
        try:
            key = json.dumps(discrete_state(binding.get("state")))
        except ValueError:
            return StepResult(success=False, reason="missing_discrete_state")
        i = bisect_left(self.keys, key)
        if i == len(self.keys) or self.keys[i] != key:
            return StepResult(success=False, reason="condition_unconfirmed_state")
        return StepResult({"next_state": self.targets[i]})


def discrete_operators(rules, cfg):
    """Export immutable snapshots, ranked by total recent net hits per action."""
    rows = defaultdict(list)
    gains = defaultdict(int)
    for rule in rules:
        if rule.active and rule.mode_next is not None and cfg.qualifies(rule.operator_gains):
            rows[rule.action].append((json.dumps(rule.state_key), rule.mode_next, rule.operator_epoch))
            gains[rule.action] += sum(rule.operator_gains)
    result = []
    for action in sorted(rows, key=lambda a: (-gains[a], a))[:cfg.capacity]:
        entries = sorted(rows[action])
        # Changing a binding or requalifying it creates a distinct dependency.
        digest = sha256(json.dumps(entries).encode("ascii")).hexdigest()
        keys, targets, _ = zip(*entries)
        result.append(AtomicRule(
            rule_id=f"discrete.{action}.{digest}", inputs=("state",), outputs=("next_state",),
            input_kinds=("discrete_state",), output_kinds=("discrete_state",),
            apply=_ActionTable(keys, targets),
            metadata=dict(action=action, bindings=len(entries)),
        ))
    return tuple(result)
