"""A private numeric workspace. Changes wake readers, including through cycles."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .program import RuleProgram
from .tape import Run, _number


@dataclass(frozen=True)
class Reaction:
    tick: int
    node: str
    run: Run
    value: float | None


class ReactionField:
    """One Tape per destination. Each wave reads a snapshot, then commits together.

    Only the caller supplies time. A cut leaves the frontier intact. No prediction
    receipts, training examples, reward, confidence scores or hidden input defaults.
    """

    def __init__(self, rules: Mapping[str, RuleProgram]) -> None:
        self._rules = dict(rules)
        self._readers: dict[str, set[str]] = {}
        self._images = {}
        self._pending: set[str] = set()
        for name, rule in self._rules.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Expected a node name")
            if rule.split != rule.tape.size:
                raise ValueError("A separate feedback phase cannot run in this workspace")
            self._images[name] = rule.tape
            if not rule.inputs:
                self._pending.add(name)
            for src, _ in rule.inputs:
                if src == "feedback.actual":
                    raise ValueError("Reserved feedback binding requires the original learner")
                self._readers.setdefault(src, set()).add(name)
        self._values: dict[str, float] = {}
        self.tick = 0
        self.cost = 0

    @property
    def values(self) -> Mapping[str, float]:
        return MappingProxyType(self._values)

    @property
    def pending(self) -> bool:
        return bool(self._pending)

    def _write(self, changes: Mapping[str, float]) -> None:
        for name, value in changes.items():
            if self._values.get(name) != value:
                self._values[name] = value
                self._pending.update(self._readers.get(name, ()))

    def run(self, changes: Mapping[str, float] | None = None, *, waves: int) -> tuple[Reaction, ...]:
        """Apply optional writes, then propagate up to a finite number of waves."""
        if type(waves) is not int or waves < 0:
            raise ValueError("waves must be a nonnegative integer")
        if changes:
            writes = {k: float(v) for k, v in changes.items()}
            if not all(map(_number, writes.values())):
                raise ValueError("Invalid numeric write")
            self._write(writes)
        events = []
        for _ in range(waves):
            if not self._pending:
                break
            self.tick += 1
            ready, self._pending = self._pending, set()
            updates = {}
            for name in sorted(ready):
                rule = self._rules[name]
                if any(src not in self._values for src, _ in rule.inputs):
                    continue
                run = rule.run(self._values, image=self._images[name])
                self.cost += run.cost
                value = None
                if run.status == "end":
                    self._images[name] = run.image
                    value = float(run.image.cells[rule.output])
                    updates[name] = value
                events.append(Reaction(self.tick, name, run, value))
            self._write(updates)
        return tuple(events)
