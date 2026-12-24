"""Internalize settled paths as optional, versioned transition sequences."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field, replace
from math import fsum, isfinite

from .transition_kernel import (
    SequenceTransition, TransitionOperator, compose_transitions, validate_transition,
)
from .transition_operators import TransitionOperatorConfig


def _interface(path, portable):
    """Collect external reads in order, checking the kind of each live binding."""
    specs = tuple(validate_transition(op) for op in path)
    if len(path) < 2 or len({spec.transition_id for spec in specs}) != len(path):
        return None
    external, produced = {}, {}
    for op, spec in zip(path, specs):
        meta = spec.metadata
        if (spec.transition_id not in portable or spec.level or isinstance(op, SequenceTransition)
                or "runtime.feedback" in spec.inputs
                or meta.get("pure") is False or meta.get("feedback")
                or meta.get("side_effects") or meta.get("artifact_changes")
                or "observed_gain" in meta or "feedback_context" in meta):
            return None
        for name, kind in zip(spec.inputs, spec.input_kinds or (None,) * len(spec.inputs)):
            source = produced if name in produced else external
            previous = source.get(name)
            if previous and kind and previous != kind:
                return None
            source[name] = previous or kind
        produced.update(zip(spec.outputs, spec.output_kinds or (None,) * len(spec.outputs)))
    kinds = tuple(k or "value" for k in external.values()) if any(external.values()) else ()
    return tuple(external), kinds


@dataclass
class _Path:
    steps: tuple[TransitionOperator, ...]
    interface: tuple
    facts: deque = field(default_factory=deque)
    proposed_at: int = 0
    version: int = 0
    routine: SequenceTransition | None = None

    def accepts(self, path, interface, step, window):
        # A registry can replace the implementation even under the same version.
        if self.interface != interface or any(a is not b for a, b in zip(path, self.steps)):
            return False
        # A skipped interval may have aged the proposal or active routine out.
        since = self.facts[-1][0] if self.routine else self.proposed_at
        return not since or step - since <= window

    def rank(self):
        n = len(self.facts)
        return (sum(g > 0 for _, g in self.facts) / n, n,
                fsum(g / n for _, g in self.facts), -self.version)


class RoutineLibrary:
    """A proposal and its confirmation require separate windows of factual uses.

    The host attests that portable operations are pure, supplies only complete
    paths without feedback or artifact writes and subtracts all work from gain.
    Even an empty settlement advances the evidence clock. Lookup never runs an
    operation, recalls an answer or adds evidence.
    """

    def __init__(self, config, *, portable=()):
        if not isinstance(config, TransitionOperatorConfig):
            raise TypeError("expected TransitionOperatorConfig")
        if isinstance(portable, str):
            raise TypeError("expected a collection of portable operation names")
        self.portable = frozenset(portable)
        if any(not isinstance(name, str) or not name for name in self.portable):
            raise ValueError("expected nonempty operation names")
        self.config = config
        self.stats = Counter()
        self._paths = {}
        self._step = self._version = 0

    def _drop(self, identity):
        row = self._paths.pop(identity)
        if row.proposed_at:
            self.stats["withdrawn" if row.routine else "rejected"] += 1

    @property
    def step(self):
        return self._step

    def observe(self, step, key, path, gain):
        """Commit at most one actual net gain for this positive, increasing step."""
        if type(step) is not int or step <= self._step:
            raise ValueError("expected a new positive settlement step")
        if gain is not None and (type(gain) not in (int, float) or not isfinite(gain)):
            raise ValueError("expected finite net gain or None")
        path = tuple(path)
        interface = _interface(path, self.portable) if path and gain is not None else None
        current = None
        if interface is not None:
            if not isinstance(key, tuple):
                raise TypeError("expected a tuple of discrete readings")
            sources = tuple((op.spec.transition_id, op.spec.version) for op in path)
            current = key, sources
            row = self._paths.get(current)
            if row and not row.accepts(path, interface, step, self.config.window):
                self._drop(current)
                row = None
            if row is None:
                row = self._paths[current] = _Path(path, interface)
            row.facts.append((step, float(gain)))
            self.stats["uses"] += 1

        self._step = step
        active, proposal = [], None
        for identity, row in list(self._paths.items()):
            while row.facts and step - row.facts[0][0] >= self.config.window:
                row.facts.popleft()
            ready = self.config.qualifies([g for _, g in row.facts])
            if row.routine:
                if ready:
                    active.append((identity, row))
                else:
                    self._drop(identity)
            elif row.proposed_at:
                if ready and identity == current:
                    routine = compose_transitions(
                        row.steps, transition_id="runtime.routine", version=row.version,
                        metadata={"key": key, "proposed_at": row.proposed_at,
                                  "confirmed_at": step})
                    inputs, kinds = row.interface
                    row.routine = replace(routine, spec=replace(
                        routine.spec, inputs=inputs, input_kinds=kinds))
                    self.stats["promoted"] += 1
                    active.append((identity, row))
                elif step - row.proposed_at >= self.config.window:
                    self._drop(identity)
            elif not row.facts:
                self._drop(identity)
            elif ready and identity == current:
                proposal = row
        if proposal:
            pending = sum(bool(p.proposed_at and not p.routine) for p in self._paths.values())
            if pending < self.config.proposals:
                self._version += 1
                proposal.proposed_at, proposal.version = step, self._version
                proposal.facts.clear()  # Discovery support cannot confirm the proposal.
                self.stats["proposed"] += 1
        active.sort(key=lambda item: item[1].rank(), reverse=True)
        for identity, _ in active[self.config.capacity:]:
            self._drop(identity)

    def lookup(self, key) -> SequenceTransition | None:
        """Return the strongest eligible sequence pinned to its original operations."""
        choices = (row for (context, sources), row in self._paths.items()
                   if context == key and row.routine is not None
                   and sources == tuple((op.spec.transition_id, op.spec.version) for op in row.steps)
                   and _interface(row.steps, self.portable) == row.interface)
        best = max(choices, key=_Path.rank, default=None)
        return best.routine if best else None
