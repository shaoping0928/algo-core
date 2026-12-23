"""Failure-driven associative pointer rules over a compressed memory tree.

This module wires three pieces together without task-specific names:

* ``MemoryGraph`` stores a compressed tree of active ``MemoryNode`` records;
  leaf and summary nodes may carry an ordered token/feature sequence in
  ``value["sequence"]`` (or through a caller-supplied ``content`` function).
* ``ReferenceTreeMemory`` keeps one bounded focus register backed by
  ``MemoryRuntime`` and a bounded table of named handles.  The focus register
  can hold a leaf, a group summary, or a root summary; a named handle survives
  focus overwrites and restores a previous tree node later.
* ``FailureDrivenPointerRules`` learns relative pointer rules only when the
  observed real next token differs from the prediction.  A rule takes an
  anchor token from the recent query context and resolves it inside the
  descendant content of the currently focused tree handle.

No task reward or hand-written utility is used: the learning signal is only
the prediction failure against the observed continuation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from .memory_nodes import MemoryGraph, MemoryNode
from .memory_runtime import MemoryRuntime, OperationCandidate
from .pointer_search import PointerSearch, PointerSearchConfig


def _default_content(node: MemoryNode):
    value = node.value.get("sequence", ())
    return tuple(value) if value is not None else ()


class ReferenceTreeMemory:
    """Compressed tree store + one-slot focus register + named handles."""

    def __init__(
        self,
        runtime: MemoryRuntime | None = None,
        *,
        content: Callable[[MemoryNode], Iterable] | None = None,
        max_named: int = 16,
    ):
        if isinstance(max_named, bool) or not isinstance(max_named, int) or max_named < 1:
            raise ValueError("max_named must be a positive integer")
        if runtime is None:
            runtime = MemoryRuntime(
                1, policy="lru", schema="reference-v1", store=MemoryGraph(),
            )
        if not isinstance(runtime, MemoryRuntime):
            raise TypeError("runtime must be a MemoryRuntime")
        if runtime.store is None:
            runtime.store = MemoryGraph()
        if content is not None and not callable(content):
            raise TypeError("content must be callable")
        self.runtime = runtime
        self.graph: MemoryGraph = runtime.store
        self.content = _default_content if content is None else content
        self.max_named = int(max_named)
        self.named: dict[object, int] = {}
        self.focus_id: int | None = None

    def begin_episode(self) -> None:
        self.runtime.clear()
        self.runtime.last_outcome = None
        self.named.clear()
        self.focus_id = None

    def _resolve(self, handle) -> int:
        if handle in self.named:
            node_id = int(self.named[handle])
        elif isinstance(handle, int) and not isinstance(handle, bool):
            node_id = int(handle)
        else:
            raise KeyError(handle)
        if not 0 <= node_id < len(self.graph):
            raise KeyError(handle)
        node = self.graph.get(node_id)
        if not node.active:
            raise KeyError(handle)
        return node_id

    def remember_leaf(
        self,
        tokens: Iterable,
        *,
        key=None,
        metadata=None,
        keys=None,
        context=None,
        stats=None,
    ) -> int:
        """Store one continuation sequence as an addressable leaf node."""
        sequence = tuple(tokens)
        for token in sequence:
            hash(token)
        outcome = self.runtime.remember(
            "leaf", key, {"sequence": sequence},
            metadata=metadata, keys=keys, context=context, stats=stats,
            cache=False,
        )
        return int(outcome.record)

    def group(
        self,
        children: Iterable[int],
        *,
        summary: Iterable = (),
        key=None,
        metadata=None,
        keys=None,
        context=None,
        stats=None,
    ) -> int:
        """Create a summary node over existing active children."""
        child_ids = [int(child) for child in children]
        if not child_ids:
            raise ValueError("a summary needs at least one child")
        if len(set(child_ids)) != len(child_ids):
            raise ValueError("summary children must be distinct")
        for child_id in child_ids:
            if not 0 <= child_id < len(self.graph):
                raise KeyError(child_id)
            if not self.graph.get(child_id).active:
                raise ValueError("summary child is inactive")
        sequence = tuple(summary)
        for token in sequence:
            hash(token)
        outcome = self.runtime.remember(
            "summary", key, {"sequence": sequence},
            metadata=metadata, keys=keys, context=context, stats=stats,
            cache=False,
        )
        record = int(outcome.record)
        self.graph.attach(record, child_ids)
        return record

    def keep(self, name, handle) -> int:
        """Bind a bounded symbolic name to a tree node identity."""
        hash(name)
        node_id = self._resolve(handle)
        if name not in self.named and len(self.named) >= self.max_named:
            oldest = next(iter(self.named))
            del self.named[oldest]
        self.named[name] = node_id
        self.runtime.execute(OperationCandidate.keep())
        return node_id

    def focus(self, handle) -> int:
        """Load one node into the working set as the current focus."""
        node_id = self._resolve(handle)
        node = self.graph.get(node_id)
        self.runtime.execute(
            OperationCandidate("load", (), 1, scope="store"),
            nodes=[node],
        )
        self.focus_id = node_id
        return node_id

    def focused_record(self) -> int | None:
        """Return the focused node id only while it remains in the working set."""
        if self.focus_id is None:
            return None
        active = {int(node.id) for node in self.runtime.bank.read()}
        return int(self.focus_id) if int(self.focus_id) in active else None

    def descendant_records(self, handle=None) -> tuple[tuple, ...]:
        """Expand a tree subtree into its ordered non-empty content records."""
        node_id = self.focused_record() if handle is None else self._resolve(handle)
        if node_id is None:
            return ()
        records = []
        stack = [self.graph.get(node_id)]
        visited = set()
        while stack:
            node = stack.pop()
            if node.id in visited or not node.active:
                continue
            visited.add(node.id)
            content = self.content(node)
            sequence = () if content is None else tuple(content)
            if sequence:
                records.append(sequence)
            stack.extend(
                self.graph.get(child) for child in reversed(node.children)
                if 0 <= int(child) < len(self.graph)
            )
        return tuple(records)

    def records(self) -> tuple[tuple, ...]:
        """Content records reachable from the current focus handle."""
        return self.descendant_records()


@dataclass(frozen=True)
class PointerRule:
    """Relative pointer: anchor in query context -> target in tree content."""

    query_offset: int
    memory_offset: int

    def __post_init__(self):
        for name in ("query_offset", "memory_offset"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.query_offset >= 0:
            raise ValueError("query_offset must be negative")
        object.__setattr__(self, "query_offset", int(self.query_offset))
        object.__setattr__(self, "memory_offset", int(self.memory_offset))


def resolve_rule(context, records, rule: PointerRule):
    """Resolve one pointer rule uniquely, or abstain."""
    if not isinstance(rule, PointerRule):
        raise TypeError("expected a PointerRule")
    context = tuple(context)
    position = len(context)
    anchor_pos = position + rule.query_offset
    if anchor_pos < 0 or anchor_pos >= position:
        return None
    anchor = context[anchor_pos]
    predictions = set()
    for record in records:
        record = tuple(record)
        for index, token in enumerate(record):
            if token != anchor:
                continue
            target = index + rule.memory_offset
            if target < 0 or target >= len(record):
                return None
            predictions.add(record[target])
    if len(predictions) == 1:
        return next(iter(predictions))
    return None


class FailureDrivenPointerRules:
    """Bounded relative-pointer rules induced only from observed failures."""

    def __init__(self, window: int = 8, max_rules: int = 8):
        for name, value in (("window", window), ("max_rules", max_rules)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.window = int(window)
        self.max_rules = int(max_rules)
        self.rules: list[PointerRule] = []
        self.failures = 0
        self.derived_count = 0

    def select(self, context, records):
        """Resolve the active rules into one unique prediction, or abstain."""
        context = tuple(context)
        records = tuple(tuple(record) for record in records)
        resolved = []
        for rule in self.rules:
            prediction = resolve_rule(context, records, rule)
            if prediction is not None:
                resolved.append((prediction, rule))
        if not resolved:
            return None, None
        predictions = {prediction for prediction, _ in resolved}
        if len(predictions) != 1:
            return None, None
        return resolved[0]

    def predict(self, context, records):
        """Return the uniquely resolved continuation token, if any."""
        return self.select(context, records)[0]

    def observe_failure(self, context, actual, records):
        """Induce a relative pointer rule from one observed prediction failure."""
        self.failures += 1
        context = tuple(context)
        records = tuple(tuple(record) for record in records)
        position = len(context)
        candidates: dict[PointerRule, int] = {}
        for query_offset in range(-self.window, 0):
            anchor_pos = position + query_offset
            if anchor_pos < 0:
                continue
            anchor = context[anchor_pos]
            occurrences = sum(
                1 for record in records for token in record if token == anchor
            )
            if not occurrences:
                continue
            for record in records:
                for index, token in enumerate(record):
                    if token != anchor:
                        continue
                    for target, value in enumerate(record):
                        if value != actual:
                            continue
                        rule = PointerRule(query_offset, target - index)
                        if resolve_rule(context, records, rule) != actual:
                            continue
                        previous = candidates.get(rule)
                        if previous is None or occurrences < previous:
                            candidates[rule] = occurrences
        if not candidates:
            return None
        best = min(
            candidates,
            key=lambda rule: (
                candidates[rule], abs(rule.query_offset),
                rule.query_offset, rule.memory_offset,
            ),
        )
        self.derived_count += 1
        if best not in self.rules:
            self.rules.append(best)
            if len(self.rules) > self.max_rules:
                self.rules = self.rules[-self.max_rules:]
        return best

    def reject(self, rule: PointerRule) -> None:
        """Remove a rule that produced an incorrect prediction."""
        if rule in self.rules:
            self.rules.remove(rule)


@dataclass(frozen=True)
class RuleObservation:
    """Uniform result of a factual observation update.

    ``proposed`` contains newly derived single-hop rules or multi-hop paths.
    ``settled`` counts existing rules evaluated against this observation.
    ``updated`` reports whether any rule evidence or rule table changed.
    """

    mode: str
    proposed: tuple = ()
    settled: int = 0
    updated: bool = False
    reason: str = ""

    def __post_init__(self):
        if self.mode not in ("single", "path"):
            raise ValueError("mode must be 'single' or 'path'")
        object.__setattr__(self, "proposed", tuple(self.proposed))
        if type(self.settled) is not int or self.settled < 0:
            raise ValueError("settled must be a nonnegative integer")
        if type(self.updated) is not bool:
            raise ValueError("updated must be a boolean")
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")


class ReferenceRuleController:
    """One public entry combining tree handles and failure-driven rules.

    With path_search enabled, pair forecast(..., learn=True) and
    observe_result for each factual event. select and predict stay read-only.
    """

    def __init__(
        self,
        runtime: MemoryRuntime | None = None,
        *,
        content: Callable[[MemoryNode], Iterable] | None = None,
        window: int | None = None,
        max_rules: int = 8,
        max_named: int = 16,
        path_search: PointerSearchConfig | None = None,
    ):
        if window is not None and (
            isinstance(window, bool) or not isinstance(window, int) or window < 1
        ):
            raise ValueError("window must be a positive integer or None")
        if runtime is None:
            runtime = MemoryRuntime(
                1, policy="lru", schema="reference-v1", store=MemoryGraph(),
            )
        self.runtime = runtime
        self.tree = ReferenceTreeMemory(
            runtime, content=content, max_named=max_named,
        )
        if path_search is None:
            effective_window = 8 if window is None else window
            self.rules = FailureDrivenPointerRules(
                window=effective_window, max_rules=max_rules,
            )
        else:
            self.rules = PointerSearch(
                path_search, max_rules=max_rules, window=window,
            )

    def begin_episode(self) -> None:
        if isinstance(self.rules, PointerSearch):
            self.rules.pending = None
        self.tree.begin_episode()

    def remember_leaf(self, tokens, **kwargs) -> int:
        return self.tree.remember_leaf(tokens, **kwargs)

    def group(self, children, **kwargs) -> int:
        return self.tree.group(children, **kwargs)

    def keep(self, name, handle) -> int:
        return self.tree.keep(name, handle)

    def focus(self, handle) -> int:
        return self.tree.focus(handle)

    def select(self, context):
        if isinstance(self.rules, PointerSearch):
            result = self.forecast(context)
            return result.value, result.path
        return self.rules.select(context, self.tree.records())

    def predict(self, context):
        return self.select(context)[0]

    def forecast(self, context, *, baseline=None, learn=False, trace=None):
        """Freeze the visible subtree before receiving a factual outcome."""
        if not isinstance(self.rules, PointerSearch):
            raise RuntimeError("forecast requires path_search")
        return self.rules.forecast(self.tree, context, baseline=baseline, learn=learn, trace=trace)

    def observe_failure(self, context, actual) -> RuleObservation:
        if isinstance(self.rules, PointerSearch):
            return self.observe_result(context, actual)
        rule = self.rules.observe_failure(
            context, actual, self.tree.records(),
        )
        proposed = () if rule is None else (rule,)
        return RuleObservation(
            "single", proposed, 0, bool(proposed),
            "derived" if proposed else "no_match",
        )

    def observe_result(
        self, context, actual, *, prediction=None, rule=None,
    ) -> RuleObservation:
        """Settle a path forecast or update the original single-hop learner.

        The single-hop learner ignores success. Multi-hop candidates need
        subsequent evidence, even on steps where the baseline was correct.
        """
        if isinstance(self.rules, PointerSearch):
            pending = self.rules.pending
            settled = len(pending[3]) if pending is not None else 0
            proposed = tuple(self.rules.settle(
                context, actual, prediction=prediction, rule=rule,
            ))
            updated = bool(proposed) or settled > 0
            if proposed:
                reason = "proposed"
            elif settled:
                reason = "settled"
            else:
                reason = "no_proposal"
            return RuleObservation(
                "path", proposed, settled, updated, reason,
            )
        if prediction is not None and prediction == actual:
            return RuleObservation("single", (), 0, False, "matched")
        rejected = rule is not None and rule in self.rules.rules
        if rule is not None:
            self.rules.reject(rule)
        derived = self.rules.observe_failure(
            context, actual, self.tree.records(),
        )
        proposed = () if derived is None else (derived,)
        if proposed:
            reason = "derived"
        elif rejected:
            reason = "rejected"
        else:
            reason = "no_match"
        return RuleObservation(
            "single", proposed, 1 if rule is not None else 0,
            bool(proposed) or rejected, reason,
        )
