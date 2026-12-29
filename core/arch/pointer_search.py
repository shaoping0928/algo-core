"""Bounded bidirectional induction of relative pointers over a focused subtree.

Only observations available at forecast time enter the index. Co-occurrence
proposes a path, never a transition probability or an external reward.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import chain, islice
from math import isfinite, log2
from numbers import Real

from .concepts import ConceptGraph
from .derived_pointer import (
    PointerFormula, apply_formula, derive, formula_window, nested_operands,
)
from .internal_control import ForecastFact, InternalControl, Source
from .internal_ledger import credit_records, operation_record
from .provenance import OperationRecord
from .pointer_retention import PairedRead, PointerRetention, isolated_branch
from .feature_relay import ConceptLink, RelayIndex, RelayPolicy, retained_graph
from .relay_control import RelayControlConfig
from .relay_structure import StructuralMemory
from .rule_demand import DiscoveryDemand, same_symbol, symbol_key
from .rule_discovery import DiscoveryAssociations, DiscoveryConfig, DiscoveryState
from .rule_evaluation import TrialWindow, review_usage


@dataclass(frozen=True)
class PointerSearchConfig:
    max_hops: int = 4
    beam: int = 32
    resolve_width: int = 16
    max_expansions: int = 2048
    max_nodes: int = 128
    max_tokens: int = 1024
    window: int | None = None
    min_confirmations: int = 2
    max_specializations: int = 4
    relay_width: int = 0
    relay_depth: int = 2
    relay_terms: int = 4096
    relay_beam: int = 0
    relay_control: RelayControlConfig | None = None
    min_evidence_bits: float = 0.0
    structure_width: int = 0
    structure_confirmations: int = 5
    reuse_window: int = 0
    structure_search: str = "standard"
    evidence_retention: bool = False
    min_precision: float = 0.0
    reliability_arbitration: bool = False
    max_guards_per_hop: int = 1
    balanced_frontier: bool = False
    context_priority: bool = False
    evidence_capacity: int = 0  # evaluations of non-resident paths
    evaluation: str = "individual"
    evaluation_window: int = 4096  # factual steps with at least one resolved trial
    discovery: DiscoveryConfig | None = None
    query_binding: str = "offset"
    merge_convergent: bool = False

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "query_binding":
                if type(value) is not str or value not in ("offset", "record_order"):
                    raise ValueError("unknown query binding")
                continue
            if name == "discovery":
                if value is not None and not isinstance(value, DiscoveryConfig):
                    raise ValueError("invalid discovery configuration")
                continue
            if name == "evaluation":
                if not isinstance(value, str) or value not in ("individual", "paired", "incremental", "conditional"):
                    raise ValueError("unknown evaluation policy")
                continue
            if name == "window":
                if value is not None and (type(value) is not int or value < 1):
                    raise ValueError("window must be a positive integer or None")
                continue
            if name in ("evidence_retention", "reliability_arbitration", "balanced_frontier",
                        "context_priority", "merge_convergent"):
                if type(value) is not bool:
                    raise ValueError(f"{name} must be a boolean")
                continue
            if name == "min_precision":
                if type(value) not in (float, int) or not isfinite(value) or not 0.0 <= float(value) <= 1.0:
                    raise ValueError("min_precision must be finite and in [0, 1]")
                continue
            if name == "structure_search":
                if value not in ("standard", "coverage", "rotate", "recall", "explore"):
                    raise ValueError("unknown structural search policy")
                continue
            if name == "min_evidence_bits":
                if type(value) not in (float, int) or not isfinite(value) or value < 0:
                    raise ValueError("min_evidence_bits must be finite and nonnegative")
                continue
            if name == "relay_control":
                if value is not None and (not isinstance(value, RelayControlConfig)
                                          or not self.relay_width or not self.relay_beam):
                    raise ValueError("internal search needs relay width and beam")
                continue
            minimum = 0 if name in ("evidence_capacity", "max_specializations", "relay_width", "relay_beam",
                                    "structure_width", "reuse_window") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.structure_width and self.relay_control is None:
            raise ValueError("structural observations require the internal search batches")
        if (self.reuse_window or self.structure_search != "standard") and not self.structure_width:
            raise ValueError("reuse and diversity require structural operands")
        if self.evidence_retention and not self.min_evidence_bits:
            raise ValueError("evidence retention needs terminal evidence")
        if self.evaluation != "individual" and self.evaluation_window < self.min_confirmations:
            raise ValueError("evaluation window cannot hold the required confirmations")


@dataclass(frozen=True)
class PointerPath:
    """At each hop, follow a relative offset in a different record.

    Each optional guard (hop, query offset, relative record offset) requires
    another visible query component to agree with the selected record.
    No content, node id or absolute time is retained here.
    """
    query_offset: int
    offsets: tuple[int, ...]
    guards: tuple[tuple[int, int, int], ...] = ()
    link: ConceptLink | None = None
    formula: PointerFormula | None = None
    # Empty retains the original suffix semantics. Otherwise keep only
    # structural roles, never a training value or a memory identity.
    query_roles: str = ""

    @property
    def query_width(self):
        return len(self.query_roles)

    def __post_init__(self):
        if self.formula is not None and not isinstance(self.formula, PointerFormula):
            raise ValueError("invalid pointer formula")
        if self.formula is not None and self.formula.primary is not None:
            primary = self.formula.primary
            if (self.query_offset, self.offsets, self.guards, self.link, self.query_roles) != (
                    primary.query_offset, primary.offsets, primary.guards, primary.link, primary.query_roles):
                raise ValueError("derived primary must use the enclosing read")
        if type(self.query_offset) is not int or self.query_offset >= 0:
            raise ValueError("expected a negative query offset")
        if not isinstance(self.offsets, tuple) or not self.offsets or any(
                type(d) is not int or not d for d in self.offsets):
            raise ValueError("expected nonzero integer offsets")
        if not isinstance(self.guards, tuple) or any(
                not isinstance(g, tuple) or len(g) != 3
                or any(type(i) is not int for i in g)
                or not 0 <= g[0] < len(self.offsets) or g[1] >= 0
                or g[2] in (0, self.offsets[g[0]]) for g in self.guards):
            raise ValueError("invalid pointer guard")
        if type(self.query_roles) is not str or (self.query_roles and (
                any(r not in "kbn" for r in self.query_roles)
                or -self.query_offset > self.query_width
                or any(-q > self.query_width for _, q, _ in self.guards))):
            raise ValueError("invalid query frame")
        if self.link is not None and (not isinstance(self.link, ConceptLink)
                                      or not 0 < self.link.hop < len(self.offsets)):
            raise ValueError("concept links must join two record reads")


@dataclass(frozen=True)
class PointerHop:
    record: int
    source: int
    target: int

    def reverse(self):
        return PointerHop(self.record, self.target, self.source)


@dataclass(frozen=True)
class PointerPrediction:
    value: object = None
    path: PointerPath | None = None
    trace: tuple[PointerHop, ...] = ()
    reason: str = "no_match"
    additional_traces: tuple[tuple[PointerHop, ...], ...] = ()

    @property
    def routes(self):
        """All complete routes for this read, sharing one factual outcome."""
        return (self.trace, *self.additional_traces) if self.trace else ()


def _symbol(value):
    """Keep simple labels, never references to arbitrary mutable user objects."""
    if value is None or type(value) in (str, bool, int) or type(value) is float and isfinite(value):
        return value
    if type(value) is tuple:
        return [_symbol(item) for item in value]
    return {"type": type(value).__name__}


def _pointer_operations(batch, resolve, rules, control, discovery, actual, study_inputs):
    """Project the factual branch only, using its frozen ballot and staged ledger."""
    fact, addresses = batch.fact, batch.addresses
    symbol = batch.symbol or _symbol
    snapshot, baseline, answer, trials = rules.pending
    step = control.clock if control else None
    events = control.last if control else ()
    cut = len(snapshot.plan.events) if control else 0
    origins = {}
    parents = ()
    for event in events[:cut]:
        op = operation_record(fact, step, event, "forecast", parents)
        yield op
        origins[event.action] = op.ref
        parents = (op.ref,)

    voters = getattr(snapshot, "vote_paths", None)
    ballot = []
    selected = None
    for i, trial in enumerate(snapshot.issued_trials):
        path = trial.path
        action = ("probe" if path in snapshot.recalled else
                  "validate" if path in snapshot.validating else "recall")
        sources = [origins[action]] if action in origins else []
        roots = rules.internal_control.sources.get(path) if control else None
        missing = []
        if control:
            for source in rules.internal_control.path_sources(path):
                address = resolve(source.step)
                if address is None:
                    missing.append((source.step, source.index))
                else:
                    sources.append(address.op("pointer", source.index))
        ref = fact.op("pointer.read", i)
        if path == answer.path:
            selected = i
        voted = path in voters if voters is not None else None
        if voted or path == answer.path:
            ballot.append(ref)
        read = tuple(dict.fromkeys(addresses[h.record] for route in trial.routes for h in route
                                   if h.record in addresses))
        # _settlement works on copies. The live pool still contains exactly
        # the evidence available before this answer, excluding today's hit.
        stat = rules.evidence.get(path)
        prior = None if stat is None else dict(
            hits=stat.hits, misses=stat.misses, improvement=stat.improvement,
            needs_recheck=stat.needs_recheck, bits=stat.bits)
        yield OperationRecord(
            ref, "read", phase="forecast", parents=tuple(dict.fromkeys(sources)),
            reads=tuple((j, j + 1) for j in read), reason=trial.reason,
            layout=path.query_roles or None, version=roots[0].step if roots else None,
            details=dict(step=step, path=asdict(path), voted=voted,
                         operation=action if action in origins else None,
                         prior=prior, min_confirmations=rules.config.min_confirmations,
                         routes=[[dict(asdict(h), frame=addresses.get(h.record)) for h in route]
                                 for route in trial.routes],
                         unavailable_sources=missing, prediction=symbol(trial.value),
                         hit=bool(same_symbol(trial.value, actual))))

    result = OperationRecord(
        fact.op("pointer.answer", 0), "answer", phase="forecast", reason=answer.reason,
        status="skipped" if snapshot.skipped else "executed", parents=(*parents, *ballot),
        details=dict(step=step, skipped=snapshot.skipped, overflow=snapshot.overflow,
                     trials=len(trials), selected=selected, prediction=symbol(answer.value),
                     actual=symbol(actual), baseline=symbol(baseline),
                     hit=bool(same_symbol(answer.value, actual)),
                     baseline_hit=bool(same_symbol(baseline, actual))))
    yield result
    if not control:
        return

    parents = (result.ref,)
    for event in events[cut:]:
        op = operation_record(fact, step, event, "review", parents)
        if event.action == "study":
            from .pointer_conditions import study_record
            op = study_record(op, discovery.study, resolve, rules.config.discovery.condition_window,
                              study_inputs)
        yield op
        parents = (op.ref,)
    study = rules.discovery_state.study
    if study is not None and study.status != "rejected" and discovery.study is not study:
        from .pointer_conditions import condition_record
        yield condition_record(fact, resolve, study, discovery.study, snapshot, result, actual, symbol)
    yield from credit_records(fact, resolve, control, result.ref)


@dataclass
class _Evidence:
    hits: int = 0
    misses: int = 0
    improvement: int = 0
    bits: float = 0.0
    borrowed: tuple[str, ...] = ()
    needs_recheck: bool = False
    usage: TrialWindow = TrialWindow()
    borrowed_origins: tuple[tuple[str, Source], ...] = ()


class _Snapshot:
    """A complete, bounded index. Never claim uniqueness on a partial scan."""

    _collecting = None  # includes history unpickled from earlier checkpoints
    issued_trials = ()
    fact_step = None
    condition_forecast = None
    merge_convergent = False
    query_roles = ""
    projections = None

    def __init__(self, tree, context, config, concepts, policy, learn):
        self.context = context
        self.resolve_width = config.resolve_width
        self.merge_convergent = config.merge_convergent
        self.max_guards_per_hop = config.max_guards_per_hop
        self.guard_budget = config.max_expansions
        self.records = {}
        self.terminal_counts = {}
        self.trial_conditions = {}
        self.proposal_count = 0
        self.contributors = ()
        self.forward = None
        self.known = self.recalled = ()
        self.operand_parents = {}
        self.operand_trials = ()
        self.scanned = 0
        self.associations = {}
        self.assisted = set()
        self.preferred = frozenset()
        self.index = defaultdict(list)
        self.overflow = False
        self.plan = None
        self.validating = ()
        self.complete_ballot = True
        self.alternatives = ()
        self.read_tokens = 0
        self.skipped = tree is None
        root = None if self.skipped else tree.focused_record()
        stack = [] if root is None else [root]
        visited = 0
        left = config.max_tokens
        while stack:
            node = tree.graph.get(stack.pop())
            visited += 1
            if not node.active:
                continue
            if visited + len(stack) + len(node.children) > config.max_nodes:
                self.overflow = True
                break
            stack.extend(reversed(node.children))
            content = tree.content(node)
            if content is None:
                continue
            record = tuple(islice(content, left + 1))
            self.read_tokens += len(record)
            if len(record) > left:
                self.overflow = True
                break
            left -= len(record)
            self.records[node.id] = record
            for pos, token in enumerate(record):
                if token is not None:
                    self.index[token].append((node.id, pos))
        if self.overflow:
            self.records.clear()
            self.index.clear()
        if config.query_binding == "record_order" and not self.overflow and not self.skipped:
            # Use the complete frozen index, not the subset reached by
            # search. Distinguish boolean and numeric keys as edges() does.
            keys = {symbol_key(value) for record in self.records.values()
                    for value in record if value is not None}
            # A scalar may happen to equal a record value on one frame.
            # This must never change a formula's identity or fragment credit.
            self.query_roles = "".join("b" if type(x) is bool else
                                       "n" if isinstance(x, Real) else "k" for x in context)
            linked = tuple(symbol_key(x) in keys for x in context)
            self.projections = {}
            for scalars in ("", "b", "n", "bn"):
                slots = tuple(i for i in range(-len(context), 0)
                              if linked[i] or self.query_roles[i] in scalars)
                signature = "".join(self.query_roles[i] if self.query_roles[i] in scalars else "k"
                                    for i in slots)
                self.projections[signature] = slots
        self.relays = (RelayIndex(self.index, concepts, config.relay_width, config, policy, learn)
                       if config.relay_width and not self.skipped else None)

    def query_slots(self, roles):
        # Filtering a partially visible frame can silently reassign roles.
        # Bind only if the complete original width is accounted for.
        if self.overflow or self.skipped:
            return ()
        if not roles or len(roles) == len(self.context):
            return range(-len(self.context), 0)
        return self.projections.get(roles, ()) if self.projections else ()

    def query_slot(self, rule, offset=None):
        """Map a stored role to the raw query, or abstain on a changed arity."""
        q = rule.query_offset if offset is None else offset
        if not rule.query_roles:
            return q if -q <= len(self.context) else None
        slots = self.query_slots(rule.query_roles)
        return slots[q] if slots else None

    def edges(self, token, offset, used):
        for node, pos in self.index.get(token, ()):
            if node in used:
                continue
            record = self.records[node]
            if 0 <= pos + offset < len(record) and same_symbol(token, record[pos]):
                yield PointerHop(node, pos, pos + offset)

    def continuations(self, token, rule, hop, used):
        if rule.link is not None and rule.link.hop == hop:
            if self.relays is not None:
                for match in self.relays.matches(token, rule.link):
                    yield from self.edges(match, rule.offsets[hop], used)
        else:
            yield from self.edges(token, rule.offsets[hop], used)

    def matches(self, edge, query_offset, delta):
        pos = edge.source + delta
        record = self.records[edge.record]
        return (-query_offset <= len(self.context) and 0 <= pos < len(record)
                and self.context[query_offset] is not None
                and same_symbol(self.context[query_offset], record[pos]))

    def prepare_operands(self, parents):
        # Only definitions backed by previously verified parents qualify.
        # Do not require the parent to apply in this new context.
        for parent in parents:
            for part in nested_operands(parent):
                self.operand_parents.setdefault(part, parent)
        if self.operand_parents:
            self._collecting = {}

    def freeze_operands(self, *, branches=False):
        # Only reuse values actually read before the outcome. An embedded
        # path can be executed inside its parent even after leaving the pool.
        if self._collecting is not None:
            independent = {v.path for v in self.known}
            if branches:
                # Prefer a parent actually resolved on this forecast, even
                # if another definition of the same operand was listed first.
                owners = {}
                for trial in self.known:
                    for part in nested_operands(trial.path):
                        owners.setdefault(part, trial.path)
                self.operand_parents.update(owners)
            self.operand_parents = {p: parent for p, parent in self.operand_parents.items()
                                    if p in self._collecting and p not in independent}
            self.operand_trials = tuple(self._collecting[p] for p in self.operand_parents)
            self._collecting = None

    def resolve(self, rule, *, substitute=None):
        anchor = self.query_slot(rule)
        if anchor is None:
            return None
        token = self.context[anchor]
        guards = tuple((h, self.query_slot(rule, q), d) for h, q, d in rule.guards)
        if any(q is None for _, q, _ in guards):
            return None
        frontier = [(token, {token}, set(), ())]
        for i, offset in enumerate(rule.offsets):
            # An ambiguous intermediate may have only one viable continuation.
            # Never select a winner by silently dropping excess branches.
            following = []
            for current, seen, used, trace in frontier:
                for edge in self.continuations(current, rule, i, used):
                    if not all(self.matches(edge, q, d) for h, q, d in guards if h == i):
                        continue
                    value = self.records[edge.record][edge.target]
                    if value is None or value in seen:
                        continue
                    if len(following) >= self.resolve_width:
                        return None
                    following.append((value, seen | {value}, used | {edge.record},
                                      trace + (edge,)))
            if not following:
                return None
            frontier = following
        value, _, _, trace = frontier[0]
        additional = ()
        if len(frontier) > 1:
            # Only completed routes can converge. Earlier prefixes may differ
            # in which records they can still visit, so retain the width cap
            # and all cycle checks until after the last hop.
            if not self.merge_convergent:
                return None
            slot = (trace[-1].record, trace[-1].target)
            for _, _, _, route in frontier:
                if (route[-1].record, route[-1].target) != slot:
                    return None
            additional = tuple(row[3] for row in frontier[1:])
        collecting = self._collecting is not None and substitute is None
        if substitute is not None:
            # A physical slot can occur on both sides, even under different
            # query anchors. Replace all its reads in a terminal comparison.
            record, position, alternative = substitute
            if (trace[-1].record, trace[-1].target) == (record, position):
                value = alternative
        if rule.formula is not None:
            capture = None
            if collecting and rule.formula.primary is not None:
                def capture(child, result):
                    if child in self.operand_parents:
                        self._collecting[child] = PointerPrediction(result, child, trace, "resolved", additional)
            value = apply_formula(rule.formula, value, self, capture=capture,
                                  substitute=substitute, frame=rule)
            if value is None:
                return None
        prediction = PointerPrediction(value, rule, trace, "resolved", additional)
        if collecting and rule in self.operand_parents:
            self._collecting[rule] = prediction
        return prediction

    def context_matches(self, trial):
        """Compare visible fields aligned at the query anchor, omitting the read.

        Fields can lie on either side of the retrieved slot. Missing query
        fields do not supply evidence. Both outcomes earn authority separately.
        """
        # A positive alignment must hold regardless of record traversal order.
        if not trial.additional_traces:
            return self._aligned(trial.path, trial.trace[0])
        return all(self._aligned(trial.path, route[0]) for route in trial.routes)

    def _aligned(self, path, edge):
        record = self.records[edge.record]
        anchor = edge.source - int(edge.target < edge.source)
        width = path.query_width or len(self.context)
        for q in range(-width, 0):
            value = self.context[self.query_slot(path, q)]
            if value is None:
                continue
            pos = anchor + q - path.query_offset
            pos += int(pos >= edge.target)
            if pos < 0 or pos >= len(record) or not same_symbol(record[pos], value):
                return False
        return True

    def terminal_pool(self, trial, *, uncovered=False):
        """Count matching and eligible slots before the final content lookup.

        Hold the resolved prefix and relative offset fixed. Drop the final
        source and guard equalities, preserving their structural constraints.
        This uniform-slot comparison is a reference model, not a p-value.
        """
        rule = trial.path
        hop = len(trial.trace) - 1
        # A substitute for a shared slot must be eligible for every prefix.
        # Count that slot only once, regardless of the number of routes.
        routes = trial.routes
        used = {e.record for route in routes for e in route[:-1]}
        seen = {self.context[self.query_slot(rule)]}
        seen.update(self.records[e.record][e.target] for route in routes for e in route[:-1])
        delta = rule.offsets[-1]
        guards = [d for h, _, d in rule.guards if h == hop]
        numeric = rule.link is not None and rule.link.hop == hop
        if uncovered and numeric:
            origins = set()
            for route in routes:
                edge = route[-2]
                point = self.records[edge.record][edge.target]
                origins.add(self.relays.fingerprints[self.relays.rows[point]])
            known = set(self.relays.structural_trials.values())
        matches = total = 0
        for node, record in self.records.items():
            if node in used:
                continue
            for pos in range(max(0, -delta), len(record) - max(0, delta)):
                source, value = record[pos], record[pos + delta]
                if source is None or value is None or value in seen:
                    continue
                if numeric and source not in self.relays.rows:
                    continue
                if any(not 0 <= pos + d < len(record) or record[pos + d] is None
                       for d in guards):
                    continue
                if uncovered and numeric:
                    other = self.relays.fingerprints[self.relays.rows[source]]
                    if any(tuple(sorted((origin, other))) in known for origin in origins):
                        continue
                if rule.formula is not None:
                    slot = trial.trace[-1]
                    value = apply_formula(rule.formula, value, self,
                                          substitute=(slot.record, slot.target, value), frame=rule)
                    if value is None:
                        continue
                total += 1
                matches += int(same_symbol(value, trial.value))
        return matches, total

    def _guard_chain(self, hop, edge, alternatives, max_extra):
        """Grow conjunctions without enumerating subsets of shared positions.

        Prefer the test excluding most remaining alternatives. Ties favor
        equal relative distance from the two endpoints. A guard never reads
        the answer slot; the proposal must still resolve on the frozen index.
        """
        remaining = alternatives
        required, extra = [], []
        options = []
        for q in range(-1, -len(self.context) - 1, -1):
            for node, p in self.index.get(self.context[q], ()):
                if node != edge.record or p in (edge.source, edge.target):
                    continue
                options.append((hop, q, p - edge.source))
                if len(options) >= self.guard_budget:
                    break
            if len(options) >= self.guard_budget:
                break
        delta = edge.target - edge.source
        options.sort(key=lambda g: (abs(g[2] - delta - g[1]), -g[1], abs(g[2])))
        while options and len(required) + len(extra) < self.max_guards_per_hop:
            selected = options[0]
            if remaining:
                fewest = len(remaining)
                for g in options:
                    matches = sum(self.matches(e, g[1], g[2]) for e in remaining)
                    if matches < fewest:
                        selected, fewest = g, matches
                        if not fewest:
                            break
                if fewest == len(remaining):
                    break
                required.append(selected)
                remaining = [e for e in remaining if self.matches(e, selected[1], selected[2])]
            elif len(extra) < max_extra:
                extra.append(selected)
            else:
                break
            # Do not count a repeated observation as independent specificity.
            options = [g for g in options if g[1] != selected[1] and g[2] != selected[2]]
        return required, extra

    def generalize(self, query_offset, trace, max_specializations, link=None):
        """Try shared context both for disambiguation and for applicability."""
        used, offsets, guards, optional = set(), [], [], []
        for i, edge in enumerate(trace):
            record = self.records[edge.record]
            delta = edge.target - edge.source
            offsets.append(delta)
            if link is not None and link.hop == i:
                previous = trace[i-1]
                point = self.records[previous.record][previous.target]
                sources = self.relays.matches(point, link)
            else:
                sources = (record[edge.source],)
            alternatives = [e for source in sources
                            for e in self.edges(source, delta, used) if e != edge]
            if self.max_guards_per_hop > 1:
                required, extra = self._guard_chain(
                    i, edge, alternatives, max_specializations - len(optional))
                guards.extend(required)
                optional.extend(extra)
                used.add(edge.record)
                continue
            shared = (
                (i, q, p - edge.source)
                for q in range(-1, -len(self.context) - 1, -1)
                for p, value in enumerate(record)
                if p not in (edge.source, edge.target) and value is not None
                and same_symbol(self.context[q], value)
                and not any(self.matches(e, q, p - edge.source) for e in alternatives)
            )
            if alternatives:
                guard = next(shared, None)
                if guard is not None:
                    guards.append(guard)
            elif len(optional) < max_specializations:
                # A unique route can still answer only some queries. Validate
                # the general and conditioned hypotheses independently.
                optional.extend(islice(shared, max_specializations - len(optional)))
            used.add(edge.record)
        if self.max_guards_per_hop > 1:
            # The same conjunction can be discovered in a different order
            # on another record. It must still share one evidence history.
            guards.sort()
        yield PointerPath(query_offset, tuple(offsets), tuple(guards), link, query_roles=self.query_roles)
        for guard in optional:
            # In multi-guard mode extend the previous hypothesis. Each
            # specialization is still a separate path with its own evidence.
            if self.max_guards_per_hop > 1:
                guards.append(guard)
                variant = guards
            else:
                variant = [*guards, guard]
            yield PointerPath(query_offset, tuple(offsets), tuple(sorted(variant)), link,
                              query_roles=self.query_roles)


@dataclass(frozen=True)
class _Walk:
    query: int
    values: tuple
    trace: tuple[PointerHop, ...] = ()


def _extensions(snapshot, walks, alignment):
    """Yield one item per inspected slot. Even a rejected slot costs budget."""
    for walk in walks:
        for node, pos in snapshot.index.get(walk.values[-1], ()):
            if any(edge.record == node for edge in walk.trace):
                continue
            if alignment is not None:
                # On a single hop, each query position visits each occurrence
                # once. Equal shifts imply agreement at the same relative
                # offsets. Reuse the scan instead of rescanning long contexts.
                alignment[node, pos - walk.query] += 1
            for target, value in enumerate(snapshot.records[node]):
                if value is None or value in walk.values:
                    yield None
                    continue
                edge = PointerHop(node, pos, target)
                yield _Walk(walk.query, walk.values + (value,), walk.trace + (edge,))


def _query_groups(snapshot, walks, *, ignore_edges=False):
    """Group by original query position even after several hops."""
    groups = defaultdict(list)
    for walk in walks:
        groups[walk.query].append(walk)
    # If the budget is too small for a complete round, prefer rarer anchors.
    return sorted(groups.values(), key=lambda g: (
        0. if ignore_edges else -getattr(snapshot, "associations", {}).get(g[0].query, 0.),
        len(snapshot.index[g[0].values[0]]), -g[0].query,
    ))


def _round_robin(groups):
    from collections import deque

    pending = deque(map(iter, groups))
    while pending:
        group = pending.popleft()
        try:
            item = next(group)
        except StopIteration:
            continue
        yield item
        pending.append(group)


def _fronts(snapshot, starts, depth, cfg, allowance):
    """Keep several explanations for the same value, including rare bridges."""
    current = starts
    layers = [current]
    balanced = cfg.balanced_frontier and len(starts) > 1
    # Multi-hop proposals still need bridge tokens that occur in other records.
    alignment = defaultdict(int) if cfg.context_priority and cfg.max_hops == 1 else None
    associations = getattr(snapshot, "associations", {})
    preferred = getattr(snapshot, "preferred", ())
    for _ in range(depth):
        if balanced:
            groups = _query_groups(snapshot, current)
            steps = _round_robin(_extensions(snapshot, group, alignment) for group in groups)
        else:
            steps = _extensions(snapshot, current, alignment)
        candidates = []
        for trial in islice(steps, allowance):
            allowance -= 1
            if trial is not None:
                candidates.append(trial)
        # Prefer a usable bridge over a dead end or a very frequent hub.
        def priority(walk, edges=associations):
            freq = len(snapshot.index[walk.values[-1]])
            edge = walk.trace[0]
            preference = ()
            if edges or preferred:
                reuse = (walk.query, edge.target - edge.source) in preferred
                preference = (-edges.get(walk.query, 0.), not reuse)
            if alignment is not None:
                support = alignment[edge.record, edge.source - walk.query]
                return (-support, *preference, abs(edge.target - edge.source), freq == 1, freq, -walk.query)
            return (*preference, freq == 1, freq, -walk.query)

        if balanced:
            groups = _query_groups(snapshot, candidates)
            beam = _round_robin(sorted(group, key=priority) for group in groups)
            current = list(islice(beam, cfg.beam))
        else:
            current = sorted(candidates, key=priority)[:cfg.beam]
        if (associations and getattr(snapshot, "plan", None) and len(layers) == 1
                and candidates and starts[0].query < 0 and allowance and len(candidates) > cfg.beam):
            # Only claim an edge changed the first cut if the expansion was
            # complete. Reorder the same candidates, without another lookup.
            if balanced:
                plain = _query_groups(snapshot, candidates, ignore_edges=True)
                unassisted = _round_robin(sorted(group, key=priority) for group in plain)
            else:
                unassisted = sorted(candidates, key=lambda w: priority(w, {}))

            def anchor(w):
                edge = w.trace[0]
                return w.query, edge.target - edge.source

            snapshot.assisted.update(set(map(anchor, current)) -
                                     set(map(anchor, islice(unassisted, cfg.beam))))
        layers.append(current)
        if not current or not allowance:
            break
    return layers


def _meetings(forward, reverse, snapshot, cfg):
    relays = snapshot.relays
    multi = relays and relays.session and relays.policy.control.config.goal_limit > 1
    routes = {}
    stored = 0
    # Keep the original balanced split for exact matches. With a computed
    # join, either side may have more hops than the other.
    for length in range(1, cfg.max_hops + 1):
        middle = (length + 1) // 2
        splits = [middle]
        if snapshot.relays is not None:
            splits.extend(i for i in range(1, length) if i != middle)
        for left in splits:
            right = length - left
            if left >= len(forward) or right >= len(reverse):
                continue
            for a in forward[left]:
                for b in reverse[right]:
                    equal = same_symbol(a.values[-1], b.values[-1])
                    if equal and left != middle:
                        continue
                    if not equal and (not right or snapshot.relays is None):
                        continue
                    if set(a.values[:-1] if equal else a.values).intersection(b.values):
                        continue
                    trace = a.trace + tuple(e.reverse() for e in reversed(b.trace))
                    if len({e.record for e in trace}) != length:
                        continue
                    if equal:
                        yield a.query, trace, None
                    elif multi:
                        i = relays.rows.get(a.values[-1])
                        j = relays.rows.get(b.values[-1])
                        if i is not None and j is not None and stored < cfg.max_expansions:
                            routes.setdefault((i, j), []).append((a.query, trace, left))
                            stored += 1
                    else:
                        for link in snapshot.relays.links(a.values[-1], b.values[-1], left):
                            yield a.query, trace, link
    if routes:
        yield from relays.compete(routes)


def _forward(snapshot, cfg):
    if snapshot.forward is not None:
        return snapshot.forward
    starts = [_Walk(q, (snapshot.context[q],))
              for q in range(-1, -len(snapshot.context) - 1, -1)
              if snapshot.context[q] in snapshot.index]
    if not starts:
        return []
    if getattr(snapshot, "associations", None):
        starts.sort(key=lambda w: -snapshot.associations.get(w.query, 0.))
    reverse_budget = cfg.max_expansions // 2 if cfg.max_hops > 1 else 0
    extra = cfg.max_hops - 1 if snapshot.relays is not None else 0
    snapshot.forward = _fronts(snapshot, starts, max(extra, (cfg.max_hops + 1) // 2),
                               cfg, cfg.max_expansions - reverse_budget)
    return snapshot.forward


def _propose(snapshot, actual, cfg):
    if actual not in snapshot.index:
        return
    forward = _forward(snapshot, cfg)
    if not forward:
        return
    reverse_budget = cfg.max_expansions // 2 if cfg.max_hops > 1 else 0
    extra = cfg.max_hops - 1 if snapshot.relays is not None else 0
    reverse = _fronts(snapshot, [_Walk(0, (actual,))], max(extra, cfg.max_hops // 2),
                      cfg, reverse_budget)
    seen = set()
    for query, trace, link in _meetings(forward, reverse, snapshot, cfg):
        for rule in snapshot.generalize(query, trace, cfg.max_specializations, link):
            if rule in seen:
                continue
            seen.add(rule)
            # Verify executability without giving resolve the goal.
            trial = snapshot.resolve(rule)
            if trial is not None and same_symbol(trial.value, actual):
                if link and snapshot.relays.session:
                    index = snapshot.relays
                    # A shared answer may conceal a deeper join. Spend the
                    # existing budget on discovery until we have probes to test.
                    diverse = cfg.structure_search != "standard" and link.hop == len(trace) - 1
                    if (not index.session.solved and index.anchors
                            and (diverse or not any(index.structural_trials.values()))):
                        same, total = snapshot.terminal_pool(trial)
                        index.session.solved = same < total
                        if diverse and not index.session.solved:
                            index.session.solved = not snapshot.terminal_pool(trial, uncovered=True)[1]
                    else:
                        index.session.solved = True
                yield rule
            if len(seen) >= cfg.beam:
                return


def _extend_known(snapshot, demand, cfg):
    """Join a previously verified read with another record in the same view."""
    targets = snapshot.index.get(demand.actual, ())
    if not targets:
        return
    remaining = cfg.discovery.combinations
    for trial in snapshot.known:
        parent = trial.path
        if (parent.formula is not None or len(trial.trace) >= cfg.max_hops
                or same_symbol(trial.value, demand.actual)):
            continue
        used = {edge.record for edge in trial.trace}
        for route in trial.additional_traces:
            # A continuation needs one usable prefix. Full resolution checks
            # the proposed extension again before it can become a candidate.
            used.intersection_update(edge.record for edge in route)
        for node, pos in snapshot.index.get(trial.value, ()):
            if node in used:
                continue
            for record, target in targets:
                if not remaining:
                    return
                remaining -= 1
                if record == node and target != pos:
                    yield replace(parent, offsets=(*parent.offsets, target - pos))


def _operands(snapshot, cfg):
    """Resolve each primary read without using the observed target."""
    seen = set()
    for known in snapshot.known:
        if known.path.formula is None:
            seen.add(known.path)
            yield known
    walks = chain.from_iterable(_forward(snapshot, cfg)[1:])
    for walk in islice(walks, cfg.discovery.combinations):
        path = next(snapshot.generalize(walk.query, walk.trace, 0))
        if path not in seen:
            seen.add(path)
            trial = snapshot.resolve(path)
            if trial is not None:
                yield trial


def _discover(snapshot, demand, cfg, state, *, plan=None, control=None, fresh=None):
    options = cfg.discovery
    ordinary = _propose(snapshot, demand.actual, cfg)
    if options is None:
        yield from ordinary
        return

    def replay(paths, kind):
        for path in paths:
            trial = snapshot.resolve(path)
            if trial is not None and same_symbol(trial.value, demand.actual):
                state.stats[kind] += 1
                yield path

    groups = {"search": ordinary}
    if snapshot.known and cfg.max_hops > 1:
        groups["extend"] = replay(_extend_known(snapshot, demand, cfg), "extended")
    if options.operators:
        extra = {}
        if options.recursive_subgoals or options.branch_composition:
            extra.update(recursive_subgoals=options.recursive_subgoals, stats=state.stats, fresh=fresh)
        if options.branch_composition:
            extra["branch_composition"] = True
        formulas = derive(snapshot, demand, _operands(snapshot, cfg),
                          state.formula_operands(snapshot, options),
                          options.operators, options.combinations, options.depth, **extra)
        groups["derive"] = replay(formulas, "derived")
    seen = set()
    if plan is not None:
        # A literal read cannot produce a value absent from the frozen view.
        # Never exclude a formula on that basis.
        visible = demand.actual in snapshot.index
        if not visible:
            groups.pop("search")
            groups.pop("extend", None)
        while groups and len(seen) < cfg.beam:
            ctx = (int(visible), int(bool(snapshot.known)), int(bool(seen)))
            action = plan.choose(control, groups, ctx)
            if action is None:
                break
            # Split the remaining cap across the still feasible operators.
            quota = max(1, (cfg.beam - len(seen)) // len(groups))
            before = state.stats["derive_work"]
            batch = list(islice(groups.pop(action), quota))
            if action == "derive" and (options.recursive_subgoals or options.branch_composition):
                plan.finish(state.stats["derive_work"] - before, options.combinations, batch)
            else:
                plan.finish(len(batch), cfg.beam, batch)
            for path in batch:
                if path not in seen:
                    seen.add(path)
                    plan.producers[path] = action
                    yield path
        return
    for path in _round_robin(groups.values()):
        if path not in seen:
            seen.add(path)
            yield path
            if len(seen) >= cfg.beam:
                return


def _weight(path, stat):
    prec = (stat.hits + 0.5) / (stat.hits + stat.misses + 1.0)
    return prec * (1.0 + 0.15 * len(path.guards))


def _arbitrate(ballot, weights):
    """The same decision on live values and historical equality classes."""
    by_value = defaultdict(list)
    for item in ballot:
        by_value[item[1]].append(item)
    scored = []
    for group in by_value.values():
        best = max(group, key=lambda v: (weights[v[0]], -len(v[0].offsets)))
        scored.append((weights[best[0]], sum(weights[v[0]] for v in group),
                       -len(best[0].offsets), best))
    scored.sort(key=lambda x: x[:3], reverse=True)
    if len(scored) >= 2 and all(abs(scored[0][i] - scored[1][i]) <= 1e-6 for i in (0, 1)):
        return None
    return scored[0][3]


@lru_cache(maxsize=8)
def _usage_plan(eligible, step, config, unopposed):
    """Cache only immutable inputs, without retaining controllers or records."""
    weights = {p: w for p, _, w in eligible}
    windows = ((p, history) for p, history, _ in eligible)
    return review_usage(windows, step=step, width=config.evaluation_window,
                        conditional=config.evaluation == "conditional",
                        unopposed=unopposed, confirmations=config.min_confirmations,
                        arbitrate=(lambda votes: _arbitrate(votes, weights))
                        if config.reliability_arbitration else None,
                        independent=config.evaluation == "paired")


class PointerSearch:
    """Online path proposals with separate prequential validation and use."""

    def __init__(self, config, max_rules, *, window=None):
        if not isinstance(config, PointerSearchConfig):
            raise TypeError("expected PointerSearchConfig")
        if type(max_rules) is not int or max_rules < 1:
            raise ValueError("max_rules must be a positive integer")
        if window is not None and (type(window) is not int or window < 1):
            raise ValueError("window must be a positive integer or None")
        if window is not None and config.window is not None and window != config.window:
            raise ValueError("window does not match PointerSearchConfig.window")
        self.config = config
        self.window = config.window if window is None else window
        self.max_rules = max_rules
        self.evidence = {}
        self.discovery_state = DiscoveryState()
        self.discovery_binding = None
        options = config.discovery
        self.internal_control = (InternalControl(options.control)
                                 if options and options.control else None)
        self.retention = (PointerRetention.create(options.retention)
                          if options and options.retention else None)
        self._usage_step = 0
        # Evicted paths retain statistics only, never a vote or a live graph root.
        self.evidence_archive: dict[PointerPath, _Evidence] = {}
        self.concepts = ConceptGraph()
        self.structure = (StructuralMemory(config.structure_width, config.structure_confirmations,
                                           max_rules, config.reuse_window, config.structure_search)
                          if config.structure_width else None)
        self.relay_policy = RelayPolicy(config.relay_control)
        self.pending = None

    def _slice_context(self, context):
        context = tuple(context)
        if self.window is None:
            return context
        return context[-self.window:]

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("_usage_step", 0)
        self.__dict__.setdefault("evidence_archive", {})
        self.__dict__.setdefault("discovery_state", DiscoveryState())
        self.__dict__.setdefault("discovery_binding", None)
        self.__dict__.setdefault("internal_control", None)
        self.__dict__.setdefault("retention", None)

    @property
    def discovery_stats(self):
        return dict(self.discovery_state.stats)

    def audit_condition(self, tree, context):
        """Independent diagnostic read. Never adds a vote or updates any policy."""
        study = self.discovery_state.study
        if study is None or study.status != "supported":
            return None
        view = _Snapshot(tree, self._slice_context(context), self.config,
                         self.concepts, self.relay_policy, False)
        result = study.predict(view, independent=True)
        return result[0] if result is not None else None

    @staticmethod
    def _path_window(path):
        needed = max(-path.query_offset, path.query_width)
        for _, query_offset, _ in path.guards:
            needed = max(needed, -query_offset)
        return max(needed, formula_window(path.formula))

    def _check_window(self):
        if self.window is None:
            return
        needed = max((self._path_window(path) for path in self.evidence), default=1)
        if needed > self.window:
            raise ValueError(
                f"pointer rules require context window {needed}, configured {self.window}"
            )

    def bind_associations(self, bank, node_ids):
        control = self.relay_policy.control
        if control is None:
            raise ValueError("enable relay_control to bind a node graph")
        control.bind(bank, node_ids, self.config.relay_width)

    def bind_discovery_associations(self, bank, node_ids):
        if self.config.discovery is None:
            raise ValueError("enable discovery to bind associations")
        self.discovery_binding = DiscoveryAssociations(bank, node_ids)

    def reuse_retention_policy(self, source):
        """Transfer completed comparisons only, keeping pools and open trials local."""
        if self.retention is None or not isinstance(source, PointerRetention):
            raise ValueError("both learners require retention")
        if (self.pending is not None or self.retention.active is not None
                or self.retention.following is not None):
            raise RuntimeError("cannot replace a policy during a pending decision")
        cfg = self.retention.config
        if (cfg.horizon != source.config.horizon or cfg.capacity != source.config.capacity
                or cfg.seed != source.config.seed or cfg.defer != source.config.defer
                or self.retention.policy.names != source.policy.names
                or self.retention.policy.kinds != source.policy.kinds):
            raise ValueError("incompatible retention feedback or model configuration")
        # Corrections belong to the transferred direct policy. If the source
        # never learned any, discard stale corrections from the destination.
        values = self.retention
        if cfg.lookahead != "off":
            values = source if source.successor is not None else PointerRetention.create(cfg)
        improver = evaluator = None
        if cfg.improvement != "off":
            fresh = PointerRetention.create(cfg)
            improver, evaluator = fresh.improver, fresh.evaluator
            old, new = source.config.evaluation, cfg.evaluation
            compatible = (source.improver is not None and source.improver.window == cfg.min_pairs
                          and (cfg.lookahead == "live") == (source.config.lookahead == "live"))
            if compatible:
                same_schedule = old and new and (old.ages, old.followup) == (new.ages, new.followup)
                if same_schedule:
                    evaluator = copy(source.evaluator)
                    evaluator.config = new
                # A fixed-window head and an adaptively credited head train
                # on different targets, even when the comparison lock matches.
                old_fixed = old is None or old.mode == "shadow"
                new_fixed = new is None or new.mode == "shadow"
                if (old_fixed and new_fixed) or (not old_fixed and not new_fixed and same_schedule):
                    improver = source.improver
        self.retention = replace(self.retention, policy=source.policy, review_policy=source.review_policy,
                                 successor=values.successor, review_successor=values.review_successor,
                                 improver=improver, evaluator=evaluator, last_evaluation=None,
                                 last=None, last_review=None, last_reason=None)

    def verified(self, path, evidence=None):
        stat = (self.evidence if evidence is None else evidence)[path]
        if stat.needs_recheck:
            return False
        if self.config.min_precision > 0.0:
            total = stat.hits + stat.misses
            if total <= 0 or (stat.hits / total) < self.config.min_precision:
                return False
        # In layered modes this is eligibility as knowledge. Authority to
        # change a forecast is reviewed separately for the current situation.
        return (stat.hits - stat.misses >= self.config.min_confirmations
                and (self.config.evaluation != "individual" or stat.improvement > 0)
                and (not self.config.min_evidence_bits
                     or stat.bits >= self.config.min_evidence_bits))

    def usage_review(self, *, unopposed=False):
        """Read-only marginal gains by (path, condition) for the current pool."""
        if self.config.evaluation == "individual":
            return {}
        return dict(self._review(self.evidence, self._usage_step, unopposed))

    def _review(self, evidence, step, unopposed):
        eligible = tuple((p, s.usage, _weight(p, s)) for p, s in evidence.items()
                         if self.verified(p, evidence))
        return _usage_plan(eligible, step, self.config, unopposed)

    def _arbitrate_votes(self, votes):
        """Reliability-weighted arbitration across conflicting verified pointer votes."""
        weights = {v.path: _weight(v.path, self.evidence[v.path]) for v in votes}
        winner = _arbitrate(((v.path, symbol_key(v.value), v) for v in votes), weights)
        return winner[2] if winner is not None else None

    def _vote_contributors(self, snapshot, votes, result):
        """Identify necessary operands using only the frozen, pre-feedback votes."""
        support = [v for v in votes if same_symbol(v.value, result.value)]
        if len(support) == len(votes):
            # Unanimous votes change only if all paths are removed.
            needed = set(self.evidence[result.path].borrowed)
            for v in support:
                needed.intersection_update(self.evidence[v.path].borrowed)
        else:
            # Re-arbitrate without each operand, including any opposing paths
            # using it. A tie falls back to the already distinct baseline.
            needed = set()
            roots = {k for v in support for k in self.evidence[v.path].borrowed}
            for root in roots:
                remaining = [v for v in votes if root not in self.evidence[v.path].borrowed]
                other = self._arbitrate_votes(remaining) if remaining else None
                if other is None or not same_symbol(other.value, result.value):
                    needed.add(root)
        if needed:
            counts = snapshot.terminal_counts
            for v in support:
                same, total = counts[v.path] if v.path in counts else snapshot.terminal_pool(v)
                if not 0 < same < total:
                    return ()
        return tuple(sorted(needed))

    def _choose_reads(self, snapshot, authorized, learn):
        # Every path begins at a literal anchor, including relay paths.
        plan = snapshot.plan
        feasible = [p for p in self.evidence
                    if self._path_window(p) <= len(snapshot.context)
                    and (slot := snapshot.query_slot(p)) is not None
                    and snapshot.context[slot] in snapshot.index]
        serving = [p for p in feasible if p in authorized]
        work = snapshot.read_tokens + len(serving)
        plan.finish(work, self.config.max_tokens + self.max_rules, serving)
        if learn and len(serving) < len(feasible):
            ctx = (int(bool(serving)), int(bool(self.discovery_state.waiting)))
            if plan.choose(self.internal_control, ("validate",), ctx):
                extra = [p for p in feasible if p not in authorized]
                plan.finish(len(extra), self.max_rules, extra)
                snapshot.validating = tuple(extra)
                return feasible
            # Re-review could authorize an unresolved substitute. Withhold
            # delayed attribution when the corresponding vote is unknown.
            snapshot.complete_ballot = not any(
                self.verified(p) for p in feasible if p not in authorized)
        return serving

    def _resolve_votes(self, votes, baseline):
        if not votes:
            return PointerPrediction(baseline)
        if len({symbol_key(v.value) for v in votes}) == 1:
            return min(votes, key=lambda v: len(v.trace))
        if self.config.reliability_arbitration:
            winner = self._arbitrate_votes(votes)
            if winner is not None:
                return replace(winner, reason="arbitrated")
        return PointerPrediction(baseline, reason="conflict")

    def _without_source(self, snapshot, baseline, votes, excluded):
        # One operation may have produced several interchangeable paths.
        # Recheck authority without the whole group on pre-outcome votes.
        if self.config.evaluation == "individual":
            remaining = [v for v in votes if v.path not in excluded]
        else:
            others = {p: s for p, s in self.evidence.items() if p not in excluded}
            review = dict(self._review(others, self._usage_step, baseline is None))
            remaining = []
            for v in snapshot.known:
                permit = review.get((v.path, snapshot.trial_conditions[v.path]))
                if permit and permit.admitted:
                    remaining.append(v)
        return self._resolve_votes(remaining, baseline).value

    def _alternatives(self, snapshot, baseline, votes, winner):
        control = self.internal_control
        # Removing an earlier discovery removes every dependent path, not
        # only the selected child. Structural seeds must also have been
        # necessary to the vote on a discriminating set of terminals.
        def origins(p):
            refs = control.path_sources(p)
            if self.evidence[p].borrowed_origins:
                refs += tuple(ref for root, ref in self.evidence[p].borrowed_origins
                              if root in snapshot.contributors)
            return refs

        sources = {p: origins(p) for p in self.evidence}
        groups = defaultdict(list)
        for source in dict.fromkeys(sources[winner]):
            excluded = frozenset(p for p, refs in sources.items() if source in refs)
            groups[excluded].append(source)
        return tuple((tuple(refs), self._without_source(snapshot, baseline, votes, excluded))
                     for excluded, refs in groups.items())

    def forecast(self, tree, context, *, baseline=None, learn=False, trace=None, record_reads=False):
        """Optionally expose pre-feedback votes and enable settlement diagnostics.

        The caller owns trace. It is never attached to a saved model or history.
        After a successful settlement the original pending snapshot also exposes
        proposals (including immediate losses) and history-displaced paths.
        """
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous forecast first")
        self._check_window()
        context = self._slice_context(context)
        preview = None
        followup = ()
        trial_pair = self.retention.active if learn and self.retention is not None else None
        following = self.retention.following if learn and self.retention is not None else None
        if following is not None:
            # Both continuations are private. In particular, later decisions
            # on the live pool must not become evidence for the older swap.
            followup = (isolated_branch(following.factual or self, bindings=self),
                        isolated_branch(following.shadow, bindings=self))
            for branch in followup:
                if tree is not None:
                    tree = PairedRead(tree)
                branch.forecast(tree, context, baseline=baseline, learn=True)
        if trial_pair is not None and trial_pair.shadow is not None:
            preview = isolated_branch(trial_pair.shadow, bindings=self)
            if tree is not None:
                tree = PairedRead(tree)
            preview.forecast(tree, context, baseline=baseline, learn=True)
        layered = self.config.evaluation != "individual"
        review = None
        control = self.internal_control
        plan = control.plan(learn) if control else None
        record_reads = learn and (record_reads or (control is not None and control.provenance is not None))
        paths = self.evidence
        if plan:
            if layered:
                review = self.usage_review(unopposed=baseline is None)
                authorized = {p for (p, _), u in review.items() if u.admitted}
            else:
                authorized = {p for p in paths if self.verified(p)}
            available = {p for p in authorized if self._path_window(p) <= len(context)}
            ctx = (int(baseline is None), int(bool(available)))
            # An authorized path may never have had a chance to vote yet.
            # Use one observation's worth of its measured validation gain
            # as an initial estimate, without paying any extra credit.
            prior = None
            if available:
                if layered:
                    net = sum(u.extra_wins - u.extra_losses for (p, _), u in review.items()
                              if p in available and u.admitted)
                else:
                    net = sum(self.evidence[p].improvement for p in available)
                prior = net / sum(self.evidence[p].hits + self.evidence[p].misses for p in available)
            if not plan.choose(control, ("recall",), ctx, prior=prior):
                tree = None
        snapshot = _Snapshot(tree, context, self.config, self.concepts, self.relay_policy, learn)
        if preview is not None:
            snapshot.retention_preview = preview
        if followup:
            snapshot.retention_followup = followup
        snapshot.plan = plan
        if trace is not None:
            trace["votes"] = ()
            if self.config.query_binding == "record_order":
                trace["query_bindings"] = {
                    roles: tuple(snapshot.query_slots(roles)) or None
                    for roles in {p.query_roles for p in paths if p.query_roles}
                }
            if learn:
                snapshot.audit = True
        if plan:
            if learn and plan.config.records_facts:
                snapshot.fact_step = plan.step
            if snapshot.skipped:
                result = PointerPrediction(baseline, reason=plan.events[-1].reason)
                if learn:
                    self.pending = snapshot, baseline, result, {}
                return result
            paths = self._choose_reads(snapshot, authorized, learn)
        discovery = self.config.discovery if learn else None
        known = []
        if discovery:
            if self.discovery_binding is not None and not snapshot.overflow and (
                    not plan or plan.choose(control, ("associate",), (int(bool(paths)),))):
                snapshot.associations = self.discovery_binding.scores(snapshot)
                if plan:
                    plan.finish(len(snapshot.associations), len(context))
            verified = [p for p in self.evidence if self.verified(p)]
            snapshot.preferred = frozenset((slot, p.offsets[0]) for p in verified
                                           if (slot := snapshot.query_slot(p)) is not None)
            if discovery.operators:
                snapshot.prepare_operands(verified)
        if learn and self.structure and not (plan and plan.events[-1].action == "stop"):
            index = snapshot.relays
            anchors = tuple(dict.fromkeys(
                index.rows[w.values[-1]] for layer in _forward(snapshot, self.config)[1:]
                for w in layer if w.values[-1] in index.rows))
            self.structure.inspect(index, anchors)
        votes, trials = [], {}
        issued = [] if record_reads or snapshot.fact_step is not None else None
        for path in paths:
            active = self.verified(path)
            if not active and not learn:
                continue
            trial = snapshot.resolve(path)
            if trial is not None:
                if issued is not None:
                    issued.append(trial)
                if discovery and active:
                    known.append(trial)
                trials[path] = trial.value
                if learn and (self.config.min_evidence_bits or (self.config.relay_beam and path.link)):
                    snapshot.terminal_counts[path] = snapshot.terminal_pool(trial)
                if layered:
                    condition = (snapshot.context_matches(trial)
                                 if self.config.evaluation == "conditional" else None)
                    if learn:
                        snapshot.trial_conditions[path] = condition
                    if active:
                        if review is None:
                            review = self.usage_review(unopposed=baseline is None)
                        permit = review.get((path, condition))
                        active = permit is not None and permit.admitted
                if active:
                    votes.append(trial)
        if discovery:
            snapshot.known = tuple(known)
            snapshot.freeze_operands(branches=discovery.branch_composition)
            free = self.max_rules - len(trials)
            probe = (not plan or (free and self.discovery_state.waiting and not snapshot.overflow
                                  and plan.choose(control, ("probe",), (int(bool(trials)),))))
            previews = self.discovery_state.preview(snapshot, trials, discovery, free) if probe else ()
            if plan and probe:
                plan.finish(snapshot.scanned, discovery.probes, snapshot.recalled)
            for trial in previews:
                if issued is not None:
                    issued.append(trial)
                if self.config.min_evidence_bits:
                    snapshot.terminal_counts[trial.path] = snapshot.terminal_pool(trial)
                if layered:
                    snapshot.trial_conditions[trial.path] = (
                        snapshot.context_matches(trial) if self.config.evaluation == "conditional" else None)
        if issued is not None:
            # The record IDs address *this* frozen index. Keep weak reads
            # and reserve trials without consulting the mutable tree again.
            snapshot.issued_trials = tuple(issued)
            if record_reads:
                snapshot.vote_paths = frozenset(v.path for v in votes)
            study = self.discovery_state.study
            if study is not None and study.status != "rejected":
                condition_trace = {} if record_reads else None
                snapshot.condition_forecast = study.predict(snapshot, trace=condition_trace)
                if record_reads:
                    snapshot.condition_trace = condition_trace
        if trace is not None:
            trace["votes"] = tuple(votes)
        result = (PointerPrediction(baseline, reason="budget") if snapshot.overflow
                  else self._resolve_votes(votes, baseline))
        if learn:
            if (trial_pair is not None and trial_pair.waiting and not snapshot.skipped
                    and not snapshot.overflow and (not plan or (
                        plan.remaining and plan.events[-1].action != "stop"))):
                snapshot.retention_probe = self.retention.probe(snapshot, trials)
            if self.config.reuse_window and result.path and not same_symbol(result.value, baseline):
                snapshot.contributors = self._vote_contributors(snapshot, votes, result)
            if (plan and snapshot.complete_ballot and control.config.delayed and result.path in control.sources
                    and not same_symbol(result.value, baseline)):
                snapshot.alternatives = self._alternatives(snapshot, baseline, votes, result.path)
            self.pending = snapshot, baseline, result, trials
        return result

    def _policy_checkpoint(self):
        policy = self.relay_policy
        control = policy.control
        return (
            dict(policy.credit),
            list(policy.trace),
            policy.evaluations,
            None if control is None else (
                deepcopy(control.effects),
                list(control.trace),
                control.searches,
                deepcopy(control.innovation.history)
                if control.innovation is not None else None,
            ),
        )

    @staticmethod
    def _publish_objects(target, source):
        """Update a mapping in place, preserving identities of existing values."""
        for key in [key for key in target if key not in source]:
            del target[key]
        for key, value in source.items():
            if key in target:
                current = target[key]
                if hasattr(current, "__dict__") and hasattr(value, "__dict__"):
                    current.__dict__.update(value.__dict__)
                else:
                    target[key] = value
            else:
                target[key] = value

    @staticmethod
    def _relay_checkpoint(relays):
        if relays is None:
            return None
        session = relays.session
        session_state = None if session is None else (
            session.remaining, session.solved, session.resolved_pair,
            copy(session.columns) if isinstance(session.columns, dict)
            else session.columns,
            copy(session.shift) if isinstance(session.shift, dict)
            else session.shift,
            session.reopened,
        )
        return (
            relays._private_graph,
            tuple(relays.private_seeds),
            relays.probe_seed,
            list(relays.recall_trace),
            dict(relays.values),
            relays.columns,
            getattr(relays, "exprs", None),
            getattr(relays, "valid", None),
            session_state,
        )

    @staticmethod
    def _restore_relays(relays, state):
        if relays is None or state is None:
            return
        (private_graph, private_seeds, probe_seed, recall_trace, values,
         columns, exprs, valid, session_state) = state
        relays._private_graph = private_graph
        relays.private_seeds = private_seeds
        relays.probe_seed = probe_seed
        relays.recall_trace = recall_trace
        relays.values = values
        relays.columns = columns
        if exprs is not None:
            relays.exprs = exprs
        elif hasattr(relays, "exprs"):
            del relays.exprs
        if valid is not None:
            relays.valid = valid
        elif hasattr(relays, "valid"):
            del relays.valid
        if relays.session is not None and session_state is not None:
            (remaining, solved, resolved_pair, session_columns,
             shift, reopened) = session_state
            relays.session.remaining = remaining
            relays.session.solved = solved
            relays.session.resolved_pair = resolved_pair
            relays.session.columns = session_columns
            relays.session.shift = shift
            relays.session.reopened = reopened

    def _restore_policy(self, checkpoint):
        credit, trace, evaluations, control_state = checkpoint
        policy = self.relay_policy
        policy.credit = credit
        policy.trace = trace
        policy.evaluations = evaluations
        if control_state is None:
            return
        effects, trace, searches, innovation = control_state
        control = policy.control
        control.effects = effects
        control.trace = trace
        control.searches = searches
        if control.innovation is not None:
            control.innovation.history = innovation

    def _prune(self, evidence, usage_step=None, scores=None, recalled=()):
        """Use one rank layout for all combinations of retention and precision."""
        cfg = self.config

        def rank(path):
            stat = evidence[path]
            if stat.needs_recheck and path not in self.evidence:
                # Rediscovery can earn a trial like any new proposal. Previous
                # failures must not prevent even a single new observation.
                return False, 0, 0, 0, 0
            total = stat.hits + stat.misses
            precision = stat.hits / total if total else 1.0
            # An untested candidate always outranks a failed precision check,
            # even if it carries zero information bits and the old rule has many.
            if precision < cfg.min_precision:
                return False, -1, precision, stat.improvement, stat.hits - stat.misses
            if cfg.evidence_retention and stat.bits <= 0:
                return False, -int(stat.bits < 0), 0, 0, stat.bits
            if (self.structure is not None and cfg.min_evidence_bits
                    and not stat.bits and not stat.misses):
                return False, 0, 0, 0, 0
            verified = self.verified(path, evidence)
            quality = precision if verified and cfg.min_precision else 0
            return verified, 0, quality, stat.improvement, stat.hits - stat.misses

        def priority(path):
            # Only untried paths receive a replay tie-breaker.
            stat = evidence[path]
            hint = (0, 0) if stat.hits or stat.misses else scores.get(path, (0, 0))
            return (*rank(path), *hint)

        order = sorted(reversed(evidence), key=priority if scores else rank, reverse=True)
        keep = set(order[:self.max_rules])
        if (cfg.evaluation != "individual" and usage_step is not None
                and all(self.verified(p, evidence) for p in keep)):
            # Knowledge that never earns authority cannot lock all trial slots.
            # Only rotate under pressure; keep dormant concepts otherwise.
            admitted = {path for unopposed in (False, True)
                        for (path, _), item in self._review(evidence, usage_step, unopposed).items()
                        if item.admitted}
            inactive = next((p for p in reversed(order[:self.max_rules]) if p not in admitted), None)
            if inactive is not None:
                keep.remove(inactive)
                keep.add(next((p for p in order[self.max_rules:] if p in admitted),
                              order[self.max_rules]))
        kept = {p: s for p, s in evidence.items() if p in keep}
        return kept, self._retired(evidence, kept, recalled)

    def _retired(self, evidence, keep, recalled):
        # Only store paths that actually received subsequent factual evidence.
        # Stage these changes until the rest of settlement has succeeded.
        retired = {}
        if self.config.evidence_capacity:
            retired = {
                p: replace(s, borrowed=(), borrowed_origins=(), needs_recheck=True)
                for p, s in evidence.items()
                if p not in keep and (p in self.evidence or p in recalled) and (s.hits or s.misses)
            }
        return retired

    def _stage_control(self, plan, snapshot, baseline, result, actual, trials, proposed,
                       evidence, archive, discovery, kept, fresh, reserved=None):
        control = self.internal_control
        gain = int(same_symbol(result.value, actual)) - int(same_symbol(baseline, actual))
        contributors = ()
        if gain:
            contributors = tuple(ref for refs, value in snapshot.alternatives
                                 if same_symbol(value, actual) == same_symbol(baseline, actual)
                                 for ref in refs)

        # Retain the birth and latest factual milestones, never the tree or
        # training rows. A forgotten path that is rediscovered gets a new ID.
        sources = {}
        lineage = {}
        retained = {}
        if control.config.delayed:
            live = evidence.keys() | archive.keys() | set(discovery.waiting)
            if reserved is not None:
                live.add(reserved)
            sources = {p: refs for p, refs in control.sources.items() if p in live}
            lineage = {p: chain for p, chain in control.lineage.items() if p in live}
            known = {t.path for t in snapshot.known}
            # Refresh only on an independent pre-feedback read. The feedback
            # that demoted this version is not evidence in its favour.
            for path, _ in discovery.operands:
                owner = snapshot.operand_parents.get(path)
                if path in known:
                    retained[path] = control.operand_lineage(path, None)
                elif self.config.discovery.branch_composition and owner in known:
                    retained[path] = control.operand_lineage(path, owner)
                else:
                    retained[path] = control.retained_lineage.get(path, ())
            origins = {op.action: plan.origin(op.action) for op in plan.events}
            for p in proposed:
                if p in live and p not in sources:
                    producer = origins[plan.producers[p]]
                    sources[p] = (origins["recall"], producer)
                    if p.formula and (p.formula.primary or isinstance(p.formula.operand, PointerPath)):
                        # A chain stores a fresh prefix. In a tree either
                        # child may instead be a new, independently built term.
                        built = fresh.get(p, 0)
                        if isinstance(built, int):
                            built = frozenset(islice(nested_operands(p), built))
                        lineage[p] = control.bind_operands(p, sources[p], built, known,
                                                           snapshot.operand_parents)
                    if (producer.action == "search" and "associate" in origins
                            and (snapshot.query_slot(p), p.offsets[0]) in snapshot.assisted):
                        sources[p] += (origins["associate"],)
            for action, paths in (("keep", kept), ("probe", snapshot.recalled),
                                  ("validate", snapshot.validating)):
                for p in paths:
                    if p not in sources or (action == "validate" and p not in trials):
                        continue
                    previous = tuple(r for r in sources[p] if r.action != action)
                    sources[p] = (*previous, origins[action])
        fact = None
        if control.config.records_facts:
            issued = snapshot.plan.events
            fact = ForecastFact(plan.step, int(not same_symbol(result.value, actual)),
                                int(not same_symbol(baseline, actual)), snapshot.skipped,
                                snapshot.overflow, len(issued), len(trials),
                                issued[-1].reason if snapshot.plan.stopped else None)
        updated = control.settle(plan, gain, contributors, sources, fact=fact)
        updated.lineage = lineage
        updated.retained_lineage = retained
        return updated

    def settle(
        self, context, actual, *, prediction=None, rule=None, internal_frame=None, provenance=None,
    ) -> tuple[PointerPath, ...]:
        """Settle one factual forecast, publishing all updates atomically."""
        # Stage all branches before publishing any. A failed last branch must
        # leave the factual forecast and every other prediction retryable.
        log = self.internal_control.provenance if self.internal_control else None
        study_inputs = [] if provenance is not None or log is not None else None
        with ExitStack() as stack:
            admitted, control, discovery = stack.enter_context(self._settlement(
                context, actual, prediction=prediction, rule=rule, internal_frame=internal_frame,
                study_inputs=study_inputs,
                pool_ref=provenance.fact.op("pool", 0) if provenance is not None else None))
            snapshot = self.pending[0]
            preview = getattr(snapshot, "retention_preview", None)
            for branch in (*getattr(snapshot, "retention_followup", ()), preview):
                if branch is not None:
                    stack.enter_context(branch._settlement(branch.pending[0].context, actual))
            # Project only once, after every private continuation has staged
            # successfully. A host fact replaces the standalone query stream.
            if provenance is not None or log is not None:
                batch = provenance if provenance is not None else log.collect(control.clock)
                resolve = batch.resolve if provenance is not None else log.fact
                operations = tuple(_pointer_operations(
                    batch, resolve, self, control, discovery, actual, study_inputs))
                if provenance is None:
                    control.provenance = log.appended(control.clock, operations)
                else:
                    if control:
                        batch.bind(control.clock)
                    for op in operations:
                        batch.add(op)
            return admitted

    @contextmanager
    def _settlement(self, context, actual, *, prediction=None, rule=None, internal_frame=None,
                    study_inputs=None, pool_ref=None):
        if self.pending is None:
            raise RuntimeError("a factual forecast is required before settlement")
        snapshot, baseline, result, trials = self.pending
        observed = self._slice_context(context)
        if (len(observed) != len(snapshot.context)
                or any(not same_symbol(x, y) for x, y in zip(observed, snapshot.context))
                or (prediction is not None and not same_symbol(prediction, result.value))
                or (rule is not None and rule != result.path) or actual is None):
            raise ValueError("observation does not match the pending forecast")
        self._check_window()
        policy_checkpoint = self._policy_checkpoint()
        relay_checkpoint = self._relay_checkpoint(snapshot.relays)
        structure_copy = deepcopy(self.structure) if self.structure is not None else None
        conditions = getattr(snapshot, "trial_conditions", {})
        usage_step = self._usage_step + int(bool(conditions))
        options = self.config.discovery
        plan = snapshot.plan.fork() if self.internal_control else None
        if plan:
            plan.begin_review()
        discovery = self.discovery_state.stage() if options else None
        recalled = snapshot.recalled if options else ()
        demand = DiscoveryDemand("next", result.value, actual, int(not same_symbol(actual, result.value)))
        try:
            self.relay_policy.trace = []
            self.relay_policy.evaluations = 0
            if self.relay_policy.control:
                self.relay_policy.control.trace = []
            if self.config.relay_beam and not snapshot.skipped:
                self.relay_policy.observe(self.concepts, trials, actual, snapshot.terminal_counts)
            evidence = {path: copy(stat) for path, stat in self.evidence.items()}
            for path in recalled:
                evidence[path] = _Evidence()
            groups = {}
            for path, value in trials.items():
                stat = evidence.get(path)
                if stat is None:
                    continue
                hit = int(same_symbol(value, actual))
                if hit:
                    stat.needs_recheck = False
                stat.hits += hit
                stat.misses += 1 - hit
                gain = hit - int(same_symbol(baseline, actual))
                stat.improvement += gain
                if path in conditions:
                    stat.usage = stat.usage.record(
                        usage_step, self.config.evaluation_window, gain,
                        bool(conditions[path]), baseline is None,
                        groups.setdefault(symbol_key(value), len(groups)))
                if self.config.min_evidence_bits and path in snapshot.terminal_counts:
                    # Compare an equal mixture of rule and background to the
                    # background alone. A miss halves their likelihood ratio.
                    same, total = snapshot.terminal_counts[path]
                    stat.bits += log2((total + same) / (2 * same)) if hit else -1.0
            proposed = []
            fresh = {}
            if demand.needed and not snapshot.skipped and not (plan and snapshot.overflow):
                if discovery:
                    discovery.stats["demands"] += 1
                params = dict(plan=plan, control=self.internal_control) if plan else {}
                if options and (options.recursive_subgoals or options.branch_composition):
                    params["fresh"] = fresh
                for path in _discover(snapshot, demand, self.config, discovery, **params):
                    if path not in evidence:
                        borrowed = (snapshot.relays.borrowed(path.link.root)
                                    if path.link and self.config.reuse_window else ())
                        locked = ()
                        if borrowed and plan and plan.config.delayed:
                            # Capture the old revision before structural updates or rotation.
                            locked = tuple((k, stat.origin) for k in borrowed
                                           if (stat := self.structure.candidates.get(k))
                                           and stat.promoted and stat.origin is not None)
                        previous = self.evidence_archive.get(path) if self.config.evidence_capacity else None
                        evidence[path] = (replace(previous, borrowed=borrowed, borrowed_origins=locked)
                                          if previous is not None else
                                          _Evidence(borrowed=borrowed, borrowed_origins=locked))
                        proposed.append(path)
            snapshot.proposal_count = len(proposed)
            control = self.relay_policy.control
            if control and control.trace and "stop" not in control.trace[-1]:
                # A proposal limit can close the generator between two yields.
                control.trace.append(dict(stop="beam", remaining=snapshot.relays.session.remaining))
            retired = {}
            scores = {}
            before = evidence
            displaced = ()
            audit = getattr(snapshot, "audit", False)
            if len(evidence) > self.max_rules:
                if discovery:
                    scores = discovery.potential(proposed, snapshot, options)
                evidence, retired = self._prune(evidence, usage_step, scores, recalled)
                if audit and any(gain for gain, _ in scores.values()):
                    # Remove just historical scores, holding association priorities,
                    # the exact candidate batch and pre-pruning evidence fixed.
                    no_history = {p: (0, weight) for p, (_, weight) in scores.items()}
                    alternative, _ = self._prune(before, usage_step, no_history, recalled)
                    displaced = tuple(p for p in alternative if p not in evidence)

            # Pool selection has a separate bounded comparison budget. The
            # original pruning result is also the baseline in paired trials.
            retention = self.retention
            active = retention.active if retention is not None else None
            choice = None
            if retention is not None and (active is None or active.waiting):
                allowed = (len(evidence) == self.max_rules and not snapshot.skipped
                           and not snapshot.overflow and (not plan or (
                               plan.remaining and not plan.stopped)))
                if active is not None:
                    retention = retention.reconsider(self, evidence, snapshot, result, actual, allowed,
                                                     frame=internal_frame, discovery=discovery)
                    choice = retention.active.review
                elif allowed and demand.needed:
                    selected = retention.choose(
                        self, before, evidence, scores, discovery, options,
                        frame=internal_frame,
                    )
                    if selected is not None:
                        retention = retention.start(selected, frame=internal_frame, host=self,
                                                    kept=evidence, discovery=discovery)
                        if not retention.active.waiting:
                            choice = retention.active.choice
                if internal_frame is not None and retention.active is not None:
                    retention.observe_before(internal_frame, self, evidence, discovery,
                                             reviewing=active is not None)

            def finish_pool(evidence, retired, discovery, plan, structure_copy, *, inputs=None):
                kept = ()
                if discovery:
                    untried = [p for p, stat in before.items()
                               if p not in evidence and not stat.hits and not stat.misses]
                    if plan and untried and options.reserve:
                        old = set(discovery.waiting)
                        untried = [p for p in untried if p.link is None and p not in old]
                        if untried and not plan.choose(
                                self.internal_control, ("keep",),
                                (int(len(old) >= options.reserve), int(bool(snapshot.recalled)))):
                            untried = []
                    discovery.rotate(snapshot, options, untried, evidence, actual, trials, scores)
                    if plan and untried and options.reserve:
                        kept = tuple(p for p in discovery.waiting if p not in old)
                        plan.finish(len(kept), min(options.probes, options.reserve), kept)
                    live = ({p for p in evidence if self.verified(p, evidence)}
                            if options.operand_horizon and options.operand_policy == "inactive" else ())
                    discovery.remember(snapshot, demand, options, live=live)
                    if options.condition_window:
                        from .pointer_conditions import review
                        review(discovery, plan, self.internal_control, snapshot,
                               result.value, actual, options, inputs=inputs)
                if structure_copy is not None and not snapshot.skipped:
                    published = {p.link.root for p in evidence
                                 if p.link and self.verified(p, evidence)}
                    origin = (plan.origin("search") if plan and plan.config.delayed
                              and self.config.reuse_window else None)
                    structure_copy.settle(snapshot.relays, snapshot.contributors,
                                          not demand.needed, published, origin=origin)
                concepts = self.concepts
                if self.config.relay_width and not snapshot.skipped:
                    concepts = retained_graph(
                        snapshot.relays.graph, evidence,
                        lambda path: self.verified(path, evidence),
                        structure_copy.candidates if structure_copy else ())
                archive = self.evidence_archive
                if self.config.evidence_capacity and (proposed or recalled or retired or choice):
                    archive = archive.copy()
                    for path in evidence:
                        archive.pop(path, None)
                    archive.update(retired)
                    while len(archive) > self.config.evidence_capacity:
                        del archive[next(iter(archive))]
                next_control = None
                if plan:
                    pending = retention.active if retention is not None else None
                    reserved = pending.choice.action.objects[1] if pending and pending.waiting else None
                    next_control = self._stage_control(
                        plan, snapshot, baseline, result, actual, trials, proposed,
                        evidence, archive, discovery, kept, fresh, reserved)
                    if active and active.waiting and active.sources and choice:
                        candidate = choice.action.objects[1]
                        if candidate in evidence:
                            next_control.sources[candidate] = active.sources
                            if active.lineage:
                                next_control.lineage[candidate] = active.lineage
                return archive, concepts, next_control

            if choice is not None:
                other = isolated_branch(self)
                retention = replace(retention, active=replace(retention.active, shadow=other))
                outgoing, incoming = choice.action.objects
                swapped = evidence.copy()
                del swapped[outgoing]
                # A waiting definition need not have been proposed again.
                # Rechecks retain all archived failures and no new evidence.
                entry = before.get(incoming, self.evidence_archive.get(incoming))
                swapped[incoming] = copy(entry) if entry is not None else _Evidence()
                rejected = self._retired(before, swapped, recalled)
                if retention.active.applied:
                    evidence, swapped = swapped, evidence
                    retired, rejected = rejected, retired
                other._usage_step = usage_step
                other.evidence = {p: copy(s) for p, s in swapped.items()}
                other.discovery_state = discovery.stage()
                other.structure = deepcopy(structure_copy)
                other.evidence_archive, other.concepts, other.internal_control = finish_pool(
                    other.evidence, rejected, other.discovery_state,
                    plan.fork() if plan else None, other.structure)
                other.concepts = deepcopy(other.concepts)
            archive, concepts, next_control = finish_pool(
                evidence, retired, discovery, plan, structure_copy, inputs=study_inputs)
            if next_control and retention and retention.active and retention.active.waiting:
                # Detach the extra definition from the factual control ledger.
                # The normal reserve and archive keep their own sources.
                candidate = retention.active.choice.action.objects[1]
                if candidate not in discovery.waiting and candidate not in archive:
                    pinned = replace(retention.active, sources=next_control.sources.pop(candidate, ()),
                                     lineage=next_control.lineage.pop(candidate, ()))
                    retention = replace(retention, active=pinned)
            if active is not None and not active.waiting:
                retention = self.retention.advance(getattr(snapshot, "retention_preview", None),
                                                   result, actual, host=self)
            if internal_frame is not None and internal_frame.record is not None:
                retention.observe_after(internal_frame, self, evidence, discovery)
                if pool_ref is not None:
                    trial = retention.active
                    retention = replace(retention, active=replace(
                        trial, origins=(*trial.origins, pool_ref)))
            if hasattr(snapshot, "retention_followup"):
                retention = retention.follow(*snapshot.retention_followup, actual)
            if internal_frame is not None and retention is not None and retention.evaluator:
                retention.observe_feedback(internal_frame, self.retention)
            yield tuple(p for p in proposed if p in evidence), next_control, discovery
        except BaseException:
            self._restore_policy(policy_checkpoint)
            self._restore_relays(snapshot.relays, relay_checkpoint)
            raise
        # Publish only after every staged step succeeded. Existing evidence and
        # structural objects are updated in place so callers holding them stay
        # consistent with the published state.
        self.pending = None
        self._usage_step = usage_step
        self.retention = retention
        if discovery:
            self.discovery_state = discovery
        if plan:
            self.internal_control = next_control
        self.evidence_archive = archive
        self._publish_objects(self.evidence, evidence)
        if self.structure is not None and structure_copy is not None:
            self._publish_objects(self.structure.candidates, structure_copy.candidates)
            self.structure.roots = structure_copy.roots
            self.structure.step = structure_copy.step
        if self.config.relay_width:
            self.concepts = concepts
        if audit:
            snapshot.proposals = tuple(proposed)
            snapshot.screen_displaced = displaced
            snapshot.fresh_operands = {
                p: count if isinstance(count, int) else len(count)
                for p in proposed if (count := fresh.get(p))}
            snapshot.fresh_branches = {
                p: fresh[p] for p in snapshot.fresh_operands if isinstance(fresh[p], frozenset)}
