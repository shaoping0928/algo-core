"""Bounded bidirectional induction of relative pointers over a focused subtree.

Only observations available at forecast time enter the index. Co-occurrence
proposes a path, never a transition probability or an external reward.
"""
from __future__ import annotations

from collections import defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain, islice
from math import isfinite, log2

from .concepts import ConceptGraph
from .derived_pointer import PointerFormula, apply_formula, derive, formula_window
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

    def __post_init__(self):
        for name, value in vars(self).items():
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
                        "context_priority"):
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

    def __post_init__(self):
        if self.formula is not None and not isinstance(self.formula, PointerFormula):
            raise ValueError("invalid pointer formula")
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


@dataclass
class _Evidence:
    hits: int = 0
    misses: int = 0
    improvement: int = 0
    bits: float = 0.0
    borrowed: tuple[str, ...] = ()
    needs_recheck: bool = False
    usage: TrialWindow = TrialWindow()


class _Snapshot:
    """A complete, bounded index. Never claim uniqueness on a partial scan."""

    def __init__(self, tree, context, config, concepts, policy, learn):
        self.context = context
        self.resolve_width = config.resolve_width
        self.max_guards_per_hop = config.max_guards_per_hop
        self.guard_budget = config.max_expansions
        self.records = {}
        self.terminal_counts = {}
        self.trial_conditions = {}
        self.proposal_count = 0
        self.contributors = ()
        self.forward = None
        self.known = self.recalled = ()
        self.scanned = 0
        self.associations = {}
        self.preferred = frozenset()
        self.index = defaultdict(list)
        self.overflow = False
        root = tree.focused_record()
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
        self.relays = (RelayIndex(self.index, concepts, config.relay_width, config, policy, learn)
                       if config.relay_width else None)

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

    def resolve(self, rule):
        if -rule.query_offset > len(self.context):
            return None
        token = self.context[rule.query_offset]
        frontier = [(token, {token}, set(), ())]
        for i, offset in enumerate(rule.offsets):
            # An ambiguous intermediate may have only one viable continuation.
            # Never select a winner by silently dropping excess branches.
            following = []
            for current, seen, used, trace in frontier:
                for edge in self.continuations(current, rule, i, used):
                    if not all(self.matches(edge, q, d) for h, q, d in rule.guards if h == i):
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
        if len(frontier) != 1:
            return None
        value, _, _, trace = frontier[0]
        if rule.formula is not None:
            value = apply_formula(rule.formula, value, self)
            if value is None:
                return None
        return PointerPrediction(value, rule, trace, "resolved")

    def context_matches(self, trial):
        """Compare visible fields aligned at the query anchor, omitting the read.

        Fields can lie on either side of the retrieved slot. Missing query
        fields do not supply evidence. Both outcomes earn authority separately.
        """
        edge = trial.trace[0]
        record = self.records[edge.record]
        anchor = edge.source - int(edge.target < edge.source)
        for q, value in enumerate(self.context, -len(self.context)):
            if value is None:
                continue
            pos = anchor + q - trial.path.query_offset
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
        used = {e.record for e in trial.trace[:-1]}
        seen = {self.context[rule.query_offset]}
        seen.update(self.records[e.record][e.target] for e in trial.trace[:-1])
        delta = rule.offsets[-1]
        guards = [d for h, _, d in rule.guards if h == hop]
        numeric = rule.link is not None and rule.link.hop == hop
        if uncovered and numeric:
            edge = trial.trace[-2]
            point = self.records[edge.record][edge.target]
            origin = self.relays.fingerprints[self.relays.rows[point]]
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
                    if tuple(sorted((origin, other))) in known:
                        continue
                if rule.formula is not None:
                    value = apply_formula(rule.formula, value, self)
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
        yield PointerPath(query_offset, tuple(offsets), tuple(guards), link)
        for guard in optional:
            # In multi-guard mode extend the previous hypothesis. Each
            # specialization is still a separate path with its own evidence.
            if self.max_guards_per_hop > 1:
                guards.append(guard)
                variant = guards
            else:
                variant = [*guards, guard]
            yield PointerPath(query_offset, tuple(offsets), tuple(sorted(variant)), link)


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


def _query_groups(snapshot, walks):
    """Group by original query position even after several hops."""
    groups = defaultdict(list)
    for walk in walks:
        groups[walk.query].append(walk)
    # If the budget is too small for a complete round, prefer rarer anchors.
    return sorted(groups.values(), key=lambda g: (
        -getattr(snapshot, "associations", {}).get(g[0].query, 0.),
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
        def priority(walk):
            freq = len(snapshot.index[walk.values[-1]])
            edge = walk.trace[0]
            preference = ()
            if associations or preferred:
                reuse = (walk.query, edge.target - edge.source) in preferred
                preference = (-associations.get(walk.query, 0.), not reuse)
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


def _discover(snapshot, demand, cfg, state):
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

    groups = [ordinary]
    if snapshot.known and cfg.max_hops > 1:
        groups.append(replay(_extend_known(snapshot, demand, cfg), "extended"))
    if options.operators:
        formulas = derive(snapshot, demand, _operands(snapshot, cfg), snapshot.known,
                          options.operators, options.combinations, options.depth)
        groups.append(replay(formulas, "derived"))
    seen = set()
    for path in _round_robin(groups):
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

    @property
    def discovery_stats(self):
        return dict(self.discovery_state.stats)

    @staticmethod
    def _path_window(path):
        needed = -path.query_offset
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
                if same >= total:
                    return ()
        return tuple(sorted(needed))

    def forecast(self, tree, context, *, baseline=None, learn=False):
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous forecast first")
        self._check_window()
        snapshot = _Snapshot(tree, self._slice_context(context), self.config,
                             self.concepts, self.relay_policy, learn)
        discovery = self.config.discovery if learn else None
        known = []
        if discovery:
            if self.discovery_binding is not None:
                snapshot.associations = self.discovery_binding.scores(snapshot)
            snapshot.preferred = frozenset(
                (p.query_offset, p.offsets[0]) for p in self.evidence if self.verified(p))
        if learn and self.structure:
            index = snapshot.relays
            anchors = tuple(dict.fromkeys(
                index.rows[w.values[-1]] for layer in _forward(snapshot, self.config)[1:]
                for w in layer if w.values[-1] in index.rows))
            self.structure.inspect(index, anchors)
        votes, trials = [], {}
        layered = self.config.evaluation != "individual"
        review = None
        for path in self.evidence:
            active = self.verified(path)
            if not active and not learn:
                continue
            trial = snapshot.resolve(path)
            if trial is not None:
                if discovery and active:
                    known.append(trial)
                trials[path] = trial.value
                if learn and self.config.min_evidence_bits:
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
            for trial in self.discovery_state.preview(
                    snapshot, trials, discovery, self.max_rules - len(trials)):
                if self.config.min_evidence_bits:
                    snapshot.terminal_counts[trial.path] = snapshot.terminal_pool(trial)
                if layered:
                    snapshot.trial_conditions[trial.path] = (
                        snapshot.context_matches(trial) if self.config.evaluation == "conditional" else None)
        if snapshot.overflow:
            result = PointerPrediction(baseline, reason="budget")
        elif not votes:
            result = PointerPrediction(baseline)
        elif len({symbol_key(v.value) for v in votes}) != 1:
            if self.config.reliability_arbitration:
                winner = self._arbitrate_votes(votes)
                result = (PointerPrediction(winner.value, winner.path, winner.trace, "arbitrated")
                          if winner is not None else PointerPrediction(baseline, reason="conflict"))
            else:
                result = PointerPrediction(baseline, reason="conflict")
        else:
            result = min(votes, key=lambda v: len(v.trace))
        if learn:
            if self.config.reuse_window and result.path and not same_symbol(result.value, baseline):
                snapshot.contributors = self._vote_contributors(snapshot, votes, result)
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
        # Only store paths that actually received subsequent factual evidence.
        # Stage these changes until the rest of settlement has succeeded.
        retired = {}
        if cfg.evidence_capacity:
            retired = {
                p: replace(s, borrowed=(), needs_recheck=True)
                for p, s in evidence.items()
                if p not in keep and (p in self.evidence or p in recalled) and (s.hits or s.misses)
            }
        return {p: s for p, s in evidence.items() if p in keep}, retired

    def settle(
        self, context, actual, *, prediction=None, rule=None,
    ) -> tuple[PointerPath, ...]:
        """Settle one factual forecast, publishing all updates atomically."""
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
        discovery = self.discovery_state.stage() if options else None
        recalled = snapshot.recalled if options else ()
        demand = DiscoveryDemand("next", result.value, actual, int(not same_symbol(actual, result.value)))
        try:
            self.relay_policy.trace = []
            self.relay_policy.evaluations = 0
            if self.relay_policy.control:
                self.relay_policy.control.trace = []
            if self.config.relay_beam:
                self.relay_policy.observe(self.concepts, trials, actual)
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
                if path in snapshot.terminal_counts:
                    # Compare an equal mixture of rule and background to the
                    # background alone. A miss halves their likelihood ratio.
                    same, total = snapshot.terminal_counts[path]
                    stat.bits += log2((total + same) / (2 * same)) if hit else -1.0
            proposed = []
            if demand.needed:
                if discovery:
                    discovery.stats["demands"] += 1
                for path in _discover(snapshot, demand, self.config, discovery):
                    if path not in evidence:
                        borrowed = (snapshot.relays.borrowed(path.link.root)
                                    if path.link and self.config.reuse_window else ())
                        previous = self.evidence_archive.get(path) if self.config.evidence_capacity else None
                        evidence[path] = (replace(previous, borrowed=borrowed) if previous is not None
                                          else _Evidence(borrowed=borrowed))
                        proposed.append(path)
            snapshot.proposal_count = len(proposed)
            control = self.relay_policy.control
            if control and control.trace and "stop" not in control.trace[-1]:
                # A proposal limit can close the generator between two yields.
                control.trace.append(dict(stop="beam", remaining=snapshot.relays.session.remaining))
            retired = {}
            scores = {}
            before = evidence
            if len(evidence) > self.max_rules:
                if discovery:
                    scores = discovery.potential(proposed, snapshot, options)
                evidence, retired = self._prune(evidence, usage_step, scores, recalled)
            if discovery:
                untried = (p for p, stat in before.items()
                           if p not in evidence and not stat.hits and not stat.misses)
                discovery.rotate(snapshot, options, untried, evidence, actual, trials, scores)
                discovery.remember(snapshot, demand, options)
            if structure_copy is not None:
                published = {p.link.root for p in evidence
                             if p.link and self.verified(p, evidence)}
                structure_copy.settle(snapshot.relays, snapshot.contributors,
                                      not demand.needed, published)
            concepts = self.concepts
            if self.config.relay_width:
                concepts = retained_graph(
                    snapshot.relays.graph, evidence,
                    lambda path: self.verified(path, evidence),
                    structure_copy.candidates if structure_copy else ())
        except Exception:
            self._restore_policy(policy_checkpoint)
            self._restore_relays(snapshot.relays, relay_checkpoint)
            raise
        # Publish only after every staged step succeeded. Existing evidence and
        # structural objects are updated in place so callers holding them stay
        # consistent with the published state.
        self.pending = None
        self._usage_step = usage_step
        if discovery:
            self.discovery_state = discovery
        if self.config.evidence_capacity:
            archive = self.evidence_archive
            for path in chain(proposed, recalled):
                if path in evidence:
                    archive.pop(path, None)
            archive.update(retired)
            while len(archive) > self.config.evidence_capacity:
                del archive[next(iter(archive))]
        self._publish_objects(self.evidence, evidence)
        if self.structure is not None and structure_copy is not None:
            self._publish_objects(self.structure.candidates, structure_copy.candidates)
            self.structure.roots = structure_copy.roots
            self.structure.step = structure_copy.step
        if self.config.relay_width:
            self.concepts = concepts
        return tuple(p for p in proposed if p in self.evidence)
