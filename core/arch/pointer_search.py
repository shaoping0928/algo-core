"""Bounded bidirectional induction of relative pointers over a focused subtree.

Only observations available at forecast time enter the index. Co-occurrence
proposes a path, never a transition probability or an external reward.
"""
from __future__ import annotations

from collections import defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass
from itertools import islice
from math import isfinite, log2

from .concepts import ConceptGraph
from .feature_relay import ConceptLink, RelayIndex, RelayPolicy, retained_graph
from .relay_control import RelayControlConfig
from .relay_structure import StructuralMemory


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

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "window":
                if value is not None and (type(value) is not int or value < 1):
                    raise ValueError("window must be a positive integer or None")
                continue
            if name in ("evidence_retention", "reliability_arbitration"):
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
            minimum = 0 if name in ("max_specializations", "relay_width", "relay_beam",
                                    "structure_width", "reuse_window") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.structure_width and self.relay_control is None:
            raise ValueError("structural observations require the internal search batches")
        if (self.reuse_window or self.structure_search != "standard") and not self.structure_width:
            raise ValueError("reuse and diversity require structural operands")
        if self.evidence_retention and not self.min_evidence_bits:
            raise ValueError("evidence retention needs terminal evidence")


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

    def __post_init__(self):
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


class _Snapshot:
    """A complete, bounded index. Never claim uniqueness on a partial scan."""

    def __init__(self, tree, context, config, concepts, policy, learn):
        self.context = context
        self.resolve_width = config.resolve_width
        self.records = {}
        self.terminal_counts = {}
        self.proposal_count = 0
        self.contributors = ()
        self.forward = None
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
            if 0 <= pos + offset < len(record):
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
                and self.context[query_offset] == record[pos])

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
        return PointerPrediction(value, rule, trace, "resolved")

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
                total += 1
                matches += int(value == trial.value)
        return matches, total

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
            shared = (
                (i, q, p - edge.source)
                for q in range(-1, -len(self.context) - 1, -1)
                for p, value in enumerate(record)
                if p not in (edge.source, edge.target) and value is not None
                and self.context[q] == value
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
        yield PointerPath(query_offset, tuple(offsets), tuple(guards), link)
        for guard in optional:
            yield PointerPath(query_offset, tuple(offsets), tuple(sorted([*guards, guard])), link)


@dataclass(frozen=True)
class _Walk:
    query: int
    values: tuple
    trace: tuple[PointerHop, ...] = ()


def _fronts(snapshot, starts, depth, cfg, allowance):
    """Keep several explanations for the same value, including rare bridges."""
    current = starts
    layers = [current]
    for _ in range(depth):
        candidates = []
        for walk in current:
            for node, pos in snapshot.index.get(walk.values[-1], ()):
                if any(edge.record == node for edge in walk.trace):
                    continue
                for target, value in enumerate(snapshot.records[node]):
                    if not allowance:
                        break
                    allowance -= 1
                    if value is None or value in walk.values:
                        continue
                    edge = PointerHop(node, pos, target)
                    candidates.append(_Walk(walk.query, walk.values + (value,),
                                            walk.trace + (edge,)))
                if not allowance:
                    break
            if not allowance:
                break
        # Prefer a usable bridge over a dead end or a very frequent hub.
        def priority(walk):
            freq = len(snapshot.index[walk.values[-1]])
            return (freq == 1, freq, -walk.query)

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
                    equal = a.values[-1] == b.values[-1]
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
            if trial is not None and trial.value == actual:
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

    @staticmethod
    def _path_window(path):
        needed = -path.query_offset
        for _, query_offset, _ in path.guards:
            needed = max(needed, -query_offset)
        return needed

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

    def verified(self, path, evidence=None):
        stat = (self.evidence if evidence is None else evidence)[path]
        if self.config.min_precision > 0.0:
            total = stat.hits + stat.misses
            if total <= 0 or (stat.hits / total) < self.config.min_precision:
                return False
        return (stat.hits - stat.misses >= self.config.min_confirmations
                and stat.improvement > 0
                and (not self.config.min_evidence_bits
                     or stat.bits >= self.config.min_evidence_bits))

    def _arbitrate_votes(self, votes):
        """Reliability-weighted arbitration across conflicting verified pointer votes."""
        by_value = defaultdict(list)
        for v in votes:
            by_value[v.value].append(v)

        def vote_weight(v):
            stat = self.evidence[v.path]
            prec = (stat.hits + 0.5) / (stat.hits + stat.misses + 1.0)
            spec = 1.0 + 0.15 * len(v.path.guards)
            return prec * spec

        scored = []
        for val, vlist in by_value.items():
            weights = [vote_weight(v) for v in vlist]
            best_i = max(range(len(vlist)), key=lambda i: (weights[i], -len(vlist[i].trace)))
            scored.append((weights[best_i], sum(weights), -len(vlist[best_i].trace), vlist[best_i]))
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        # Require strict separation over the runner-up value; true ties abstain cleanly
        if len(scored) >= 2 and abs(scored[0][0] - scored[1][0]) <= 1e-6 and abs(scored[0][1] - scored[1][1]) <= 1e-6:
            return None
        return scored[0][3]

    def forecast(self, tree, context, *, baseline=None, learn=False):
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous forecast first")
        self._check_window()
        snapshot = _Snapshot(tree, self._slice_context(context), self.config,
                             self.concepts, self.relay_policy, learn)
        if learn and self.structure:
            index = snapshot.relays
            anchors = tuple(dict.fromkeys(
                index.rows[w.values[-1]] for layer in _forward(snapshot, self.config)[1:]
                for w in layer if w.values[-1] in index.rows))
            self.structure.inspect(index, anchors)
        votes, trials = [], {}
        for path in self.evidence:
            active = self.verified(path)
            if not active and not learn:
                continue
            trial = snapshot.resolve(path)
            if trial is not None:
                trials[path] = trial.value
                if learn and self.config.min_evidence_bits:
                    snapshot.terminal_counts[path] = snapshot.terminal_pool(trial)
                if active:
                    votes.append(trial)
        if snapshot.overflow:
            result = PointerPrediction(baseline, reason="budget")
        elif not votes:
            result = PointerPrediction(baseline)
        elif len({v.value for v in votes}) != 1:
            if self.config.reliability_arbitration:
                winner = self._arbitrate_votes(votes)
                result = winner if winner is not None else PointerPrediction(baseline, reason="conflict")
            else:
                result = PointerPrediction(baseline, reason="conflict")
        else:
            result = min(votes, key=lambda v: len(v.trace))
        if learn:
            if self.config.reuse_window and result.path and result.value != baseline:
                # Hold all other votes fixed. If removing a dependency leaves
                # any independent vote, the decision would not change.
                common = set(self.evidence[result.path].borrowed)
                for vote in votes:
                    common.intersection_update(self.evidence[vote.path].borrowed)
                if common:
                    counts = snapshot.terminal_counts
                    if all(a < b for a, b in (
                            counts[v.path] if v.path in counts else snapshot.terminal_pool(v)
                            for v in votes)):
                        snapshot.contributors = tuple(sorted(common))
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

    def settle(
        self, context, actual, *, prediction=None, rule=None,
    ) -> tuple[PointerPath, ...]:
        """Settle one factual forecast, publishing all updates atomically."""
        if self.pending is None:
            raise RuntimeError("a factual forecast is required before settlement")
        snapshot, baseline, result, trials = self.pending
        if (self._slice_context(context) != snapshot.context
                or (prediction is not None and prediction != result.value)
                or (rule is not None and rule != result.path) or actual is None):
            raise ValueError("observation does not match the pending forecast")
        self._check_window()
        policy_checkpoint = self._policy_checkpoint()
        relay_checkpoint = self._relay_checkpoint(snapshot.relays)
        structure_copy = deepcopy(self.structure) if self.structure is not None else None
        try:
            self.relay_policy.trace = []
            self.relay_policy.evaluations = 0
            if self.relay_policy.control:
                self.relay_policy.control.trace = []
            if self.config.relay_beam:
                self.relay_policy.observe(self.concepts, trials, actual)
            evidence = {path: copy(stat) for path, stat in self.evidence.items()}
            for path, value in trials.items():
                stat = evidence.get(path)
                if stat is None:
                    continue
                hit = int(value == actual)
                stat.hits += hit
                stat.misses += 1 - hit
                stat.improvement += hit - int(baseline == actual)
                if path in snapshot.terminal_counts:
                    # Compare an equal mixture of rule and background to the
                    # background alone. A miss halves their likelihood ratio.
                    same, total = snapshot.terminal_counts[path]
                    stat.bits += log2((total + same) / (2 * same)) if hit else -1.0
            proposed = []
            if actual != result.value:
                for path in _propose(snapshot, actual, self.config):
                    if path not in evidence:
                        borrowed = (snapshot.relays.borrowed(path.link.root)
                                    if path.link and self.config.reuse_window else ())
                        evidence[path] = _Evidence(borrowed=borrowed)
                        proposed.append(path)
            snapshot.proposal_count = len(proposed)
            control = self.relay_policy.control
            if control and control.trace and "stop" not in control.trace[-1]:
                # A proposal limit can close the generator between two yields.
                control.trace.append(dict(stop="beam", remaining=snapshot.relays.session.remaining))
            # Conflicting evidence retires a candidate before mere non-use.
            # At equal support, rotate unverified proposals under capacity pressure.
            def rank(path):
                stat = evidence[path]
                if self.config.evidence_retention and stat.bits <= 0:
                    # A missing baseline makes even an ambiguous hit a positive
                    # improvement. Negative evidence must not beat a fresh trial.
                    return False, -int(stat.bits < 0), stat.bits
                if (structure_copy is not None and self.config.min_evidence_bits
                        and not stat.bits and not stat.misses):
                    # Hits shared by every alternative may teach structure,
                    # but should not monopolize the path validation slots.
                    return False, 0, 0
                if self.config.min_precision > 0.0:
                    total = stat.hits + stat.misses
                    prec = (stat.hits / total) if total > 0 else 1.0
                    is_ver = self.verified(path, evidence)
                    healthy = (total == 0) or (prec >= self.config.min_precision)
                    return (
                        is_ver,
                        healthy,
                        round(prec, 4) if is_ver else 0.0,
                        stat.improvement,
                        stat.hits - stat.misses,
                    )
                return (self.verified(path, evidence), stat.improvement,
                        stat.hits - stat.misses)

            if len(evidence) > self.max_rules:
                keep = sorted(reversed(evidence), key=rank, reverse=True)[:self.max_rules]
                evidence = {p: s for p, s in evidence.items() if p in keep}
            if structure_copy is not None:
                published = {p.link.root for p in evidence
                             if p.link and self.verified(p, evidence)}
                structure_copy.settle(snapshot.relays, snapshot.contributors,
                                      result.value == actual, published)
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
        self._publish_objects(self.evidence, evidence)
        if self.structure is not None and structure_copy is not None:
            self._publish_objects(self.structure.candidates, structure_copy.candidates)
            self.structure.roots = structure_copy.roots
            self.structure.step = structure_copy.step
        if self.config.relay_width:
            self.concepts = concepts
        return tuple(p for p in proposed if p in self.evidence)
