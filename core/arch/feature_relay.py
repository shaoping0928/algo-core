"""Learn a shared observation expression at a missing pointer join.

Only explicitly typed observation vectors enter the numeric DAG. Record ids,
symbol ids, the forecast and the eventual outcome are never numeric operands.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from math import isfinite

import numpy as np

from .concepts import ConceptGraph
from .relay_control import InternalSearch, SearchSession
from .rule_demand import same_symbol


@dataclass(frozen=True)
class FeaturePoint:
    """One observation in a fixed coordinate system, stored in a record."""
    values: tuple[float, ...]

    def __post_init__(self):
        values = tuple(float(x) for x in self.values)
        if not values or not all(map(isfinite, values)):
            raise ValueError("expected finite observation coordinates")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class ConceptLink:
    """Read the next record through equality of a learned concept."""
    hop: int
    root: str
    width: int

    def __post_init__(self):
        if (type(self.hop) is not int or self.hop < 1
                or type(self.width) is not int or self.width < 1
                or not isinstance(self.root, str) or not self.root):
            raise ValueError("invalid concept link")


def _correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(scale) or not scale:
        return 0.0
    return min(1.0, abs(float(a @ b / scale)))


def _complement(scored, columns, pair):
    """Find one promising binary join before pruning individual operands.

    Equality on two rows requires opposite differences for a sum, equal
    differences for a subtraction, or reciprocal ratios for a product.
    This is a proposal only. Normal numeric execution and path checks still
    handle rounding, collisions on other rows and duplicate records.
    """
    i, j = pair
    differences, ratios = {}, {}
    best, best_score = None, -float("inf")
    for item in scored:
        col = columns[item["root"]]
        x, y = float(col[i]), float(col[j])
        delta = x - y
        if not delta or not isfinite(delta):
            continue
        # None denotes a nonzero numerator over zero. Exclude underflow
        # and overflow rather than aliasing these with actual zeroes.
        ratio = x / y if y else None
        inverse = y / x if x else None
        candidates = [("add", differences.get(-delta)), ("sub", differences.get(delta))]
        if inverse is None or (isfinite(inverse) and (inverse or not y)):
            candidates.append(("mul", ratios.get(inverse)))
        for op, bucket in candidates:
            for other in bucket or ():
                # Reversed subtractions sum to a constant on every row.
                if (op == "add" and item["op"] == other["op"] == "sub"
                        and item["parents"] == other["parents"][::-1]):
                    continue
                score = item["score"] + other["score"]
                if score > best_score:
                    best, best_score = (op, other, item), score
        buckets = [differences.setdefault(delta, [])]
        if ratio is None or (isfinite(ratio) and (ratio or not x)):
            buckets.append(ratios.setdefault(ratio, []))
        for bucket in buckets:
            bucket.append(item)
            bucket.sort(key=lambda s: -s["score"])
            del bucket[2:]
    return best


class RelayPolicy:
    """Bounded internal expansion with delayed feedback from actual trials."""

    def __init__(self, control=None):
        self.control = InternalSearch(control) if control else None
        self.credit = {}
        self.trace = []
        self.evaluations = 0

    def observe(self, graph, trials, actual, terminal_counts=None):
        """Only reward hits that discriminate among the frozen terminal slots.

        A shared answer says nothing about the operator that chose it. A
        factual miss still contradicts the prediction. Three-argument callers
        without slot evidence retain their original hit/miss accounting.
        """
        # One factual update per operator. Multiple paths (including aliases)
        # using it on the same event do not count as independent evidence.
        results = defaultdict(set)
        for path, value in trials.items():
            if path.link is None:
                continue
            hit = same_symbol(value, actual)
            if hit and terminal_counts is not None:
                same, total = terminal_counts.get(path, (0, 0))
                if not 0 < same < total:
                    continue
            for _, node in graph.snapshot([path.link.root])["nodes"]:
                if node["children"]:
                    results[node["op"]].add(hit)
        for op, hits in results.items():
            total, count = self.credit.get(op, (0, 0))
            self.credit[op] = (total + sum(1 if hit else -1 for hit in hits), count + 1)

    def select(self, graph, operands, additions, pair, width, remaining, edges=None, *, cache=None):
        i, j = pair
        scored = []
        for key, column in additions.items():
            node = graph.nodes[key]
            if cache is not None and key in cache:
                span, related, novelty = cache[key]
            else:
                span = np.ptp(column)
                if not span or not np.isfinite(span):
                    continue
                parents = [operands[c] for c in node["children"]]
                # These describe the whole column, independent of the goal.
                related = _correlation(*parents) if len(set(node["children"])) == 2 else 0.
                novelty = 1. - max(_correlation(column, x) for x in parents)
                if cache is not None:
                    cache[key] = span, related, novelty
            residual = float(abs(column[i] - column[j]) / span)
            total, count = self.credit.get(node["op"], (0, 0))
            prior = total / (count + 2)
            support = (edges or {}).get(frozenset(node["children"]), 0.)
            score = related + novelty - residual + prior + support
            scored.append(dict(root=key, op=node["op"], parents=node["children"],
                               association=related, novelty=novelty, residual=residual,
                               prior=prior, score=score, edge=support))
        # A productive intermediate may move *away* from the endpoint.
        # Reserve exploratory slots for distinct related operand pairs.
        chosen, explored = [], set()
        hint = None
        if width >= 2 and self.control and self.control.config.pairing != "off":
            match = _complement(scored, additions, pair)
            if match:
                op, left, right = match
                chosen.extend((left, right))
                explored.update(frozenset(s["parents"]) for s in chosen)
                hint = (op, left["root"], right["root"])
        for item in sorted(scored, key=lambda s: -s["association"] * s["novelty"]):
            if len(chosen) >= width // 2:
                break
            parents = frozenset(item["parents"])
            if len(parents) > 1 and parents not in explored:
                chosen.append(item)
                explored.add(parents)
        for item in sorted(scored, key=lambda s: -s["score"]):
            if len(chosen) >= width:
                break
            if item not in chosen:
                chosen.append(item)
        self.trace.append(dict(considered=len(additions), remaining=remaining, chosen=chosen,
                               complement=hint,
                               peak_association=max((s["association"] for s in scored), default=None)))
        return {item["root"]: additions[item["root"]] for item in chosen}


def _expand(graph, x, values, config, policy, pair):
    # Validated roots can become operands even when the current search is
    # shallow. Keep unselected intermediate expressions only for this search.
    operands = {graph.add("input", value=i): x[:, i] for i in range(x.shape[1])}
    operands.update((root, values[root]) for root in graph.roots)
    depth, budget = config.relay_depth, config.relay_terms
    seeds = operands.copy()
    for key, column in operands.items():
        if np.isfinite(column).all():
            yield (key,), column
    for level in range(depth):
        additions = {}
        for expr, column in graph.numeric_expressions(operands):
            if len(expr) == 1:
                continue
            if not budget:
                return
            budget -= 1
            policy.evaluations += 1
            # Only intermediate operands need a revision before a match.
            yield expr, column
            if level + 1 < depth:
                additions[graph.add(*expr)] = column
        if not additions or not budget:
            break
        if config.relay_beam:
            additions = policy.select(graph, operands, additions, pair,
                                      config.relay_beam, budget)
            if not additions:
                break
            operands = seeds.copy()
        operands.update(additions)


def _lookup_keys(x, y):
    """Keys for nontrivial sums/differences and products on two rows."""
    delta = x - y
    if not delta or not isfinite(delta):
        return ()
    keys = [("difference", abs(delta))]
    if not y:
        keys.append(("ratio", None))
    else:
        ratio = x / y
        if isfinite(ratio) and (ratio or not x):
            keys.append(("ratio", ratio))
    return keys


class RelayIndex:
    """An ephemeral index over points in the pre-outcome snapshot."""

    def __init__(self, tokens, graph, width, config, policy, learn):
        self.rows = {t: i for i, t in enumerate(
            p for p in tokens if isinstance(p, FeaturePoint) and len(p.values) == width
        )}
        self.width = width
        self._base_graph = graph
        self._private_graph = None
        self.config = config
        self.policy = policy
        self.anchors = ()
        self.internal_roots = ()
        self.private_seeds = ()
        self.archive = ()
        self.reserve = ()
        self.probe_seed = None
        self.recall_trace = []
        self.structural_trials = {}
        self.session = (SearchSession(policy.control, config, policy.control.associations())
                        if learn and policy.control else None)
        self.x = np.asarray([p.values for p in self.rows], dtype=float).reshape(-1, width)
        with np.errstate(over="ignore", invalid="ignore"):
            self.values = graph.evaluate(self.x)
        self.columns = None

    @property
    def graph(self):
        """Current read view: the published base graph or its private copy."""
        return self._base_graph if self._private_graph is None else self._private_graph

    def _recall(self, pairs):
        """Choose private seeds for this search, without editing the archive.

        Match the difference or reciprocal ratio of a currently available
        column. Only the normal budgeted search can execute a combination.
        """
        published = self._base_graph.roots
        fallback = tuple(k for k in self.internal_roots if k not in published)
        if not self.reserve and not any(k not in fallback for k in self.archive):
            return fallback
        selected = []
        keys = tuple(dict.fromkeys((*fallback, *self.archive)))
        base = [*self.x.T, *(self.values[k] for k in published)]
        reserve = set(self.reserve)
        for i, j in pairs:
            if len(selected) == self.config.structure_width:
                break
            lookup = {key for col in base
                      for key in _lookup_keys(float(col[j]), float(col[i]))}
            direct, complementary, tentative = [], [], []
            pool = keys if self.probe_seed else (*keys, *self.reserve)
            for root in pool:
                column = self.values[root]
                x, y = float(column[i]), float(column[j])
                if (root not in reserve and x == y and isfinite(x)
                        and np.count_nonzero(column == x) == 2):
                    direct.append(root)
                elif any(key in lookup for key in _lookup_keys(x, y)):
                    (tentative if root in reserve else complementary).append(root)
            # One request per active goal. A shared seed can serve several.
            choice = next(iter(direct or complementary or tentative), None)
            if choice in reserve:
                self.probe_seed = choice
            if choice and choice not in selected:
                selected.append(choice)
            self.recall_trace.append(dict(pair=(i, j), scanned=len(pool) + len(base),
                                          direct=len(direct), complementary=len(complementary),
                                          tentative=len(tentative), probing=choice in reserve,
                                          chosen=choice, recalled=choice is not None
                                          and choice not in fallback))
        return tuple(dict.fromkeys((*selected, *fallback)))[:self.config.structure_width]

    def _working_graph(self, pairs):
        # Keep tentative operations in a private copy; never replace the
        # published graph reference while a search is in progress.
        source = self.graph
        working = ConceptGraph()
        working.nodes = source.nodes.copy()
        working.roots = list(source.roots)
        self.private_seeds = self._recall(pairs)
        working.roots = list(dict.fromkeys([*working.roots, *self.private_seeds]))
        self._private_graph = working
        return working

    def borrowed(self, root):
        """Trace this proposal back to the operands available at search entry.

        Stop at the first existing operand. Its own subexpressions did not
        independently require slots, even when they were also available.
        """
        if not self.private_seeds or root in self.graph.roots:
            return ()
        pending = [root]
        seen = set()
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            if key not in self.graph.roots:
                pending.extend(self.graph.nodes[key]["children"])
        return tuple(k for k in self.private_seeds if k in seen)

    def compete(self, routes):
        """Only the bounded active set drives search. All routes can use its results."""
        active = tuple(routes)[:self.policy.control.config.goal_limit]
        working = self._working_graph(active)
        self.columns = self.session.columns
        for root, column in self.session.expand(
                working, self.x, self.values, self.policy, active[0], active[1:]):
            if root == self.probe_seed:
                continue
            for (i, j), paths in routes.items():
                if column[i] == column[j]:
                    self.values[root] = column
                    for query, trace, hop in paths:
                        yield query, trace, ConceptLink(hop, root, self.width)
                        if self.session.solved and self.session.resolved_pair is None:
                            self.session.resolved_pair = (i, j)

    def links(self, left, right, hop):
        if left not in self.rows or right not in self.rows or left == right:
            return
        i, j = self.rows[left], self.rows[right]
        if self.columns is None:
            working = self._working_graph(((i, j),))
            if self.session:
                self.columns = self.session.columns
                for root, column in self.session.expand(
                        working, self.x, self.values, self.policy, (i, j)):
                    if root != self.probe_seed and column[i] == column[j]:
                        self.values[root] = column
                        yield ConceptLink(hop, root, self.width)
                return
            with np.errstate(over="ignore", invalid="ignore"):
                self.exprs, columns = zip(*_expand(
                    working, self.x, self.values, self.config, self.policy, (i, j)))
                self.columns = np.stack(columns)
                self.valid = np.isfinite(self.columns).all(axis=1)
        if self.session:
            for root, column in self.columns.items():
                if root != self.probe_seed and column[i] == column[j]:
                    self.values[root] = column
                    yield ConceptLink(hop, root, self.width)
            return
        hits = self.valid & (self.columns[:, i] == self.columns[:, j])
        for index in np.flatnonzero(hits):
            expr = self.exprs[index]
            root = expr[0] if len(expr) == 1 else self.graph.add(*expr)
            self.values[root] = self.columns[index]
            yield ConceptLink(hop, root, self.width)

    def matches(self, point, link):
        if point not in self.rows or link.width != self.width:
            return
        column = self.values.get(link.root)
        if column is None or not np.isfinite(column).all():
            return
        value = column[self.rows[point]]
        for other, i in self.rows.items():
            if column[i] == value:
                yield other


def retained_graph(graph, paths, verified, structural=()):
    """Keep structural dependencies private. Only accepted paths publish roots."""
    roots = list(dict.fromkeys(p.link.root for p in paths if p.link is not None))
    roots.extend(structural)
    if not roots:
        return ConceptGraph()
    compact = ConceptGraph.restore(graph.snapshot(roots))
    compact.roots = list(dict.fromkeys(p.link.root for p in paths
                                       if p.link is not None and verified(p)))
    return compact
