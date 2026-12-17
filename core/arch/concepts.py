"""Instant concepts shared by real observations and hypothetical branches."""
from __future__ import annotations

from hashlib import sha256
from copy import copy
import json
from itertools import combinations

import numpy as np

from .split_thresholds import binary_midpoint


_OPS = dict(add=np.add, sub=np.subtract, mul=np.multiply, abs=np.abs,
            lt=np.less, gt=np.greater, **{"and": np.logical_and, "or": np.logical_or,
                                         "not": np.logical_not, "xor": np.logical_xor})
_LOGIC = {"and", "or", "not", "xor"}
_COMMUTATIVE = {"add", "mul", "and", "or", "xor"}


def _key(parts):
    return sha256(json.dumps(parts, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


class ConceptGraph:
    """Structural identity ignores fitted constants. Revisions include them.

    Children must already exist. Thus insertion order is topological and
    evaluating a batch computes every shared subexpression exactly once.
    """

    def __init__(self):
        self.nodes = {}
        self.roots = []

    def add(self, op, *children, value=None):
        if op in ("input", "const", "action"):
            if children or value is None:
                raise ValueError("leaf needs a value and no children")
            if op != "const":
                if int(value) != value or (op == "input" and value < 0):
                    raise ValueError("invalid coordinate")
                value = int(value)
            else:
                value = float(value)
        elif op not in _OPS or len(children) != _OPS[op].nin or value is not None:
            raise ValueError("unknown operator or wrong arity")
        if op in _COMMUTATIVE:
            children = tuple(sorted(children))
        operands = [self.nodes[c] for c in children]
        if any(node["boolean"] != (op in _LOGIC) for node in operands):
            raise ValueError("use an explicit comparison before a logical operator")
        identities = [node["identity"] for node in operands]
        if op in _COMMUTATIVE:
            identities.sort()
        identity = _key([op, identities, value if op in ("input", "action") else None])
        rev = _key([op, children, value])
        self.nodes.setdefault(rev, dict(op=op, children=list(children), value=value,
                                       identity=identity, boolean=op in _LOGIC | {"gt", "lt", "action"}))
        return rev

    @staticmethod
    def apply_numeric(expr, cache):
        return _OPS[expr[0]](*(cache[k] for k in expr[1:]))

    def numeric_expressions(self, operands):
        """One expansion over numeric DAG nodes. Intern only successful matches."""
        for key, values in operands.items():
            yield (key,), values
            yield ("abs", key), _OPS["abs"](values)
            yield ("mul", key, key), _OPS["mul"](values, values)
        for left, right in combinations(operands, 2):
            for op in ("add", "sub", "mul"):
                yield (op, left, right), _OPS[op](operands[left], operands[right])
            yield ("sub", right, left), _OPS["sub"](operands[right], operands[left])

    def evaluate(self, x, actions=None):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2:
            raise ValueError("expected a batch of observations")
        cache = {}
        for rev, node in self.nodes.items():
            op = node["op"]
            if op == "input":
                cache[rev] = x[:, node["value"]]
            elif op == "action":
                if np.shape(actions) != (len(x),):
                    raise ValueError("one action required per input")
                cache[rev] = np.asarray(actions) == node["value"]
            elif op == "const":
                cache[rev] = np.full(len(x), node["value"])
            else:
                cache[rev] = _OPS[op](*(cache[c] for c in node["children"]))
        return cache

    def columns(self, x, actions=None):
        values = self.evaluate(x, actions)
        if not self.roots:
            return np.empty((len(x), 0))
        return np.column_stack([values[r] for r in self.roots]).astype(float)

    def snapshot(self, roots):
        needed = set(roots)
        for rev in reversed(self.nodes):
            if rev in needed:
                needed.update(self.nodes[rev]["children"])
        return dict(roots=list(roots), nodes=[[rev, node] for rev, node in self.nodes.items()
                                             if rev in needed])

    @classmethod
    def restore(cls, snapshot):
        graph = cls()
        for rev, node in snapshot["nodes"]:
            actual = graph.add(node["op"], *node["children"], value=node["value"])
            if actual != rev or graph.nodes[rev] != node:
                raise ValueError("concept definition changed")
        graph.roots = list(snapshot["roots"])
        if not set(graph.roots) <= graph.nodes.keys():
            raise ValueError("missing concept root")
        return graph


def merge_roots(graph, extra):
    """Add exact revisions, preserving the column order of existing roots."""
    if extra is None:
        return graph
    for key, node in extra.nodes.items():
        if graph.add(node["op"], *node["children"], value=node["value"]) != key:
            raise ValueError("concept revision changed")
    graph.roots = list(dict.fromkeys([*graph.roots, *extra.roots]))
    return graph


def _expand(graph, x, actions, seed):
    """Grow a temporary pool before any prediction target selects roots."""
    rng = np.random.default_rng(seed)
    subset = slice(None)
    full = x
    # Bound the dense candidate matrix. Validation still uses every later row.
    if len(x) > 2048:
        subset = rng.choice(len(x), 2048, replace=False)
        x, actions = x[subset], actions[subset]
    cols = np.flatnonzero(np.ptp(x, axis=0) > 0)
    if len(cols) > 12:
        cols = np.sort(rng.choice(cols, 12, replace=False))
    atoms, candidates = [], list(graph.roots)
    for col in cols:
        leaf = graph.add("input", value=col)
        threshold = binary_midpoint(full[:, col])
        if threshold is None:
            threshold = float(np.median(x[:, col]))
            if threshold == x[:, col].max():
                threshold = float(x[:, col].min())
        pred = graph.add("gt", leaf, graph.add("const", value=threshold))
        atoms.append(pred)
        candidates.extend((pred, graph.add("not", pred)))
    for i, j in combinations(cols, 2):
        a, b = graph.add("input", value=i), graph.add("input", value=j)
        candidates.extend((graph.add("mul", a, b), graph.add("abs", graph.add("sub", a, b)),
                           graph.add("lt", a, b)))
    pairs = []
    # Sample in first-observation order so renaming actions preserves the draw.
    choices = list(dict.fromkeys(map(int, actions)))
    if len(choices) > 8:
        choices = [choices[i] for i in rng.choice(len(choices), 8, replace=False)]
    if len(choices) > 1:
        atoms.extend(graph.add("action", value=a) for a in choices)
    for a, b in combinations(atoms, 2):
        pairs.extend(graph.add(op, a, b) for op in ("and", "or", "xor"))
    candidates.extend(pairs)
    if not candidates:
        return [], {}, subset
    cache = graph.evaluate(x, actions)
    # Keep some purely exploratory intermediates even at zero marginal gain.
    branches = list(pairs)
    if len(branches) > 18:
        rng.shuffle(branches)
        branches = branches[:18]
    branches.extend(r for r in graph.roots if graph.nodes[r]["boolean"])
    for branch in branches:
        for atom in atoms:
            if atom in graph.nodes[branch]["children"]:
                continue
            for op in ("and", "or", "xor"):
                rev = graph.add(op, branch, atom)
                cache[rev] = _OPS[op](cache[branch], cache[atom])
                candidates.append(rev)
    return list(dict.fromkeys(candidates)), cache, subset


def observation_pool(previous, x, actions, seed):
    """Recreate the same round's proposals without the one-frame residual filter.

    Actions reproduce the proposal draw but cannot be inputs at stage entry.
    No frame score, reward or future observation participates in filtering.
    """
    graph = ConceptGraph.restore(previous) if previous else ConceptGraph()
    candidates, _, _ = _expand(graph, x, actions, seed)
    return _observations(graph, candidates)


def _observations(graph, candidates):
    visible = set()
    for key, node in graph.nodes.items():
        if node["op"] != "action" and all(c in visible for c in node["children"]):
            visible.add(key)
    return ConceptGraph.restore(graph.snapshot([r for r in candidates if r in visible]))


def _propose(graph, x, actions, residual, seed, *, on_pool=None):
    """Select the frame predictor's shortlist from the shared expansion."""
    candidates, cache, subset = _expand(graph, x, actions, seed)
    if on_pool is not None:
        on_pool(_observations(graph, candidates))
    if not candidates:
        return []
    residual = residual[subset]
    features = np.column_stack([cache[c] for c in candidates]).astype(float)
    features -= features.mean(axis=0)
    norms = np.linalg.norm(features, axis=0)
    features /= np.maximum(norms, 1e-12)
    roots = []
    for _ in range(4):
        coef = features.T @ residual
        gains = np.sum(coef ** 2, axis=1)
        best = int(gains.argmax())
        if gains[best] < 1e-12:
            break
        roots.append(candidates[best])
        column = features[:, best].copy()
        residual -= column[:, None] * coef[best]
        # Avoid spending multiple slots on duplicate or complementary masks.
        features[:, np.abs(column @ features) > .999999] = 0.
    return roots


def learn_concepts(tree, transitions, world, *, on_pool=None):
    """Use only new, real positions in the supplied fit. Never consume evaluation."""
    previous = tree.concept_rounds[-1] if tree.concept_rounds else None
    if previous and previous["lag"] != world.concept_lag:
        raise ValueError("concept input layout changed")
    start = previous["stop"] if previous else 0
    stop = len(tree.frames)
    if stop - start < 64:
        return ConceptGraph.restore(previous["graph"]) if previous else None
    lookup = {(r.episode, r.step): r for r in transitions}
    rows = []
    for idx in range(start, stop):
        f = tree.frames[idx]
        row = lookup.get((f.episode, f.step))
        if row is None or (world.drop_terminal and f.done):
            continue
        if (f.action != row.action or
                not np.array_equal(f.before, row.state.as_array()[:len(f.before)]) or
                not np.array_equal(f.after, row.next_state.as_array()[:len(f.after)])):
            raise ValueError("transition disagrees with recorded experience")
        rows.append((idx, f, row.history))
    if len(rows) < 64:
        return ConceptGraph.restore(previous["graph"]) if previous else None
    x = np.array([f.before for _, f, _ in rows])
    y = np.array([f.after for _, f, _ in rows])
    actions = np.array([f.action for _, f, _ in rows])
    cut = len(rows) * 3 // 4
    # Construct the same linear baseline without any earlier concept columns.
    base = world._features(x, actions, [h for _, _, h in rows], include_concepts=False)
    weights = world._solve_ridge(base[:cut], y[:cut])
    residual = y - base @ weights
    inputs = np.array([tree.concept_input(idx, world.concept_lag) for idx, _, _ in rows])
    graph = ConceptGraph.restore(previous["graph"]) if previous else ConceptGraph()
    # Prior validated expressions compete again. They cannot bypass the
    # held-out dynamics check or change the previous model in-place.
    merge_roots(graph, getattr(world, "shared_concepts", None))
    roots = _propose(graph, inputs[:cut], actions[:cut], residual[:cut].copy(), start,
                     on_pool=on_pool)
    candidate = ConceptGraph.restore(graph.snapshot(roots))
    real = [lookup[f.episode, f.step] for _, f, _ in rows]
    states = np.stack([r.state.as_array() for r in real])
    if world.concept_lag and not np.array_equal(world.concept_inputs(states), inputs):
        raise ValueError("history window disagrees with recorded experience")

    def validate(concepts):
        # Use the deployed history selection and robust refit. Never modify
        # transient corrections or the fitted predictor during selection.
        model = copy(world)
        model.residual_bias = model.rule_bank = None
        model.concepts = concepts
        model.fit(real[:cut])
        pred = model.predict_batch(states[cut:], actions[cut:], [r.history for r in real[cut:]])
        return float(np.mean((y[cut:] - pred[:, :y.shape[1]]) ** 2))

    baseline = validate(None)
    score = validate(candidate) if roots else baseline
    # Reject the entire slate on later data. Do not tune individual rules there.
    accepted = score < .99 * baseline and baseline > 1e-12
    snapshot = candidate.snapshot(roots if accepted else [])
    tree.concept_rounds.append(dict(start=start, stop=stop, validation_start=rows[cut][0],
                                    count=len(rows), baseline=baseline, candidate=score, lag=world.concept_lag,
                                    graph=snapshot))
    return candidate if accepted else None
