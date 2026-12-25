"""Bounded, deterministic growth of pure expressions from visible operands."""
from __future__ import annotations

from collections import deque

from .local_revision import local_edits
from .operators import ExprNode, default_atomic_seed


_ATOMS = default_atomic_seed()
_UNARY = tuple(op.name for op in _ATOMS.values() if op.arity == 1)
_BINARY = tuple(op.name for op in _ATOMS.values() if op.arity == 2)
_ZERO, _ONE = ExprNode("const", 0.), ExprNode("const", 1.)


def _indices(count, start):
    """Seek directly even when a family has quadratically many members."""
    for i in range(count):
        yield (start + i) % count


def _leaves(names, start):
    for i in _indices(len(names) + 2, start):
        yield ExprNode("var", names[i]) if i < len(names) else (_ZERO, _ONE)[i - len(names)]


def _unary(names, start):
    for i in _indices(len(names) * len(_UNARY), start):
        field, op = divmod(i, len(_UNARY))
        yield ExprNode("call", _UNARY[op], (ExprNode("var", names[field]),))


def _pairs(names, start):
    # Sweep diagonals. Every field meets a neighbour before widening the gap.
    n = len(names)
    for i in _indices(n * (n - 1) * len(_BINARY), start):
        pair, op = divmod(i, len(_BINARY))
        gap, left = divmod(pair, n)
        right = (left + 1 + gap) % n
        yield ExprNode("call", _BINARY[op], (ExprNode("var", names[left]),
                                             ExprNode("var", names[right])))


def _branches(names, parent, start):
    n = len(names)
    modes = 4 if parent is not None else 2
    for i in _indices(n * max(1, n - 1) * modes, start):
        template, pair = divmod(i, n * max(1, n - 1))
        gap, index = divmod(pair, n)
        x = ExprNode("var", names[index])
        y = ExprNode("var", names[(index + gap + 1) % n])
        z = ExprNode("var", names[(index + gap + 2) % n])
        if template == 0:
            a, b, yes, no = x, _ZERO, y, z if n >= 3 else _ZERO
        elif template == 1:
            a, b, yes, no = x, y if n > 1 else _ZERO, _ONE, _ZERO
        elif template == 2:
            a, b, yes, no = x, _ZERO, y, parent
        else:
            a, b, yes, no = x, y if n > 1 else _ONE, z, parent
        if yes != no:
            yield ExprNode("call", "select", (ExprNode("call", "gt", (a, b)), yes, no))


def _subtrees(expr):
    if expr.kind == "call":
        yield expr
        for child in expr.args:
            yield from _subtrees(child)


def _extensions(names, trees, start, max_size):
    pairs = tuple(t for t in trees if t.size() + 2 <= max_size)
    singles = len(trees) * len(_UNARY)
    for i in _indices(singles + len(pairs) * len(names) * len(_BINARY), start):
        if i < singles:
            op, tree = divmod(i, len(trees))
            yield ExprNode("call", _UNARY[op], (trees[tree],))
        else:
            slot, tree = divmod(i - singles, len(pairs))
            op, field = divmod(slot, len(names))
            yield ExprNode("call", _BINARY[op], (pairs[tree], ExprNode("var", names[field])))


def _edits(names, parent, start, limit):
    # Reuse occurrence-wise edits. A wide schema must not allocate all possible
    # substitutions just to return a handful of candidates.
    width = min(len(names), limit)
    view = tuple(names[(start + i) % len(names)] for i in range(width))
    edits = [e.expression for e in local_edits(parent, view, _ATOMS) if e.kind != "extend"]
    for i in _indices(len(edits), start):
        yield edits[i]


def frontier(fields: tuple[str, ...], parent: ExprNode, *, limit: int,
             turn: int = 0, max_size: int = 11) -> tuple[ExprNode, ...]:
    """Offer up to limit distinct trees, excluding the parent's canonical form.

    Turn advances a shared round-robin cursor, including for a single trial.
    Binary calls occupy more slots since they range over field pairs. The
    caller owns all evaluation, validation and promotion of these proposals.
    """
    if (type(limit) is not int or limit < 0 or type(turn) is not int or turn < 0
            or type(max_size) is not int or max_size < 1):
        raise ValueError("expected nonnegative budget and turn, and a positive tree size")
    if (not isinstance(parent, ExprNode) or isinstance(fields, str)
            or any(not isinstance(k, str) or not k for k in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError("expected a parent expression and distinct field names")
    if not limit:
        return ()
    visible = set(fields)
    fallback = (parent if parent.size() + 5 <= max_size
                and visible.issuperset(parent.referenced_vars()) else None)
    # The local generators are lazy. Repeated entries share a single cursor.
    order = ["leaf"]
    if max_size >= 2 and fields:
        order.append("unary")
    if max_size >= 3 and len(fields) >= 2:
        order.extend(["pair"] * 4)
    if max_size >= 6 and fields:
        order.append("branch")
    trees = tuple(t for t in dict.fromkeys(_subtrees(parent))
                  if t.size() < max_size and visible.issuperset(t.referenced_vars()))
    if trees:
        order.append("extend")
    if parent.kind == "call" and parent.size() <= max_size:
        order.append("edit")
    rounds, skip = divmod(turn * limit, len(order))

    def offset(kind):
        return rounds * order.count(kind) + order[:skip].count(kind)

    families = dict(leaf=_leaves(fields, offset("leaf")),
                    unary=_unary(fields, offset("unary")),
                    pair=_pairs(fields, offset("pair")),
                    branch=_branches(fields, fallback, offset("branch")),
                    extend=_extensions(fields, trees, offset("extend"), max_size),
                    edit=_edits(fields, parent, offset("edit"), limit))
    queue = deque(families[k] for k in order[skip:] + order[:skip])
    seen = {parent.canonical_key()}
    result = []
    while queue and len(result) < limit:
        family = queue.popleft()
        for expr in family:
            if expr.size() > max_size or not visible.issuperset(expr.referenced_vars()):
                continue
            key = expr.canonical_key()
            if key not in seen:
                seen.add(key)
                result.append(expr)
                queue.append(family)
                break
    return tuple(result)
