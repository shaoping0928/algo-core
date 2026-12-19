"""Bounded borrowing between numeric targets with a common input layout."""
from dataclasses import replace
from itertools import chain, zip_longest
from math import isfinite
from numbers import Real

from .rule_archive import StoredExpression, _slots
from .rule_budget import MAX_RULE_STEPS, rule_steps


# Bound parsing before hashing untrusted subtrees. Eight distinct operations
# allow hundreds of expanded copies when both branches repeat a subterm.
_MAX_ARCHIVE_DEPTH = 8
_MAX_ARCHIVE_OPERATIONS = 512


def encode_term(term):
    """Keep exact numeric parameters across JSON and cold-frame round trips."""
    if isinstance(term, tuple):
        return [encode_term(t) for t in term]
    return term


def _decode(term, width):
    result = _read_term(term, width, False, 0, iter(range(_MAX_ARCHIVE_OPERATIONS)))
    if rule_steps(result) > MAX_RULE_STEPS:
        raise ValueError("archived expression exceeds the rule step budget")
    return result


def _read_term(term, width, predicate, depth, budget):
    # An old display string cannot recover the version's coefficients.
    # Only accept the numeric language that WorldRuleBank can execute.
    if not predicate:
        if type(term) is float and isfinite(term):
            return term
        if isinstance(term, str) and (term == "baseline" or
                (term.startswith("x") and term.isascii() and term[1:].isdigit() and
                 term == f"x{int(term[1:])}" and int(term[1:]) < width)):
            return term
    if (depth >= _MAX_ARCHIVE_DEPTH or next(budget, None) is None
            or not isinstance(term, list) or not 2 <= len(term) <= 4):
        raise ValueError("invalid archived expression")
    op, *args = term
    ops = ({"le": 2, "eq": 2, "not": 1, "and": 2, "or": 2, "xor": 2}
           if predicate else {"copy": 1, "add": 2, "sub": 2, "mul": 2, "div": 2, "select": 3})
    if not isinstance(op, str) or ops.get(op) != len(args):
        raise ValueError("unknown archived operation")
    children = tuple(_read_term(arg, width, op in ("not", "and", "or", "xor")
                                or (op == "select" and i == 0), depth + 1, budget)
                     for i, arg in enumerate(args))
    return (op, *children)


def _from_tree(tree, width, clock, limit, learners, published):
    if tree is None:
        return
    for frame, use in tree.recent_rule_uses(limit=limit, exclude=published, issued_before=clock):
        step = use.get("verified_step")
        issued = use.get("issued_step")
        coord = use.get("coord")
        version = use.get("version")
        revision = use.get("verified_revision")
        if (use.get("input_width") != width or type(step) is not int
                or type(issued) is not int or not 0 < step < issued < clock
                or type(coord) is not int or not 0 <= coord < len(learners)
                or type(version) is not int or version < 1 or type(revision) is not int
                or not 0 <= revision <= learners[coord].archive.revision
                or not isinstance(use.get("rule_id"), str) or not use["rule_id"]):
            continue
        try:
            term = _decode(use["term"], width)
        except (KeyError, ValueError):
            continue
        if not isinstance(term, tuple):
            continue
        slots = tuple((k, Real) for k in dict.fromkeys(_slots(term)))
        yield StoredExpression((use["rule_id"], version), step, revision,
                               term, slots, Real, coord, frame)


class SharedExpressions:
    """Freeze one pool after all settlements, before any target discovers."""

    def __init__(self, learners, tree):
        clock = learners[0].clock
        width = len(learners[0].history[-1].inputs)
        # The bank owns one coordinate per observed value. Donor names are
        # local to that coordinate. Never resolve them in a recipient library.
        local = (replace(s, source_target=m.target) for m in learners
                 for s in m.archive.entries.values() if s.stored_step < clock
                 and all(key in learners[0].history[-1].inputs for key, _ in s.slots))
        self.live = sorted(local, key=lambda s: -s.stored_step)
        published = {(s.source_target, *s.source) for s in self.live}
        limit = 2 * max(m.archive.capacity for m in learners)
        self.older = list(_from_tree(tree, width, clock, limit, learners, published))

    def borrow(self, learner):
        """Interleave older evidence and recent formulas within one budget."""
        seen = set(learner.archive.entries)
        seen.update(learner.expressions.values())
        seen.update(expr for until, expr in learner.seen if learner.clock < until)
        limit = 2 * learner.width
        for item in chain.from_iterable(zip_longest(self.live, self.older)):
            if item is None or item.term in seen:
                continue
            seen.add(item.term)
            if item.source_target == learner.target:
                item = replace(item, source_target=None)
            yield item
            limit -= 1
            if not limit:
                break
