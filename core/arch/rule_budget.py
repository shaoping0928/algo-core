"""Charge a discovered expression once per distinct operation."""

MAX_RULE_STEPS = 8


def _operations(term):
    # Match ResidualRuleSearch._compile's expression cache. A published
    # child may leave the execution pool, so count its definition as well.
    seen = set()
    pending = [term]
    while pending:
        node = pending.pop()
        if isinstance(node, tuple) and node not in seen:
            seen.add(node)
            pending.extend(node[1:])
    return seen


def rule_steps(term):
    return len(_operations(term))


def fits_rule_budget(term, memory_hops):
    ops = _operations(term)
    return len(ops) <= MAX_RULE_STEPS and sum(t[0] == "read" for t in ops) <= memory_hops
