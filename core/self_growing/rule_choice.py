"""A replaceable scoring program. Both ordinary and self-directed offers use it."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from core.arch.provenance import OperationRef

from .operators import ExprNode, default_atomic_seed


def valid_program(body: ExprNode, fields: tuple[str, ...]) -> bool:
    """Limit executable seeds to pure atomic expressions over their own inputs."""
    atoms = default_atomic_seed()

    def valid(node):
        if not isinstance(node, ExprNode) or type(node.args) is not tuple:
            return False
        if node.kind == "const":
            return not node.args and type(node.value) in (int, float) and abs(node.value) <= 1e12
        if node.kind == "var":
            return not node.args and isinstance(node.value, str) and node.value in fields
        return (node.kind == "call" and isinstance(node.value, str) and node.value in atoms
                and len(node.args) == atoms[node.value].arity and all(map(valid, node.args)))

    return valid(body)


def initial_policy() -> ExprNode:
    """An editable prior giving untried candidates one unit of optimism."""
    return ExprNode("call", "add", (ExprNode("var", "gain"), ExprNode("var", "fresh")))


# These names are inputs of the program, not predicates on legal actions.
READINGS = ("gain", "fresh", "size", "attempts", "last", "stop", "selected",
            "previous", "error", "self", "remaining", "work")


@dataclass(frozen=True)
class Rule:
    body: ExprNode
    origin: OperationRef | None = None
    role: str = "policy"


@dataclass(frozen=True)
class Offer:
    body: ExprNode
    gain: float
    attempts: int
    last: float
    role: str = "policy"


@dataclass(frozen=True)
class Step:
    """One execution, including the nodes seen by the winning option."""
    offer: Offer | None
    before: tuple[float, ...]
    score: float | None
    options: int
    work: int
    ties: int

    @property
    def nodes(self):
        return dict(zip(READINGS, self.before, strict=True))


def choose(policy: Rule, offers: tuple[Offer, ...], *, error: float,
           reviewing: bool, budget: int) -> tuple[Step, ...]:
    """Run until STOP, exhaustion, or the physical slot limit.

    An invalid score abstains. Ties use offer order, including STOP last.
    Recompute scores after executing each allocation. No policy can allocate
    the same slot twice or expand the available work budget.
    """
    pending = list(offers)
    steps = []
    previous = 0.
    work = 0
    while pending and len(steps) < budget:
        best = None
        winner = None
        ties = 0
        for i, offer in enumerate((*pending, None)):
            features = ((offer.gain, float(not offer.attempts), float(offer.body.size()),
                         float(offer.attempts), offer.last, 0.) if offer else
                        (0., 0., 0., 0., 0., 1.))
            values = (*features, float(len(steps)), previous, error, float(reviewing),
                      float(budget - len(steps)), float(work))
            score = policy.body.eval_dict(dict(zip(READINGS, values, strict=True)))
            if offer is None:
                stop = values
            if score is not None and isfinite(score):
                if best is None or score > best:
                    best, winner, ties = score, (i, values), 1
                elif score == best:
                    ties += 1
        n = len(pending) + 1
        cost = n * policy.body.size()
        work += cost
        if winner is None or winner[0] == len(pending):
            steps.append(Step(None, stop, best, n, cost, ties))
            break
        pos, values = winner
        picked = pending.pop(pos)
        steps.append(Step(picked, values, best, n, cost, ties))
        previous = picked.gain
    return tuple(steps)
