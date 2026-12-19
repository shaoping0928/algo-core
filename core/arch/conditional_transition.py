"""Conditions compiled to the same concept DAG used by frame transitions."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .concepts import ConceptGraph


MAX_SHARED = 12


def observable_concepts(graph, width, blocked=(), *, excluded=(), known=()):
    """Snapshot action-free expressions over the current observation.

    A branch cannot see a future action or a missing history slot. Reject
    incompatible subtrees, including their descendants, before importing.
    Blocked inputs need a controllable partner. Excluded inputs are never visible.
    """
    if graph is None:
        return None
    usable = set()
    controllable = set()
    for key, node in graph.nodes.items():
        if node["op"] == "action" or (node["op"] == "input" and
                                      (node["value"] >= width or node["value"] in excluded)):
            continue
        if all(k in usable for k in node["children"]):
            usable.add(key)
            if ((node["op"] == "input" and node["value"] not in blocked)
                    or any(k in controllable for k in node["children"])):
                controllable.add(key)
    roots = [k for k in graph.roots if k in controllable and k not in known
             and graph.nodes[k]["op"] != "input"]
    return ConceptGraph.restore(graph.snapshot(roots[:MAX_SHARED])) if roots else None


@lru_cache(maxsize=512)
def _compile(terms):
    graph = ConceptGraph()
    atoms = []
    for col, above, magnitude, threshold in terms:
        x = graph.add("input", value=col)
        if magnitude:
            x = graph.add("abs", x)
        bound = graph.add("const", value=threshold)
        atoms.append(graph.add("not", graph.add("lt" if above else "gt", x, bound)))
    root = atoms[0]
    for atom in atoms[1:]:
        root = graph.add("and", root, atom)
    return graph, atoms, root


@dataclass(frozen=True)
class ConditionalTransition:
    """One destination's conditional rates, keyed externally by (source, destination)."""
    column: int
    above: bool
    magnitude: bool
    threshold: float
    present_rate: float
    absent_rate: float
    validation_gain: float
    validation_size: int
    extra: tuple[tuple[int, bool, bool, float], ...] = ()

    @property
    def terms(self):
        return ((self.column, self.above, self.magnitude, self.threshold),) + self.extra

    @property
    def members(self):
        return tuple(term[0] for term in self.terms)

    @property
    def lift(self):
        return self.present_rate - self.absent_rate

    def match(self, x):
        graph, _, root = _compile(self.terms)
        return graph.evaluate(x)[root]

    def probability(self, x):
        return np.where(self.match(x), self.present_rate, self.absent_rate)

    def held(self, x):
        graph, atoms, _ = _compile(self.terms)
        values = graph.evaluate(x)
        return tuple(col for col, atom in zip(self.members, atoms) if values[atom][0])

    def margin(self, x):
        """Signed distance to the weakest conjunct, used for action contrast."""
        margins = []
        for col, above, magnitude, threshold in self.terms:
            value = np.abs(x[:, col]) if magnitude else x[:, col]
            margins.append(value - threshold if above else threshold - value)
        return np.minimum.reduce(margins)
