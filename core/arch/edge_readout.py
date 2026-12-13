"""Sparse, signed predictions along observed transitions of discrete nodes."""
import numpy as np


class EdgeReadout:
    """One intercept and optional state-dependent coefficients per retained edge.

    EdgeBank supplies topology. Counts never set a logit, and prediction scores
    are never fed back as observations. AdaGrad accumulates only on active edges.
    """

    def __init__(self, size, limit, context_dim, rate):
        self.size = size
        self.limit = limit
        self.context_dim = context_dim
        self.rate = rate
        self.targets = np.zeros((size, limit), dtype=np.int32)
        self.indices = np.zeros_like(self.targets)
        self.weights = np.zeros((1, 1 + context_dim), dtype=np.float32)
        self.squares = np.zeros_like(self.weights)

    def bind(self, bank):
        groups = {}
        for edge in bank.edges_of(kind="transition"):
            if (0 < edge.source < self.size and 0 < edge.target < self.size
                    and edge.action is None and not edge.lag and edge.region is None):
                groups.setdefault(edge.source, []).append(edge)
        # Keep only live identities. Rank changes must not reassign learned credit.
        old = {(s, self.targets[s, j]): self.indices[s, j]
               for s, j in zip(*np.nonzero(self.indices))}
        self.targets.fill(0)
        self.indices.fill(0)
        copy_from = [0]
        for s, edges in groups.items():
            for j, e in enumerate(sorted(edges, key=lambda e: -e.support)[:self.limit]):
                self.targets[s, j] = e.target
                self.indices[s, j] = len(copy_from)
                copy_from.append(old.get((s, e.target), 0))
        self.weights = self.weights[copy_from]
        self.squares = self.squares[copy_from]

    def forward(self, x, hidden, logits):
        """Add sparse messages to destination logits and return a local backward tape."""
        source = x[:, :self.size].argmax(axis=1)
        row, slot = np.nonzero(self.indices[source])
        ids = self.indices[source[row], slot]
        dst = self.targets[source[row], slot]
        message = self.weights[ids, 0]
        if self.context_dim:
            message += np.einsum("ij,ij->i", self.weights[ids, 1:], hidden[row]) / np.sqrt(self.context_dim)
        logits[row, dst] += message
        return row, dst, ids

    def update(self, tape, hidden, grad_logits, grad_hidden):
        """Propagate the exact loss gradient before updating sparse parameters."""
        row, dst, ids = tape
        if not len(ids):
            return
        error = grad_logits[row, dst]
        unique, inverse = np.unique(ids, return_inverse=True)
        gradient = np.zeros((len(unique), self.weights.shape[1]), dtype=np.float32)
        gradient[:, 0] = np.bincount(inverse, weights=error)
        if self.context_dim:
            scaled = error[:, None] * np.float32(1. / np.sqrt(self.context_dim))
            np.add.at(grad_hidden, row, scaled * self.weights[ids, 1:])
            np.add.at(gradient[:, 1:], inverse, scaled * hidden[row])
        # Convert batch-mean derivatives to sums for the per-edge accumulator.
        gradient *= len(hidden)
        self.squares[unique] += gradient * gradient
        self.weights[unique] -= self.rate * gradient / np.sqrt(1. + self.squares[unique])
