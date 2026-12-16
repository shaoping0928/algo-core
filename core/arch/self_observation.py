"""Read-only, pre-decision observations of a bounded memory working set."""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite

import numpy as np

from .memory_nodes import MemoryContext, MemoryNode, NodeContext
from .memory_registers import MemoryRegisterBank
from .memory_runtime import MemoryRuntime, OperationCandidate


# Node IDs identify columns, never distances. A missing component is unknown,
# not an observed zero. Local offsets distinguish coordinates of a vector node.
Components = tuple[tuple[int, int, float], ...]


def _components(items) -> Components:
    result = tuple(sorted((int(n), int(i), float(v)) for n, i, v in items))
    if any(n < 0 or i < 0 or not isfinite(v) for n, i, v in result):
        raise ValueError("expected finite observed components, not input-node IDs")
    if len({(n, i) for n, i, _ in result}) != len(result):
        raise ValueError("duplicate component")
    return result


def observed_components(state) -> Components:
    """Only the observed slices of an annotated State, without value inputs."""
    if state.node_ids.size != state.dim or state.observed_mask.size != state.dim:
        raise ValueError("self-observation requires an annotated state")
    offsets = {}
    parts = []
    for n, visible, value in zip(state.node_ids, state.observed_mask, state.vector):
        offset = offsets.get(n, 0)
        offsets[n] = offset + 1
        if visible:
            parts.append((n, offset, value))
    return _components(parts)


@dataclass(frozen=True)
class Binding:
    slot: int
    generation: int
    record: int
    source: tuple[int, int]
    schema: str | None
    level: int
    age: int
    support: float
    content: Components
    similarity: float | None

    def relation(self, query: Components):
        """Coverage, mean absolute difference, mean product and validity."""
        values = {(n, i): v for n, i, v in self.content}
        common = [(x, values[n, i]) for n, i, x in query if (n, i) in values]
        count = len(common)
        if not count:
            return 0., 0., 0., 0.
        return (count / len(query), fsum(abs(x-y) for x, y in common) / count,
                fsum(x*y for x, y in common) / count, 1.)


@dataclass(frozen=True)
class RegisterObservation:
    """An immutable snapshot. Addresses are available only for attribution."""

    before: tuple[int, int]
    schema: str | None
    capacity: int
    query: Components
    bindings: tuple[Binding, ...]

    names = ("register.occupancy", "register.coverage", "register.distance",
             "register.product", "register.comparable")

    @classmethod
    def capture(cls, bank, query, *, before, schema, hidden=None):
        bindings = []
        if hidden is not None:
            hidden = bank._normalize(np.asarray(hidden, dtype=float).reshape(-1))
            if not np.isfinite(hidden).all():
                raise ValueError("invalid hidden observation")
        for slot in bank.visible_slots(before, schema=schema):
            node = slot.node
            ctx = node.context
            if ctx.step is None or ctx.schema != schema:
                continue
            content = _components(getattr(ctx.nodes, "observed", ()))
            similarity = None
            key = node.keys.hidden
            if (hidden is not None and key is not None and key.size == hidden.size
                    and np.isfinite(key).all() and hidden.any() and key.any()):
                similarity = float(hidden @ bank._normalize(key))
            bindings.append(Binding(
                slot.id, slot.generation, node.id, (ctx.episode, ctx.step),
                ctx.schema, ctx.level, slot.age, node.stats.support, content, similarity,
            ))
        return cls(tuple(before), schema, len(bank.slots), _components(query), tuple(bindings))

    def features(self):
        rows = [b.relation(self.query) for b in self.bindings]
        valid = [row for row in rows if row[-1]]
        return (len(rows) / self.capacity,
                max((row[0] for row in valid), default=0.),
                min((row[1] for row in valid), default=0.),
                max((row[2] for row in valid), default=0.),
                len(valid) / self.capacity)

    @classmethod
    def feature_names(cls, axes=()):
        return cls.names + tuple(
            f"register.{n}.{i}.{field}" for n, i in axes
            for field in ("mean", "present", "product", "paired", "similarity_product", "keyed")
        )

    def annotate(self, state, layout, axes=()):
        """Publish input nodes on a copy, never on the live predictor."""
        axes = tuple(axes)
        names = self.feature_names(axes)
        if any(name not in layout.input_ids for name in names):
            raise ValueError("missing register input layout")
        return layout.annotate_inputs(state, dict(zip(names, self.project(axes))))

    def project(self, axes=()):
        """Preserve within-record associations before pooling across slots."""
        columns = {}
        products = {}
        keyed = {}
        for binding in self.bindings:
            _, _, product, paired = binding.relation(self.query)
            for n, i, value in binding.content:
                columns.setdefault((n, i), []).append(value)
                if paired:
                    products.setdefault((n, i), []).append(value * product)
                if binding.similarity is not None:
                    keyed.setdefault((n, i), []).append(value * binding.similarity)
        result = list(self.features())
        for axis in axes:
            for group in (columns, products, keyed):
                values = group.get(axis)
                result.extend((fsum(values) / len(values), 1.) if values else (0., 0.))
        return np.asarray(result)

    @staticmethod
    def batch(views, axes=()):
        axes = tuple(axes)
        views = tuple(views)
        if len({v.schema for v in views}) > 1:
            raise ValueError("mixed register schemas")
        return np.asarray([view.project(axes) for view in views], dtype=float).reshape(
            -1, len(RegisterObservation.feature_names(axes)))


class RecentObservations:
    """Episode-local FIFO for control paths without a register policy.

    Publish the previous real observations before inserting the current one.
    Lifetime is one episode, independent of the replay store and learner.
    """

    def __init__(self, episode, slots, sink):
        if not isinstance(slots, int) or slots <= 0:
            raise ValueError("expected a positive register capacity")
        self.episode = episode
        self.runtime = MemoryRuntime(
            slots, policy="lru", schema="observed-state-v1",
        )
        self.bank = self.runtime.bank
        self.sink = sink
        self.step = 0

    def observe(self, state):
        query = observed_components(state)
        self.runtime.tick()
        self.sink(self.runtime.observe(
            query, before=(self.episode, self.step),
        ))
        self.runtime.write(MemoryNode(
            self.step, "observation",
            context=MemoryContext(episode=self.episode, step=self.step,
                                  schema="observed-state-v1",
                                  nodes=NodeContext(observed=query)),
            stats={"count": 1, "support": 1.},
        ), operation=OperationCandidate.write())
        self.step += 1
