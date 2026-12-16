"""Causal, stream-local recall of discrete transitions from continuous states."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .concepts import ConceptGraph
from .memory_nodes import MemoryContext, MemoryNode, NodeContext
from .memory_readout import MemoryReadout
from .memory_runtime import MemoryRuntime, OperationCandidate
from .register_policy import RegisterPolicy, SelfObservedOperationPolicy


@dataclass(frozen=True)
class RecallConfig:
    capacity: int = 1024
    neighbors: int = 16
    max_order: int = 8
    strength: float = 0.2
    share: float = 0.01
    register_control: bool = False
    allow_advance: bool = True
    operation_concepts: ConceptGraph | None = None
    self_observed_control: bool = False
    self_observation_axes: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        if self.operation_concepts is not None and not self.register_control:
            raise ValueError("operation concepts require register control")
        if self.self_observed_control and not self.register_control:
            raise ValueError("self-observed control requires register control")
        if self.self_observed_control and self.operation_concepts is not None:
            raise ValueError(
                "self-observed control does not use operation concepts"
            )
        for size in (self.capacity, self.neighbors, self.max_order):
            if not isinstance(size, int) or size < 1:
                raise ValueError("memory sizes must be positive integers")
        if not 0 <= self.strength < 1 or not 0 <= self.share <= 1:
            raise ValueError("invalid recall strength or credit sharing rate")


class TransitionMemory:
    """One bounded index and one register bank per stream.

    Records address the state *before* a transition. Only a subsequently
    observed label can complete a record. The circuit and the ordered suffix
    each propose a distribution, competing against the unmodified predictor.
    Credit is updated only on the realized outcome, never on task value.
    """

    routes = ("base", "state", "suffix")

    def __init__(self, config: RecallConfig, width: int, *, register_observer=None):
        if width < 1:
            raise ValueError("positive state width required")
        self.config = config
        self.register_observer = register_observer
        self.keys = np.zeros((config.capacity, width), dtype=np.float32)
        self.histories = np.full((config.capacity, config.max_order), -1, dtype=np.int64)
        self.history = np.full(config.max_order, -1, dtype=np.int64)
        self.records: list[MemoryNode] = []
        self.runtime = MemoryRuntime(
            config.neighbors, policy="lru", schema="discrete-outcome-v1",
        )
        self.bank = self.runtime.bank
        self.reader = MemoryReadout(self.bank, k=config.neighbors, label_field="next")
        if config.register_control:
            self.controller = (
                SelfObservedOperationPolicy(
                    axes=config.self_observation_axes,
                )
                if config.self_observed_control else
                RegisterPolicy(concepts=config.operation_concepts)
            )
        else:
            self.controller = None
        self.weights = np.full(len(self.routes), 1.0 / len(self.routes))
        self.count = 0
        self.order = 0
        self.position = -1
        self._key = None
        self.proposals = None
        self.prediction = None

    def _settle(self, label):
        # Fixed-share log-loss weighting: reallocate a small mass so that a
        # previously unreliable route can recover when the context changes.
        likelihood = self.proposals[:, label]
        if self.controller is not None:
            self.controller.settle(assisted=likelihood[1], base=likelihood[0])
        posterior = self.weights * likelihood
        total = posterior.sum()
        if total > 0:
            share = self.config.share
            self.weights = (1 - share) * posterior / total + share / len(posterior)

        slot = self.count % self.config.capacity
        self.keys[slot] = self._key
        self.histories[slot] = self.history
        context = MemoryContext(episode=0, step=self.position)
        if self.register_observer is not None:
            # The outcome was just confirmed. Its active node is a sparse
            # binding, never a numeric distance between categorical IDs.
            context.schema = "discrete-outcome-v1"
            context.nodes = NodeContext(observed=((label, 0, 1.),))
        node = MemoryNode.from_key(
            self.count, "transition", self._key, {"next": label},
            context=context,
            stats={"count": 1, "support": 1.0},
        )
        if slot == len(self.records):
            self.records.append(node)
        else:
            self.records[slot].active = False
            self.records[slot] = node
        self.count += 1

    def _successors(self, active):
        """Follow a matching transition only if its actual next edge survives."""
        for node in active:
            if node.value["next"] != self.history[0] or node.id + 1 >= self.count:
                continue
            # A skipped unknown label or imagined step can separate adjacent
            # record ids. Never splice such a gap into a remembered trajectory.
            nxt = self.records[(node.id + 1) % self.config.capacity]
            if (nxt.active and nxt.id == node.id + 1
                    and nxt.context.episode == node.context.episode
                    and nxt.context.step == node.context.step + 1):
                yield nxt

    def _read_registers(self, base, indices, view=None):
        successors = []
        if self.controller is not None:
            self.runtime.tick()
            active = self.bank.read()
            if self.config.allow_advance:
                successors = list(self._successors(active))
            if isinstance(self.controller, SelfObservedOperationPolicy):
                if view is None:
                    raise ValueError("self-observed control requires an observation")
                candidates = [OperationCandidate.bypass()]
                if len(indices):
                    candidates.append(OperationCandidate.load())
                if len(active):
                    candidates.append(OperationCandidate.keep())
                if len(successors):
                    candidates.append(OperationCandidate.advance())
                action = self.controller.choose(view, candidates).kind
            else:
                similarity = max((float(n.key @ self._key) for n in active), default=0.)
                action = self.controller.choose(
                    occupancy=len(active) / self.config.neighbors,
                    similarity=similarity, confidence=float(base.max()),
                    match=self.order / self.config.max_order, available=bool(len(indices)),
                    successors=len(successors) / self.config.neighbors,
                )
            if action == "bypass":
                self.runtime.note(OperationCandidate.bypass())
                return base
        else:
            action = "load"
        if action == "load":
            # Only a load scans the continuous keys. Ties favour recent records.
            scores = self.keys[:len(indices)] @ self._key
            best = indices[np.argsort(-scores[indices], kind="stable")[:self.config.neighbors]]
            selected = [self.records[i] for i in best]
            self.runtime.sync(
                selected,
                operation=OperationCandidate.load(),
                clear=self.controller is None,
            )
        elif action == "advance":
            self.runtime.sync(
                successors, operation=OperationCandidate.advance(),
            )
        else:
            self.runtime.note(OperationCandidate.keep())
        result = self.reader.read(self._key)
        if result.scores and result.scores[0] > 0:
            return self._mix(base, result.labels)
        return base

    def _recall(self, base, view=None):
        size = len(self.records)
        self.order = 0
        if not size and self.controller is None:
            return base, base
        indices = (self.count - 1 - np.arange(size)) % self.config.capacity
        all_indices = indices

        # Match the longest supported ordered context, most recent first.
        # No entity names, segment markers or fixed task-specific offsets.
        for depth, symbol in enumerate(self.history):
            if symbol < 0:
                break
            matched = indices[self.histories[indices, depth] == symbol]
            if not len(matched):
                break
            indices = matched
            self.order = depth + 1
        suffix = base
        if self.order:
            selected = indices[:self.config.neighbors]
            votes = {}
            for index in selected:
                label = self.records[index].value["next"]
                votes[label] = votes.get(label, 0.0) + 1.0 / len(selected)
            suffix = self._mix(base, votes)
        return self._read_registers(base, all_indices, view=view), suffix

    def _mix(self, base, votes):
        strength = self.config.strength
        mixed = (1 - strength) * base
        for label, weight in votes.items():
            mixed[label] += strength * weight
        return mixed

    def advance(self, symbol, hidden, base_probs, *, observed=True, valid_target=True):
        """Consume one symbol, then forecast its successor.

        An imagined step advances the query only. Neither its incoming nor
        outgoing transition is eligible for evidence or credit.
        """
        hidden = np.asarray(hidden, dtype=np.float32)
        base = np.asarray(base_probs, dtype=float)
        if hidden.shape != (self.keys.shape[1],) or not np.isfinite(hidden).all():
            raise ValueError("expected a finite state vector of the configured width")
        if (base.ndim != 1 or not isinstance(symbol, (int, np.integer))
                or not 0 <= symbol < len(base) or not np.all(base >= 0)
                or abs(base.sum() - 1.) > 1e-5
                or (self.prediction is not None and base.shape != self.prediction.shape)):
            raise ValueError("expected a valid symbol and probabilities over the same alphabet")
        if observed and valid_target and self._key is not None:
            self._settle(symbol)
        self.position += 1
        self.history[1:] = self.history[:-1]
        self.history[0] = symbol
        self._key = hidden / max(float(np.linalg.norm(hidden)), 1e-12)
        view = None
        if ((self.register_observer is not None and observed)
                or self.config.self_observed_control):
            query = ((symbol, 0, 1.),) if valid_target else ()
            view = self.runtime.observe(
                query, before=(0, self.position), hidden=self._key,
            )
            if self.register_observer is not None and observed:
                self.register_observer(view)
        state, suffix = self._recall(base, view=view)
        self.proposals = np.stack((base, state, suffix))
        self.prediction = self.weights @ self.proposals
        if not observed:
            self._key = None
        return self.prediction.copy()
