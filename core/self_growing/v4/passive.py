"""Read-only excitation during F1, followed by private learning on the same facts.

The computation graph remains acyclic. Associative links are allowed to point
both ways because each response is local, bounded and cannot write a Tape.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Callable, Mapping, Optional

from ..operators import ExprNode, default_atomic_seed
from .memory import MemoryReadHit

if TYPE_CHECKING:
    from .edits import AtomicGraphEditor
    from .kernel import FrozenStep


@dataclass(frozen=True)
class PassiveConfig:
    """Limits are per output port. No editor or plasticity threshold is required."""

    trial_budget: int = 8
    capacity: int = 32
    decay: float = 0.94
    history_span: int = 32

    def __post_init__(self) -> None:
        if any(type(n) is not int or n <= 0 for n in (self.trial_budget, self.capacity, self.history_span)):
            raise ValueError("Passive limits must be positive integers")
        if not 0 < self.decay < 1:
            raise ValueError("Passive decay must be in (0, 1)")


@dataclass(frozen=True)
class PassiveTrial:
    port: str
    expr: ExprNode
    prediction: float
    origin: str
    excitation: float


@dataclass(frozen=True)
class PassiveTrace:
    trials: tuple[PassiveTrial, ...]
    cost: float
    attempts: int


@dataclass
class PassiveSite:
    """Evidence for using an expression *as a forecast*, not as an intermediate."""

    expr: ExprNode
    excitation: float = 0.0
    trials: int = 0
    comparisons: int = 0
    credit: float = 0.0
    gain: float = 0.0
    last_value: float = 0.0

    @property
    def priority(self) -> float:
        return self.excitation + self.credit + self.gain


_ATOMS = default_atomic_seed()


def _change(value: float, previous: Optional[float]) -> float:
    if previous is None:
        return 1.0
    scale = max(abs(value), abs(previous), 1e-12)
    return abs(value / scale - previous / scale) * 0.5


def _relative(reference: float, loss: float) -> float:
    scale = max(reference, loss, 1e-12)
    return reference / scale - loss / scale


class PassiveField:
    def __init__(self, config: PassiveConfig, editor: AtomicGraphEditor) -> None:
        self.config = config
        self.editor = editor
        self.sites: dict[str, dict[tuple, PassiveSite]] = {}
        self.fatigue: dict[str, int] = {}
        self.counters = dict(attempts=0, verified=0, wins=0, ties=0, expired=0, cost=0.0)

    def summary(self) -> dict:
        return {
            **self.counters,
            "sites": {p: len(pool) for p, pool in self.sites.items()},
            "fatigue": dict(self.fatigue),
        }

    def respond(
        self,
        values: Mapping[str, float],
        hits: Mapping[str, Optional[MemoryReadHit]],
        shadow_hits: Mapping[str, tuple[MemoryReadHit, ...]],
    ) -> PassiveTrace:
        """Preview and predict use exactly the same evidence and never change it."""
        trials: list[PassiveTrial] = []
        attempts = 0
        cost = 0.0
        for port in self.editor.graph.target_names:
            cues = shadow_hits[port]
            if hits[port] is not None:
                cues = (*cues, hits[port])
            trace = self._respond_port(port, values, cues)
            trials.extend(trace.trials)
            attempts += trace.attempts
            cost += trace.cost
        return PassiveTrace(tuple(trials), cost, attempts)

    def _respond_port(self, port: str, values: Mapping[str, float],
                      hits: tuple[MemoryReadHit, ...]) -> PassiveTrace:
        graph = self.editor.graph
        cfg = self.config
        pool = self.sites.get(port, {})
        blocked = (*self.editor.forbidden_inputs_by_port.get(port, ()),
                   *self.editor.gate_only_inputs(port))
        allowed = {n: values[n] for n in self.editor._allowed_sources(port)
                   if n in values and not graph.depends_on_any(n, blocked)}
        if not allowed:
            return PassiveTrace((), 0.0, 0)

        # The last settled event is an internal cue. This frame has no label yet.
        history = [h for h in graph.history[-cfg.history_span:] if port in h.targets]
        previous = history[-1].node_values if history else {}
        surprise = 0.
        if history:
            last = history[-1]
            y = last.targets[port]
            surprise = self.editor.kernel._selection_loss(port, y, y - last.residuals.get(port, 0.))
        pressure = surprise / max(surprise, graph.port_base_err_ema[port], 1e-12)
        pulse = {n: _change(v, previous.get(n)) + pressure for n, v in allowed.items()}
        # An internal register can change while the external input stays still.
        # Route its activity back along readable edges, never its target value.
        for nid, node in graph.active_nodes(port).items():
            if nid not in values or graph.depends_on_any(nid, blocked):
                continue
            change = _change(values[nid], previous.get(nid))
            for n in node.deps:
                if n in pulse:
                    pulse[n] = max(pulse[n], change)
        for hit in hits:
            policy = graph.memory.policies.get(hit.policy_id)
            if policy and all(n in pulse for n in policy.key_names):
                for n in policy.key_names:
                    pulse[n] += 1.0 / (1.0 + hit.distance)
        if not any(pulse.values()):
            return PassiveTrace((), 0.0, 0)

        # A common frontier for remembered, incident and newly combined computations.
        # Do not consume editor randomness, update old tapes or assign live credit.
        pending: dict[tuple, tuple[float, ExprNode, str, int]] = {}
        seen: set[tuple] = set()

        def offer(expr: ExprNode, origin: str, strength: float, depth: int = 0) -> None:
            if strength <= 0 or expr.size() > 15 or expr.depth() > 5:
                return
            refs = expr.referenced_vars()
            if not refs or not all(n in allowed for n in refs):
                return
            key = expr.canonical_key()
            if key in seen:
                return
            site = pool.get(key)
            # An attempted path pays for repeating itself. A positive surprise
            # can overcome that cost. Excitation alone cannot monopolize trials.
            score = strength
            if site is not None:
                score = strength / (1.0 + site.excitation) + site.credit + site.gain
            if key not in pending or score > pending[key][0]:
                pending[key] = score, expr, origin, depth

        def incident(expr: ExprNode) -> float:
            return max((pulse.get(n, 0.0) for n in expr.referenced_vars()), default=0.0)

        def neighbors(root: ExprNode, strength: float, depth: int) -> None:
            for child in root.args:
                offer(child, "rule", strength, depth)
            for op in _ATOMS.values():
                if op.arity == len(root.args) and op.name != root.value:
                    offer(ExprNode("call", op.name, root.args), "compose", strength, depth)

        # Shared operands are bidirectional links. A fired parent can recall a
        # constituent even if the editor has forgotten that exact subexpression.
        for nd in graph.nodes.values():
            if nd.target_port != port or nd.stateful or nd.status == "archived" or nd.expr_tree is None:
                continue
            root = nd.expr_tree
            if not all(n in allowed for n in root.referenced_vars()):
                continue
            strength = incident(root)
            neighbors(root, strength, 0)
            if nd.status == "dormant":
                if nd.scale != 1.0:
                    root = ExprNode("call", "mul", (root, ExprNode("const", nd.scale)))
                if nd.bias != 0.0:
                    root = ExprNode("call", "add", (root, ExprNode("const", nd.bias)))
                offer(root, "rule", strength)
        if self.editor.activity is not None:
            for site in self.editor.activity.sites.get(port, {}).values():
                offer(site.expr, "activity", incident(site.expr) * site.excitation)
        for site in pool.values():
            offer(site.expr, "recall", incident(site.expr) * site.excitation)

        # Cold start also works with the editor off. Vary the pair/order on
        # successive settled events so a permanent tie cannot monopolize growth.
        fat = self.fatigue.get(port, 0)
        # Pressure can restore the full budget continuously, including at high fatigue.
        effort = pressure + (1.0 - pressure) / (1.0 + fat / cfg.trial_budget)
        eff_budget = max(1, round(cfg.trial_budget * effort))
        tick = graph.port_count[port]
        names = sorted(allowed, key=pulse.get, reverse=True)
        lead = names[0]
        starter = ExprNode("var", lead)
        strength = pulse[lead]
        if history:
            for n in names[:eff_budget]:
                offer(ExprNode("call", "recall", (ExprNode("var", n),)), "memory", pulse[n])
        offer(starter, "input", strength)

        def spread(expr: ExprNode, energy: float, depth: int) -> None:
            # Every changed computation can wake new readers until the budget is spent.
            refs = expr.referenced_vars()
            others = [n for n in names if n not in refs]
            if others:
                partner = ExprNode("var", others[tick % len(others)])
            for op in _ATOMS.values():
                if op.arity == 1:
                    offer(ExprNode("call", op.name, (expr,)), "compose", energy, depth)
                elif op.arity == 2 and others:
                    offer(ExprNode("call", op.name, (expr, partner)), "compose", energy, depth)

        spread(starter, strength, 0)
        # Siblings reuse the same private intermediate on this port and frame.
        # Keep the original expression for feedback, including on a cache hit.
        cache: dict[ExprNode, Optional[float]] = {}
        reads = 0

        def evaluate(expr: ExprNode) -> Optional[float]:
            nonlocal reads
            if expr not in cache:
                if expr.kind == "call" and expr.value == "recall":
                    # Re-evaluate against this frozen prefix on every tick. Downstream
                    # expressions reuse the result, never a literal from an earlier label.
                    n = expr.args[0].value
                    nearest = min((h for h in reversed(history) if n in h.node_values),
                                  key=lambda h: abs(h.node_values[n] - allowed[n]), default=None)
                    cache[expr] = nearest.targets[port] if nearest else None
                    reads += 1
                elif expr.kind == "call":
                    op = _ATOMS.get(expr.value)
                    args = tuple(evaluate(arg) for arg in expr.args)
                    valid = op is not None and len(args) == op.arity and None not in args
                    cache[expr] = op.fn(*args) if valid else None
                else:
                    cache[expr] = expr.eval_dict(allowed)
            return cache[expr]

        trials = []
        attempts = 0
        cost = 0.0
        while pending and attempts < eff_budget:
            # Rotate ties without perturbing any shared random stream.
            top = max(row[0] for row in pending.values())
            tied = [k for k, row in pending.items() if row[0] == top]
            key = tied[tick % len(tied)]
            score, expr, origin, depth = pending.pop(key)
            if score <= 0:
                break
            seen.add(key)
            attempts += 1
            pred = evaluate(expr)
            if "recall" in expr.called_ops():
                # A retrieved value (including any descendant) is private. It
                # cannot be replayed as a stateless expression or written to Tape.
                origin = "memory"
            if pred is None or not isfinite(pred):
                continue
            prev = pool.get(key)
            response = _change(pred, prev.last_value if prev is not None else None)
            energy = min(1.0, max(response, incident(expr)))
            trials.append(PassiveTrial(port, expr, pred, origin, energy))
            if response > 0 and expr.kind == "call" and attempts < eff_budget:
                next_pulse = (response + pressure) * cfg.decay ** (depth + 1)
                neighbors(expr, next_pulse, depth + 1)
                spread(expr, next_pulse, depth + 1)
        cost += reads * graph.memory.read_cost + (len(cache) - reads) * self.editor.kernel.config.trial_cost
        return PassiveTrace(tuple(trials), cost, attempts)

    def settle(self, frozen: FrozenStep, targets: Mapping[str, float],
               loss: Callable[[str, float, float], float]) -> None:
        trace = frozen.passive
        assert trace is not None
        self.counters["attempts"] += trace.attempts
        self.counters["cost"] += trace.cost
        for port in targets:
            pool = self.sites.setdefault(port, {})
            for key, site in list(pool.items()):
                site.excitation *= self.config.decay
                if site.excitation < 0.01:
                    del pool[key]
                    self.counters["expired"] += 1
        port_attempts: dict[str, int] = {}
        port_wins: dict[str, int] = {}
        for trial in trace.trials:
            p = trial.port
            if p not in targets:
                continue
            y = targets[p]
            actual = loss(p, y, trial.prediction)
            base = loss(p, y, frozen.baseline_preds[p])
            formal = loss(p, y, frozen.formal_preds[p])
            if not all(map(isfinite, (actual, base, formal))):
                continue
            port_attempts[p] = port_attempts.get(p, 0) + 1
            pool = self.sites[p]
            key = trial.expr.canonical_key()
            site = pool.setdefault(key, PassiveSite(trial.expr))
            site.excitation = max(site.excitation, trial.excitation)
            site.last_value = trial.prediction
            site.trials += 1
            rate = max(1.0 / site.trials, 1.0 - self.config.decay)
            site.credit += rate * (_relative(base, actual) - site.credit)
            # Agreement supplies absolute evidence but cannot decide between forecasts.
            if actual != formal:
                site.comparisons += 1
                comparative_rate = max(1.0 / site.comparisons, 1.0 - self.config.decay)
                site.gain += comparative_rate * (_relative(formal, actual) - site.gain)
            self.counters["verified"] += 1
            won = int(actual < formal)
            port_wins[p] = port_wins.get(p, 0) + won
            self.counters["wins"] += won
            self.counters["ties"] += int(actual == formal)
        for p in targets:
            if port_wins.get(p, 0) > 0:
                self.fatigue[p] = 0
            elif port_attempts.get(p, 0) > 0:
                self.fatigue[p] = min(self.fatigue.get(p, 0) + 1, 32)
        for port in targets:
            pool = self.sites[port]
            excess = len(pool) - self.config.capacity
            if excess > 0:
                for key in sorted(pool, key=lambda k: pool[k].priority)[:excess]:
                    del pool[key]
                self.counters["expired"] += excess
