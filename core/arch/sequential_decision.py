"""Choose one internal operation at a time, including when to stop.

Each kind denotes one currently bound operation. Handles and diagnostic
outputs stay out of the model. The host exposes all relevant differences via
named, discrete readings, refreshing them and the bindings after each call.
Only factual, settled trajectories train the bounded value table.
"""
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import fmean

from .internal_decision import InternalAction
from .nodes import Node, NodeBank
from .types import Signal, State, StateTransition


@dataclass(frozen=True)
class DecisionOption:
    kind: str
    objects: tuple
    value: float | None
    support: int


@dataclass(frozen=True)
class DecisionStep:
    action: InternalAction
    remaining: int
    options: tuple[DecisionOption, ...]
    reason: str
    result: tuple
    inputs: tuple[tuple[int, float], ...] = ()


@dataclass(frozen=True)
class DecisionTrace:
    revision: int
    steps: tuple[DecisionStep, ...]
    cost: float


@dataclass(frozen=True)
class _Estimate:
    value: float | None = None
    support: int = 0
    samples: tuple = ()

    def option(self, kind, objects):
        return DecisionOption(kind, objects, self.value, self.support)


class SequentialDecisionPolicy:
    """Finite-horizon Q learning on an internal clock.

    Observe returns (readings, {kind: handles}). A State can carry additional
    internal input nodes beside the discrete readings in its vector. Keep
    these on the actual transition without keying the table on raw floats.
    Execute receives only the selected InternalAction, changes the host's
    working state and returns a tuple for diagnostics. Every execution
    consumes one unit. The implicit
    stop action consumes none and leaves the current output with the host.
    Settle once with the utility of that output, before operating costs.
    """

    def __init__(self, names, kinds, *, cost=.05, exploration=.15, seed=0,
                 capacity=4096, window=64, revalue=True):
        self.names, self.kinds = tuple(names), tuple(kinds)
        if (not self.names or not self.kinds or "stop" in self.kinds
                or any(not isinstance(k, str) or not k for k in self.names + self.kinds)):
            raise ValueError("expected node and operation names, stop is reserved")
        columns = self.names + ("remaining",) + tuple("available." + k for k in self.kinds)
        if len(set(columns)) != len(columns):
            raise ValueError("duplicate internal decision columns")
        if (any(type(n) is not int or n < 1 for n in (capacity, window))
                or type(seed) is not int or type(cost) not in (int, float)
                or not isfinite(cost) or cost < 0 or type(exploration) not in (int, float)
                or not 0 <= exploration <= 1 or type(revalue) is not bool):
            raise ValueError("invalid sequential decision configuration")
        self.bank = NodeBank([Node(i, k, "observed", i, i + 1, True)
                              for i, k in enumerate(columns)], input_nodes=())
        self.actions = ("stop",) + self.kinds
        self.cost, self.exploration, self.seed = float(cost), exploration, seed
        self.capacity, self.window, self.revalue = capacity, window, revalue
        self.count = 0
        self.pending = None
        self._values = OrderedDict()

    def _vector(self, readings, remaining, legal):
        return readings + (float(remaining),) + tuple(float(k in legal) for k in self.kinds)

    def _choose(self, options, remaining, rng, *, probe=None):
        if not remaining:
            return options[0], "budget"
        if len(options) == 1:
            return options[0], "exhausted"
        known = [o for o in options if o.support]
        if rng is not None:
            if probe is not None and probe >= 0:
                if probe == 0:
                    return options[0], "probe-stop"
                return rng.choice(options[1:]), "probe"
            if len(known) < len(options):
                return rng.choice([o for o in options if not o.support]), "trial"
            if probe is None and rng.random() < self.exploration:
                return rng.choice(options), "explore"
        # Stop safely on a completely unseen state in frozen evaluation.
        # Stop also wins ties, with no dependence on provider ordering.
        if not known:
            return options[0], "unseen"
        return max(known, key=lambda o: o.value), "greedy"

    def run(self, observe, execute, *, budget, learn=False, sequence_exploration=False):
        """Optionally draw a bounded path length once during training.

        Only providers for safe internal operations should opt in. A probe
        still obeys every legality mask and pays the cost of every operation.
        Sample shorter prefixes too, so that intermediate stops get evidence
        even if the greedy policy never starts the path.
        """
        if type(budget) is not int or budget < 0 or not isfinite(budget * self.cost):
            raise ValueError("expected a nonnegative integer budget with finite cost")
        if learn and self.pending is not None:
            raise RuntimeError("settle or cancel the previous trajectory first")
        rng = Random(self.seed + self.count) if learn else None
        # None uses independent step exploration. In sequence mode a
        # negative countdown denotes ordinary greedy/trial decisions.
        probe = None
        if sequence_exploration and learn and budget:
            probe = rng.randint(1, budget) if rng.random() < self.exploration else -1
        steps = []
        for remaining in range(budget, -1, -1):
            readings, bindings = observe()
            inputs = ()
            if isinstance(readings, State):
                inputs = tuple(readings.node_values.items())
                if any(not isfinite(v) for _, v in inputs):
                    raise ValueError("non-finite internal input")
                readings = readings.vector
            readings = tuple(map(float, readings))
            if len(readings) != len(self.names) or not all(map(isfinite, readings)):
                raise ValueError("invalid internal readings")
            if (not isinstance(bindings, Mapping) or any(
                    k not in self.kinds or not isinstance(v, tuple) for k, v in bindings.items())):
                raise ValueError("expected one tuple of handles per available operation")
            legal = {"stop": ()}
            if remaining:
                legal.update((k, bindings[k]) for k in self.kinds if k in bindings)
            key = self._vector(readings, remaining, legal)
            values = self._values.get(key, {})
            options = tuple(values.get(k, _Estimate()).option(k, obj) for k, obj in legal.items())
            choice, reason = self._choose(options, remaining, rng, probe=probe)
            action = InternalAction(choice.kind, choice.objects, readings)
            result = () if action.kind == "stop" else execute(action)
            if not isinstance(result, tuple):
                raise TypeError("an internal operation must return a tuple")
            steps.append(DecisionStep(action, remaining, options, reason, result, inputs))
            if action.kind == "stop":
                break
            if probe is not None and probe > 0:
                probe -= 1
        trace = DecisionTrace(self.count, tuple(steps), (len(steps) - 1) * self.cost)
        if learn:
            self.pending = trace
        return trace

    def _check(self, trace):
        if self.pending is None or trace is not self.pending:
            raise ValueError("expected the pending learning trajectory")

    def cancel(self, trace):
        self._check(trace)
        self.pending = None

    def _backup(self, old, cost, successor, continuation):
        # Keep the same visit frequencies and window in both arms. Revisit
        # only successors that actually offered a decision. Evicted states
        # retain the original estimate. A replay never counts as a new trial.
        key = successor if self.revalue else None
        recent = (*old.samples, (key, continuation))[-self.window:]
        best = {} if key is None else {key: continuation}
        for k, _ in recent:
            if k is not None and k not in best and k in self._values:
                best[k] = max(v.value for v in self._values[k].values())
        value = fmean(best.get(k, q) for k, q in recent) - cost
        if not isfinite(value):
            raise ValueError("nonfinite internal value update")
        return _Estimate(value, old.support + 1, recent)

    def settle(self, trace, utility):
        """Back up the best *observed legal* continuation, last step first.

        The final stop alone receives feedback. Earlier operations pay their
        own cost and bootstrap from real next decisions. By default we
        revisit their values when the operation is tried again.
        """
        self._check(trace)
        utility = float(utility)
        if not isfinite(utility) or not isfinite(utility - trace.cost):
            raise ValueError("expected finite feedback")
        keys = [self._vector(s.action.readings, s.remaining, {o.kind for o in s.options})
                for s in trace.steps]
        states = [self.bank.annotate(State(key, node_values=dict(s.inputs)))
                  for key, s in zip(keys, trace.steps)]
        rows, updates = [], []
        continuation = 0.
        for i in reversed(range(len(keys))):
            kind = trace.steps[i].action.kind
            done = kind == "stop"
            signal = Signal(dopamine=utility if done else -self.cost, done=done)
            successor = states[i] if done else states[i + 1]
            rows.append(StateTransition(states[i], self.actions.index(kind), successor,
                                        signal, episode=self.count, step=i))
            values = self._values.get(keys[i], {}).copy()
            # With no choice left, the measured outcome belongs directly
            # to this path, even when distinct paths end in identical nodes.
            forced = done or len(trace.steps[i + 1].options) == 1
            values[kind] = self._backup(values.get(kind, _Estimate()), 0. if done else self.cost,
                                        None if forced else keys[i + 1],
                                        utility if forced else continuation)
            # Remaining budget strictly decreases. Each key occurs at most
            # once in this trajectory and includes the complete legal mask.
            continuation = max(v.value for v in values.values())
            updates.append((keys[i], values))
        for key, values in updates:
            self._values[key] = values
            self._values.move_to_end(key)
            if len(self._values) > self.capacity:
                self._values.popitem(last=False)
        self.count += 1
        self.pending = None
        return tuple(reversed(rows))
