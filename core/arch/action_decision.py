"""Bind current host inputs and optional planning to one runtime trajectory."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

from .decision_runtime import DecisionRuntime, RuntimeRun
from .transition_kernel import TransitionState


@dataclass(frozen=True)
class ActionDecision:
    runtime: DecisionRuntime
    run: RuntimeRun
    initial: int | None
    action: int

    @classmethod
    def issue(cls, system, state, initial, *, history, learn,
              forecast=None, start=False, scratch=None):
        runtime = system.action_decisions
        # Copy only current scalar values. Operators never receive the host,
        # its mutable replay buffers, or a reference to its policy.
        values = {f"x{i}": float(x) for i, x in enumerate(state.as_array())}
        if getattr(system, "_training_inputs", None):
            values.update(system._training_inputs)
        inputs = getattr(system.node_bank, "input_values", None)
        if inputs is not None:
            values.update((f"input.{name}", float(x)) for name, x in inputs(state).items())
        actions = {"actions": system.action_space}
        attention = {}
        if getattr(runtime, "attention", None) is not None:
            predictions = {}
            if forecast is not None and not start:
                indices = (state.observed_mask.nonzero()[0] if state.observed_mask.size
                           else range(system.encoder.dim))
                if len(indices) == len(forecast):
                    predictions = {f"x{i}": float(x) for i, x in zip(indices, forecast)}
            attention = dict(predictions=predictions, start=start, scratch=scratch)
        if initial is None:
            # A fresh frame cannot inherit an earlier plan. Keep the live
            # policy and its history out of the operator's state snapshot.
            if hasattr(system.policy, "last_plan"):
                system.policy.last_plan = None

            def plan():
                nonlocal initial
                if initial is not None:
                    raise RuntimeError("plan can only be called once per action")
                actor = system.behavior if learn else system.policy
                initial = int(actor.act(state, history=history))
                return initial

            run = runtime.issue(TransitionState(values, artifacts=actions), learn=learn,
                                plan=plan, **attention)
        else:
            values["initial"] = initial
            values[runtime.output] = initial
            run = runtime.issue(TransitionState(values, artifacts=actions), learn=learn, **attention)
        action = run.output
        # Never truncate fractional predictions into an unrelated action.
        if (isinstance(action, bool) or not isinstance(action, Real)
                or action not in system.action_space):
            if learn:
                runtime.cancel(run)
            raise ValueError("decision output must be a legal action")
        if action != initial and hasattr(system.policy, "last_plan"):
            system.policy.last_plan = None
        return cls(runtime, run, initial, int(action))

    @property
    def changed(self):
        # Direct decisions have no observed proposal to compare against.
        return self.initial is not None and self.action != self.initial

    @property
    def used_plan(self):
        return self.initial == self.action

    @property
    def operations(self):
        return tuple(step.action.kind for step in self.run.trace.steps)

    def settle(self, transition, batch):
        signal = transition.signal
        utility = float(signal.dopamine) - float(signal.pain)
        observation = None
        if self.runtime.feedback:
            observation = dict(next_obs=tuple(map(float, transition.next_obs.flat)),
                               dopamine=float(signal.dopamine), pain=float(signal.pain),
                               done=bool(signal.done))
        self.runtime.settle(self.run, utility, provenance=batch, observation=observation)
        summary = dict(initial=self.initial, action=self.action, changed=self.changed,
                       operations=self.operations, reason=self.run.trace.steps[-1].reason,
                       cost=self.run.trace.cost, utility=utility)
        if getattr(self.runtime, "autonomous", False):
            summary["plan_called"] = self.initial is not None
        if self.run.attention:
            # Full per-step receipts live in the optional provenance log.
            summary["attention"] = dict(nominations=self.run.attention[0]["native"],
                                        **self.runtime.attention_feedback)
        return summary

    def cancel(self):
        if self.runtime.pending is self.run:
            self.runtime.cancel(self.run)
