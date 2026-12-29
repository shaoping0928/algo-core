"""Observe committed internal actions on the host's input nodes.

The local edge learner indexes a compact projection of those nodes. Its action
IDs and eligibility trace are independent of the environment's action clock.
Only a successful commitment publishes either a reading or a correction.
"""
from __future__ import annotations

from copy import copy, deepcopy

from .edges import EdgeBank
from .local_error import LocalTransitionLearner
from .nodes import Node, NodeBank
from .types import State


class InternalTransitions:
    def __init__(self, bank, config, *, prefix, fields, actions, proposals, context,
                 lookahead=False, improvement=False, feedback=(), shared=False):
        self.bank = bank
        self.prefix = prefix + "."
        self.fields = tuple(fields)
        self.actions = tuple(actions)
        self.proposals = tuple(proposals)
        self.context = tuple(context)
        self.shared = bool(shared)
        names = ("age", "review", "shadow", "expected", "error", "corrected")
        names += tuple("proposal." + k for k in self.proposals)
        names += tuple("executed." + k for k in (*self.actions, "skip"))
        names += tuple("context." + k for k in self.context)
        names += tuple(side + "." + k for side in ("before", "prediction", "after") for k in self.fields)
        self.lookahead = lookahead
        self.improvement = improvement
        self.feedback = tuple("evaluation." + k for k in feedback)
        names += self.feedback
        if improvement:
            names += tuple("improvement." + k for k in ("initial", "suggested", "candidate", "active"))
        if lookahead:
            names += tuple(f"lookahead.{a}.{k}" for a in self.actions
                           for k in (*self.fields, "prior", "score", "support"))
        register = (bank.register_shared_inputs if self.shared
                    else bank.register_internal_inputs)
        register(self.prefix + k for k in names)
        self._options = dict(trace_max=config.local_trace_max, trace_decay=config.local_trace_decay,
                             error_threshold=config.local_error_threshold, correction_rate=config.local_error_rate)
        self.unified_model = None
        self.reset()

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Pre-planning checkpoints know the total, but not per-action support.
        self.__dict__.setdefault("action_counts", dict.fromkeys(self.actions, 0))
        self.__dict__.setdefault("lookahead", False)
        self.__dict__.setdefault("improvement", False)
        self.__dict__.setdefault("feedback", ())
        self.__dict__.setdefault("shared", False)
        self.__dict__.setdefault("unified_model", None)

    def reset(self):
        projection = NodeBank([Node(i, name, "observed", i, i + 1, True)
                               for i, name in enumerate(self.fields)], input_nodes=())
        self.learner = LocalTransitionLearner(projection, EdgeBank(), **self._options)
        self.latest = {}
        self.count = 0
        self.action_counts = dict.fromkeys(self.actions, 0)

    def _project(self, state, side):
        """Read back the actual host inputs. Never fit on the external vector."""
        prefix = self.prefix + side + "."
        values = [state.node_values[self.bank.input_ids[prefix + k]] for k in self.fields]
        return self.learner.node_bank.annotate(State(values))

    def annotate(self, state):
        return self.bank.annotate_inputs(state, self.latest)

    def frame(self, state, external_action=None):
        return _Frame(self, state, external_action=external_action)

    def advance(self, frame):
        """Called once per real host step, including steps without a decision."""
        record = None
        if frame is not None:
            if frame.owner is not self or frame.closed:
                raise ValueError("foreign or already committed internal frame")
            if frame.record is not None:
                record = frame.commit()
            frame.closed = True
        if record is None and self.prefix + "age" in self.latest:
            self.latest[self.prefix + "age"] += 1
        # A measurement is a pulse on the next state. It may coincide with a
        # new action but never trains another action edge.
        if self.feedback:
            for key in self.feedback:
                self.latest.pop(self.prefix + key, None)
            if frame is not None and frame.feedback:
                self.latest.update((self.prefix + "evaluation." + k, float(v))
                                   for k, v in frame.feedback.items())
        return record


class _Frame:
    """Scratch space owned by one host step. Never attached to the learner."""

    def __init__(self, owner, state, external_action=None):
        self.owner = owner
        self.state = state
        self.external_action = external_action
        self.record = None
        self.prediction = None
        self.lookahead = None
        self.feedback = None
        self.pre_values = None
        self.control = None
        self.closed = False

    @staticmethod
    def _base_values(owner, before, *, proposal, review, shadow, expected, context):
        values = dict(age=0., review=float(review), shadow=float(shadow), expected=expected)
        values.update(("proposal." + k, float(k == proposal)) for k in owner.proposals)
        values.update(("context." + k, float(v)) for k, v in context.items())
        values.update(("before." + k, float(v)) for k, v in before.items())
        return values

    def _annotated(self, values):
        """Clear stale committed prefix outputs, then publish current candidates."""
        owner = self.owner
        update = {
            name: 0.0
            for name in owner.bank.input_ids
            if name.startswith(owner.prefix)
        }
        update.update((owner.prefix + k, v) for k, v in values.items())
        return owner.bank.annotate_inputs(self.state, update)

    def input_state(self):
        """The host state with this decision's pre-action readings visible."""
        if not self.pre_values:
            return self.state
        return self._annotated(self.pre_values)

    def candidate_state(self, before, *, action, proposal, review, shadow, expected, context):
        """Build an uncommitted pre-action state for counterfactual scoring."""
        if self.closed:
            raise ValueError("expected a fresh internal frame")
        owner = self.owner
        values = self._base_values(
            owner, before, proposal=proposal, review=review, shadow=shadow,
            expected=expected, context=context,
        )
        return self._annotated(values)

    def imagine(self, before, actions):
        """Evaluate alternatives from a single pre-action projection without credit."""
        if self.closed or self.record is not None:
            raise ValueError("expected a fresh internal frame")
        owner = self.owner
        view = owner.bank.annotate_inputs(
            self.state, {owner.prefix + "before." + k: v for k, v in before.items()})
        state = owner._project(view, "before")
        predictions = {}
        for action in actions:
            prediction = owner.learner.predict(state, owner.actions.index(action), real=False)
            predictions[action] = dict(zip(owner.fields, map(float, prediction.vector)))
        return predictions

    def begin(self, before, *, action, proposal, review, shadow, expected, reason, context):
        if self.closed or self.record is not None:
            raise ValueError("expected a fresh internal frame")
        owner = self.owner
        self.record = dict(before=before, action=action, proposal=proposal, reason=reason,
                           review=review, shadow=shadow, expected=expected,
                           prediction=None, error=None, corrected=0)
        self.values = self._base_values(
            owner, before, proposal=proposal, review=review, shadow=shadow,
            expected=expected, context=context,
        )
        self.pre_values = dict(self.values)
        if self.lookahead is not None:
            self.record["lookahead"] = self.lookahead
            if owner.lookahead:
                for kind, prediction in self.lookahead["predictions"].items():
                    readings = dict(prediction, prior=self.lookahead["priors"][kind],
                                    score=self.lookahead["scores"][kind],
                                    support=self.lookahead["support"][kind])
                    self.values.update((f"lookahead.{kind}.{k}", v) for k, v in readings.items())
        if action != "skip":
            view = owner.bank.annotate_inputs(
                self.state, {owner.prefix + k: v for k, v in self.values.items()})
            # Prediction only reads the shared edges. Stage the eligibility
            # trace so aborting a settlement cannot leave a ghost action.
            self.staged = copy(owner.learner)
            self.staged.trace = deepcopy(owner.learner.trace)
            self.prediction = self.staged.predict(owner._project(view, "before"),
                                                  owner.actions.index(action), real=True)
            self.record["prediction"] = dict(zip(owner.fields, map(float, self.prediction.vector)))
            self.values.update(("prediction." + k, v) for k, v in self.record["prediction"].items())

    def advice(self, *, initial, suggested, candidate, rule, mode, revision):
        """Report votes separately from both the direct score and actual action."""
        self.record["improvement"] = dict(initial=initial, suggested=suggested, candidate=candidate,
                                          rule=rule, mode=mode, revision=revision)
        if self.owner.improvement:
            self.values["improvement.initial"] = float(initial)
            self.values["improvement.suggested"] = float(suggested)
            self.values["improvement.active"] = float(rule is not None)
            if candidate is not None:
                self.values["improvement.candidate"] = float(candidate)

    def finish(self, after):
        self.record["after"] = after

    def commit(self):
        if self.closed or "after" not in self.record:
            raise ValueError("expected a completed internal decision")
        owner = self.owner
        action = self.record["action"]
        self.values.update(("executed." + k, float(k == action)) for k in (*owner.actions, "skip"))
        self.values.update(("after." + k, v) for k, v in self.record["after"].items())
        latest = {owner.prefix + k: float(v) for k, v in self.values.items()}
        if self.prediction is not None:
            view = owner.bank.annotate_inputs(self.state, latest)
            result = self.staged.observe(self.prediction, owner._project(view, "after"))
            self.record.update(error=result["error"], corrected=result["corrected"])
            latest[owner.prefix + "error"] = result["error"]
            latest[owner.prefix + "corrected"] = result["corrected"]
            owner.learner = self.staged
            owner.count += 1
            owner.action_counts[action] += 1
        if self.control is not None:
            self.record["unified_control"] = dict(self.control)
        owner.latest = latest
        self.closed = True
        return self.record
