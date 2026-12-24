"""Decide which experience to fit, then score the choice on later facts.

The runtime edits a small immutable request. It never gets live models, replay
buffers or evaluation results. Only the final request can cause model writes.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from statistics import fmean

from .adaptive_runtime import RuntimeBinding
from .provenance import OperationRecord, ProvenanceLog
from .targets import chronological, contiguous_spans
from .training_targets import fit_independent, independent_targets
from .transition_kernel import FunctionTransition, TransitionResult, TransitionSpec, TransitionState


def _address(row):
    return int(row.episode), int(row.step)


def _spans(rows):
    """Compact real frame addresses, with an exclusive end step."""
    return [(int(s[0].episode), int(s[0].step), int(s[-1].step) + 1)
            for s in contiguous_spans(rows)]


def _facts(rows):
    """Absolute ranges in the host's frame stream. Never guess missing links."""
    ranges = []
    for row in rows:
        ref = row.info.get("fact_ref")
        if ref is None:
            return None
        if ranges and ranges[-1][1] == ref.index:
            ranges[-1][1] += 1
        else:
            ranges.append([ref.index, ref.index + 1])
    return ranges


def _measure(rows):
    predictions = [r.prediction_error for r in rows if r.info.get("prediction_available")]
    actions = [r.info["action_decision"] for r in rows if "action_decision" in r.info]
    values = dict(rows=len(rows), predicted=len(predictions))
    if rows:
        values.update(reward=fmean(r.signal.dopamine for r in rows),
                      pain=fmean(r.signal.pain for r in rows),
                      done=fmean(r.signal.done for r in rows))
    if predictions:
        values["error"] = fmean(predictions)
    if actions:
        values["decisions"] = len(actions)
        values["decision_cost"] = fmean(a["cost"] for a in actions)
        values["decision_steps"] = fmean(len(a["operations"]) for a in actions)
        planned = [a["plan_called"] for a in actions if "plan_called" in a]
        if planned:
            values["planned"] = fmean(planned)
    return values


@dataclass(frozen=True)
class _Selection:
    includes: tuple[tuple[str, str], ...] = ()
    grow: bool = False
    failure: bool = False


class _Batch:
    """One binding space. Addresses stay local, policy keys are relative."""

    def __init__(self, system, index, fresh, replay, failure, origins):
        self.targets = ("full", *independent_targets(system))
        self.growth = bool(system.config.slot_growth and system.node_bank is not None
                           and index >= system.config.slot_growth_start_round)
        self.failure = chronological(failure) if failure is not None else None
        self.sources = {"replay": chronological(replay)}
        if set(map(_address, fresh)) != set(map(_address, replay)):
            self.sources["fresh"] = chronological(fresh)
        # Only survivors in the bounded replay window can be recalled.
        # A batch that was skipped still has a real collection date.
        older = defaultdict(list)
        for row in self.sources["replay"]:
            lag = index - origins[_address(row)]
            if lag:
                older[lag].append(row)
        for lag, rows in older.items():
            self.sources[f"age.{lag}"] = rows
        self.keys = {name: set(map(_address, rows)) for name, rows in self.sources.items()}

    def initial(self, fresh, previous):
        nodes = {f"fresh.{k}": v for k, v in _measure(fresh).items()}
        for name, rows in self.sources.items():
            if name != "fresh":
                nodes.update((f"{name}.{k}", v) for k, v in _measure(rows).items())
        if self.failure is not None:
            nodes.update((f"failure.{k}", v) for k, v in _measure(self.failure).items())
        nodes["growth.available"] = self.growth
        # Equal-sized batches and their unions can have different histories.
        # Keep the actual argument choices visible after the call as well.
        previous_sources = previous.get("sources", {})
        for target in self.targets:
            nodes[f"previous.{target}.rows"] = previous.get("targets", {}).get(target, 0)
            for name in self.sources:
                nodes[f"previous.{target}.{name}"] = name in previous_sources.get(target, ())
        return TransitionState(nodes).with_values(self._read(_Selection()))

    def _read(self, selection):
        values = {"output": selection, "selected.grow": selection.grow,
                  "selected.failure": selection.failure}
        for target in self.targets:
            values[f"selected.{target}.rows"] = sum(
                len(self.sources[name]) for t, name in selection.includes if t == target)
            for name in self.sources:
                values[f"selected.{target}.{name}"] = (target, name) in selection.includes
        return values

    def _options(self, current):
        selected = defaultdict(set)
        for target, source in current.includes:
            selected[target].update(self.keys[source])
        for target in self.targets:
            # A full fit owns all the coupled updates. Independent heads may
            # each use a different union, in the order the runtime selected.
            if selected and (target == "full") != ("full" in selected):
                continue
            for name, keys in self.keys.items():
                if not keys or not keys.isdisjoint(selected.get(target, ())):
                    continue
                choice = replace(current, includes=(*current.includes, (target, name)))
                if not selected and target == "full":
                    choice = replace(choice, grow=self.growth,
                                     failure=name == "replay" and self.failure is not None)
                yield ("training.include", target, name), choice
        if "full" in selected:
            if self.growth:
                yield ("training.set", "grow", not current.grow), replace(current, grow=not current.grow)
            if self.failure is not None:
                yield ("training.set", "failure", not current.failure), replace(
                    current, failure=not current.failure)

    def bindings(self, state):
        current = state.values["output"]
        if not isinstance(current, _Selection):
            raise ValueError("invalid training selection")
        for (op, *objects), choice in self._options(current):
            def apply(snapshot, selection=choice):
                return TransitionResult(True, snapshot.with_values(self._read(selection)))

            spec = TransitionSpec(op, inputs=("output",), outputs=("output",))
            initial = not current.includes and objects == ["full", "replay"]
            yield RuntimeBinding(FunctionTransition(spec, apply), tuple(objects), initial=initial)

    def execute(self, system, run):
        # Reconstruct from successful calls before the first write. Custom
        # computations may contribute nodes but cannot forge a training batch.
        selection = _Selection()
        for step in run.trace.steps:
            if step.action.kind == "call" and step.result[0]:
                op, _, *args = step.action.objects
                selection = dict(self._options(selection)).get((op, *args))
                if selection is None:
                    raise ValueError("unavailable training binding")
        if not isinstance(run.output, _Selection) or selection != run.output:
            raise ValueError("unconfirmed training selection")

        batches = {}
        for target, source in selection.includes:
            batches.setdefault(target, []).extend(self.sources[source])
        batches = {name: chronological(rows) for name, rows in batches.items()}
        for target, rows in batches.items():
            if target == "full":
                system._fit_round(rows, self.failure if selection.failure else None, selection.grow)
            else:
                fit_independent(system, target, rows)
        report = dict(targets={name: len(rows) for name, rows in batches.items()},
                      sources={t: [s for k, s in selection.includes if k == t] for t in batches},
                      spans={name: _spans(rows) for name, rows in batches.items()},
                      growth_requested=selection.grow,
                      value_override=_spans(self.failure) if selection.failure else None)
        if system.training_provenance is not None:
            report["facts"] = {name: _facts(rows) for name, rows in batches.items()}
            if selection.failure:
                report["facts"]["value_override"] = _facts(self.failure)
        # Publish only the confirmed request, never speculative operands or
        # a score for the training whose consequences we have yet to observe.
        nodes = {f"training.{name}": value for name, value in self._read(selection).items()
                 if name != "output"}
        nodes["training.cost"] = run.trace.cost
        return report, nodes


def _step(step):
    action = step.action
    chosen = next(o for o in step.options if (o.kind, o.objects) == (action.kind, action.objects))
    return dict(kind=action.kind, objects=action.objects, reason=step.reason,
                options=len(step.options), support=chosen.support, estimate=chosen.value,
                rule=chosen.rule, result=step.result[:2])


class TrainingStream:
    """One run of delayed credit. No synthetic terminal reward or cross-run join."""

    def __init__(self, system):
        runtime = system.training_decisions
        if runtime.pending is not None:
            raise RuntimeError("cannot start training with a pending decision")
        self.runtime, self.score = runtime, system._training_score
        self.origins = {}
        self.pending = self.report = None
        # Training and actions settle on different clocks. A round must not
        # overwrite the action receipt on its last frame or fabricate a frame.
        tree = system.experience_tree
        self.log = None
        if tree is not None and tree.provenance is not None:
            self.source = tree.provenance.stream
            self.log = ProvenanceLog(f"{self.source}.training.{len(tree.frames)}",
                                     capacity=tree.provenance.capacity)
        system.training_provenance = self.log

    def observe(self, index, fresh):
        if self.pending is None:
            return
        if not fresh:
            self.cancel()
            return
        observed = _measure(fresh)
        utility = (float(self.score(deepcopy(tuple(fresh)))) if self.score is not None
                   else observed["reward"] - observed["pain"])
        batch = self.log.collect(self.pending.trace.revision) if self.log is not None else None
        self.runtime.settle(self.pending, utility, observation=observed, provenance=batch)
        if batch is not None:
            terminal = batch.fact.op("runtime", len(self.pending.trace.steps) - 1)
            batch.add(OperationRecord(
                batch.fact.op("training", 0), "fit" if self.report["targets"] else "skip",
                phase="training", parents=(terminal,), details=dict(
                    frame_stream=self.source, inputs=self.report["facts"], feedback=_facts(fresh),
                    growth_requested=self.report["growth_requested"])))
            self.log.commit(batch)
            self.report["receipt"] = (batch.fact.stream, batch.fact.index)
        self.pending = None
        self.report.update(feedback_round=index, feedback=observed, utility=utility)

    def train(self, system, index, fresh, replay, failure):
        self.origins.update((_address(row), index) for row in fresh)
        self.origins = {_address(row): self.origins[_address(row)] for row in replay}
        batch = _Batch(system, index, fresh, replay, failure, self.origins)
        state = batch.initial(fresh, self.report or {})
        self.pending = self.runtime.issue(state, bindings=batch.bindings)
        executed, system._training_inputs = batch.execute(system, self.pending)
        trace = self.pending.trace
        self.report = dict(executed, steps=[_step(s) for s in trace.steps], cost=trace.cost,
                           utility=None, feedback_round=None, feedback=None)
        return self.report

    def cancel(self):
        if self.pending is not None and self.runtime.pending is self.pending:
            self.runtime.cancel(self.pending)
        self.pending = None
