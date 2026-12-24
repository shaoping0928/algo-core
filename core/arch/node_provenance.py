"""Translate issued node trials into receipts without rerunning a read or choice."""
from math import isfinite

from .internal_sensing import InternalSensing
from .provenance import OperationRecord


def _read(value, address, *, unread=False):
    if unread:
        state = "unread"
    elif value is None:
        state = "missing"
    elif not isfinite(value):
        state, value = "invalid", None
    else:
        state, value = "observed", float(value)
    return dict(state=state, value=value, address=address)


class NodeProvenance:
    """One lane per observation coordinate, including shared vector node IDs."""

    def __init__(self, collector, index, node_ids, step):
        if collector.fact.index != index:
            raise ValueError("node provenance must identify the issued frame")
        self.collector = collector
        self.node_ids = node_ids
        self.step = step
        self.last = {}

    def _add(self, coord, study, kind, details, **metadata):
        fact = self.collector.fact
        previous = self.last.get(coord)
        ref = fact.op(f"node.{coord}", 0 if previous is None else previous.index + 1)
        # A replacement can be proposed on the same frame as retirement.
        # Its address advances, but it does not inherit the old rule's evidence.
        parent = None if kind == "propose" else previous or study.origin
        if parent is not None and parent.fact.stream != fact.stream:
            parent = None
        self.collector.add(OperationRecord(
            ref, kind, layout="node_reasoning", target=self.node_ids[coord], version=study.born,
            parents=(parent,) if parent else (),
            details=dict(step=self.step, coord=coord, expression=str(study.proposal.expression), shadow=True,
                         **details), **metadata))
        self.last[coord] = ref
        return ref

    def event(self, coord, study, action, details, evidence):
        phase = "discovery" if action == "propose" else "review"
        # Fitting can include the fact that just settled. Only earlier forecasts
        # belong in reads, and gaps in a sparse forecast stream are significant.
        reads = []
        for index in evidence:
            if index == self.collector.fact.index:
                continue
            if reads and reads[-1][1] == index:
                reads[-1] = (reads[-1][0], index + 1)
            else:
                reads.append((index, index + 1))
        ref = self._add(coord, study, action, details, phase=phase, reads=tuple(reads))
        if action in ("propose", "active"):
            study.origin = ref

    def trial(self, study, trial, baseline, actual, gain, extra, utility):
        outcome = dict(baseline=baseline, estimate=trial.estimate, local=trial.local,
                       actual=float(actual), gain=gain, extra=extra, utility=utility)
        trace = trial.trace
        if trace is None:
            # A candidate is checked in full, outside the paid decision budget.
            # Use the issue-time cache, including empty and skipped lookups.
            entry = trial.entry or {}
            unread = entry.get("entry.history") == 0.
            reads = []
            for key, (name, address) in zip(study.proposal.expression.reads, trial.sources,
                                            strict=True):
                observed = _read(trial.validation_reads[key], address, unread=unread)
                reads.append(dict(operand=name, node_id=self.node_ids[key.coord], **observed))
            details = dict(inputs=dict(entry), reads=reads, result=trial.validation_result, **outcome)
            if trial.sensed:
                features = InternalSensing.features(len(reads))
                details["precompute"] = dict(zip(features, trial.sensed, strict=True))
            self._add(trial.coord, study, "validate", details, phase="validation", cost=0.,
                      reads=tuple(address for _, address in trial.sources if address is not None))
            return

        policy = study.policy
        names = {v: k for k, v in policy.bank.input_ids.items()}
        for i, step in enumerate(trace.steps):
            kind = step.action.kind
            options = [dict(kind=o.kind, objects=tuple(map(str, o.objects)),
                            value=o.value, support=o.support) for o in step.options]
            details = dict(revision=trace.revision, remaining=step.remaining, options=options,
                           objects=tuple(map(str, step.action.objects)),
                           readings=dict(zip(policy.names, step.action.readings, strict=True)),
                           inputs={names[k]: v for k, v in step.inputs})
            reads = ()
            if kind == "stop":
                work = 0
                details.update(outcome)
            else:
                work = step.remaining - trace.steps[i + 1].remaining
                if kind == "compute":
                    details["result"] = step.result[0]
                else:
                    key, = step.action.objects
                    value, address = step.result
                    read = _read(value, address)
                    details.update(node_id=self.node_ids[key.coord], address=address,
                                   state=read["state"], result=read["value"])
                    if address is not None:
                        reads = (address,)
            self._add(trial.coord, study, kind, details, reason=step.reason, reads=reads,
                      work=work, cost=work * policy.cost)
