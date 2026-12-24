"""Export a settled direct-Q register decision without running it again."""
from dataclasses import asdict
from math import isfinite

from .provenance import OperationCollector, OperationRecord


def record_registers(collector: OperationCollector, tree, frame, info):
    step = info.get("register_step")
    if step is None or step.before != (frame.episode, frame.step):
        return

    # RegisterSession starts at zero each episode. ExperienceTree commits
    # contiguous steps, so this also works after the frames move to disk.
    origin = collector.fact.index - frame.step
    reads, parents = [], []
    for content, source in ((step.read, step.source), (step.second_read, step.second_source)):
        if not content or source is None or not 0 <= source < frame.step:
            continue
        index = origin + source
        reads.append((index, index + 1))
        writer = tree.provenance.fact(index).op("register", 0)
        receipt = tree.provenance.get(writer)
        # A live binding outlasts a bounded log. Preserve its source address
        # even if the writer's details have already aged out.
        if ((receipt is not None and receipt.details.get("written"))
                or (receipt is None and tree.provenance.status(writer) == "expired")):
            parents.append(writer)

    trace = step.operation_trace
    gain = info.get("register_self_supervised_gain")
    # As in OperationMonitor, a bypass/write placeholder is not feedback.
    # The auxiliary head has no independent gain for either part of a pair.
    measured = (len(trace) == 1 and trace[0].kind in ("read", "merge")
                and step.read and not step.second_read and reads
                and gain is not None and isfinite(gain))
    collector.add(OperationRecord(
        collector.fact.op("register", 0), "register_step",
        parents=tuple(parents), reads=tuple(reads), layout="observed-state-v1",
        target="direct_q", version=step.version, work=step.operations,
        cost=float(sum(op.cost for op in trace)),
        details=dict(operation_trace=tuple(asdict(op) for op in trace),
                     query=step.query, read=step.read, second_read=step.second_read,
                     written=step.written, derived=step.derived, exploring=step.exploring,
                     self_supervised_gain=float(gain) if measured else None),
    ))
