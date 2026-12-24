"""Join real host actions and pool settlements to the committed frame.

These adapters inspect issued values only. They never choose, forecast, or
update the learner. Shadows and measurements are separate from live actions.
"""
from dataclasses import asdict

from .provenance import OperationRecord
from .register_provenance import record_registers


def record_stage(batch, query, frame, baseline, hit, actual):
    for i, (action, (source, value, path, roots)) in enumerate(query.plans.items()):
        parents = []
        for root in roots or ():
            address = batch.resolve(root.step)
            if address is not None:
                parents.append(address.op("pointer", root.index))
        batch.add(OperationRecord(
            batch.fact.op("stage.plan", i), "stage_recall", phase="planning",
            status=("selected" if action == frame.action and not getattr(query, "action_changed", False)
                    else "alternative"),
            target=action, layout=query.owner.config.target, parents=tuple(parents),
            version=roots[0].step if roots else None,
            reads=tuple((j, j + 1) for j in query.trace[action]),
            details=dict(source=source, prediction=batch.symbol(value),
                         path=asdict(path) if path else None)))

    # Read addresses come from the frozen forecast, even in shadow-only
    # mode. Fuzzy fallback never inherits the exact model's baseline vote.
    answer = batch.fact.op("pointer.answer", 0)
    parents = (answer,)
    records = ()
    if hit.source == "exact":
        records = (hop.record for route in hit.exact_forecast.routes for hop in route)
    elif hit.source == "fuzzy":
        parents = ()
        candidate = hit.fuzzy_forecast.candidate
        records = candidate.path or (candidate.node_id,)
    addresses = dict.fromkeys(batch.addresses[n] for n in records if n in batch.addresses)
    batch.add(OperationRecord(
        batch.fact.op("stage", 0), "stage_recall", phase="forecast",
        status="trial", target=frame.action, parents=parents,
        reads=tuple((i, i + 1) for i in addresses), layout=query.owner.config.target,
        details=dict(source=hit.source, baseline=batch.symbol(baseline),
                     prediction=batch.symbol(hit.value), actual=batch.symbol(actual),
                     audit=query.audit)))


def record_pool(batch, before, after, frame):
    if before is None:
        return
    answer = batch.fact.op("pointer.answer", 0)

    def sources(trial):
        # The query clock can be absent. The paired trial itself knows its
        # owner even after the corresponding receipts fall out of the log.
        if trial is None:
            return (answer,)
        return (answer, *(p for p in trial.origins if p.fact.stream == batch.fact.stream))

    parents = sources(before.active)
    if frame is not None and frame.record is not None:
        trial = after.active
        choice = trial.review or trial.choice
        record = frame.record
        evaluated = not record["review"] or trial.review is not None
        batch.add(OperationRecord(
            batch.fact.op("pool", 0), record["action"], phase="review",
            status="skipped" if record["action"] == "skip" else "executed",
            target="rule_pool", version=choice.revision if evaluated else None, reason=record["reason"],
            layout="review" if record["review"] else "initial", parents=parents,
            details=dict(decision=record, step=batch.clock,
                         objects=[asdict(p) for p in choice.action.objects],
                         readings={k.removeprefix("context."): v for k, v in frame.values.items()
                                   if k.startswith("context.")} if evaluated else {},
                         evaluated=choice.evaluated if evaluated else 0)))
    if after.last is not None and after.last is not before.last:
        outcome = after.last
        batch.add(OperationRecord(
            batch.fact.op("pool.outcome", 0), "comparison", phase="feedback",
            version=outcome.choice.revision, target="rule_pool", parents=parents,
            details=dict(step=batch.clock, baseline=outcome.baseline,
                         alternative=outcome.alternative, gain=outcome.gain,
                         review_gain=after.last_review.gain if after.last_review else None)))
    if frame is not None and frame.feedback:
        # A background evaluation can finish alongside a newer decision.
        owner = before.following or before.active
        batch.add(OperationRecord(
            batch.fact.op("pool.feedback", 0), "evaluation", phase="feedback",
            version=owner.choice.revision, target="rule_pool", parents=sources(owner),
            details=dict(step=batch.clock, measurement=frame.feedback)))


def record_host(batch, tree, info):
    frame = tree.frames[batch.fact.index]
    record_registers(batch, tree, frame, info)
    audit = info.get("stage_recall_audit") or info.get("stage_recall_skip")
    if audit and not any(r.ref.lane == "stage" for r in batch.operations):
        batch.add(OperationRecord(
            batch.fact.op("stage", 0), "stage_recall", phase="forecast",
            status="skipped", reason=audit.get("skipped", audit.get("reason")), details=audit))
    # Only the actual planner path counts here. The settled pointer answer
    # was issued for the chosen action, and is not evidence it caused it.
    decision = info.get("action_decision") or {}
    parents = tuple(r.ref for r in batch.operations
                    if (r.ref.lane == "register" and r.details["read"])
                    or (r.ref.lane == "stage.plan" and r.status == "selected"
                        and not decision.get("plan_changed", decision.get("changed")))
                    or (r.ref.lane == "runtime" and r.kind == "stop" and decision))
    search = frame.search_feedback or {}
    batch.add(OperationRecord(
        batch.fact.op("action", 0), "act", phase="external", parents=parents,
        target=frame.action, version=search.get("version"), layout="experience_tree",
        details=dict(episode=frame.episode, step=frame.step, planned=search.get("planned"),
                     controlled=search.get("controlled"))))
