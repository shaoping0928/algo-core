"""One immutable forecast, its real outcome, and sparse aggregates of reached paths.

An internal review may read settled facts without changing promotion or credit.
No graph reference survives a step. A parent/child edge describes data flow,
not causal improvement.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleRun:
    node: str
    port: str
    version: tuple
    kind: str
    step: int
    shadow: bool
    path: tuple[int, ...] | None
    deps: tuple[str, ...]
    prediction: float

    @classmethod
    def capture(cls, node, values, run, prediction, step):
        from .origin_credit import _version
        from .rule_paths import execution_path

        path, deps = execution_path(node, values, run=run)
        return cls(node.node_id, node.target_port, tuple(_version(node)), node.edit_kind,
                   step, node.status == "shadow", path, deps, float(prediction))

    @classmethod
    def decode(cls, fields):
        return cls(**{**fields, "version": tuple(fields["version"]), "deps": tuple(fields["deps"]),
                      "path": None if fields["path"] is None else tuple(fields["path"])})


@dataclass(frozen=True)
class RuleFact:
    run: RuleRun
    residual: float
    loss: float
    formal_loss: float
    baseline_loss: float
    role: str
    consumers: tuple[str, ...]
    historical_only: bool = False
    reference_loss: float | None = None

    @classmethod
    def decode(cls, fields):
        return cls(**{**fields, "run": RuleRun.decode(fields["run"]),
                      "consumers": tuple(fields["consumers"])})


# Keep the existing internal input layout when this observation stream is off.
RULE_OBSERVATIONS = (
    "rule_steps", "rule_deps", "rule_stateful", "shadow_runs", "shadow_gain",
    "active_runs", "active_gain", "output_runs", "path_runs", "distinct_paths",
    "reached_deps", "consumer_uses", "consumer_gain",
)


def rule_observations(node, history):
    """Read one version from the bounded, already settled frame history.

    A consumer comparison describes the loss change across a realized edge,
    not causal credit. Never compare two output units or count the mere
    presence of a dependency in an unexecuted branch as a use.
    """
    from .origin_credit import _version

    version = tuple(_version(node))
    shadow = active = outputs = known = reached = uses = 0
    shadow_delta = active_delta = consumer_delta = 0.
    paths = set()
    for frame in history:
        if node.target_port not in frame.targets:
            continue
        fact = next((f for f in frame.rules if f.run.node == node.node_id
                     and f.run.version == version and not f.historical_only), None)
        if fact is None:
            continue
        if fact.run.shadow:
            shadow += 1
            shadow_delta += fact.formal_loss - fact.loss
            continue
        active += 1
        active_delta += fact.baseline_loss - fact.loss
        outputs += fact.role in ("direct", "assisted")
        if fact.run.path is not None:
            known += 1
            paths.add(fact.run.path)
            reached += len(fact.run.deps)
        if fact.consumers:
            for child in frame.rules:
                if (child.run.node in fact.consumers and child.run.port == node.target_port
                        and not child.run.shadow and not child.historical_only):
                    uses += 1
                    consumer_delta += fact.loss - child.loss
    return dict(
        rule_steps=node.program.split, rule_deps=len(node.deps), rule_stateful=int(node.stateful),
        shadow_runs=shadow, shadow_gain=shadow_delta / max(1, shadow),
        active_runs=active, active_gain=active_delta / max(1, active), output_runs=outputs,
        path_runs=known, distinct_paths=len(paths), reached_deps=reached / max(1, known),
        consumer_uses=uses, consumer_gain=consumer_delta / max(1, uses),
    )


def resolve_runs(frozen, targets, loss, *, compare_abstention=False):
    """Join only revealed ports to their original predictions, before graph edits."""
    if not frozen.rule_runs or not targets:
        return ()
    runs = {r.node: r for r in frozen.rule_runs}
    direct, upstream, consumers = {}, set(), {}
    for port in targets:
        nid = frozen.chosen_nodes[port]
        hit = frozen.chosen_memory_hits[port]
        if nid in runs and (hit is None or hit.payload_kind == "residual"):
            direct[nid] = "direct" if hit is None else "assisted"
    pending = list(direct)
    visited = set()
    while pending:
        nid = pending.pop()
        if nid in visited:
            continue
        visited.add(nid)
        for parent in runs[nid].deps:
            if parent in runs:
                upstream.add(parent)
                consumers.setdefault(parent, []).append(nid)
                pending.append(parent)
    result = []
    alternatives = {p: (nid, value) for p, nid, _, value in frozen.alternatives}
    for r in frozen.rule_runs:
        if r.port not in targets:
            continue
        y = targets[r.port]
        role = "shadow" if r.shadow else direct.get(r.node, "upstream" if r.node in upstream else "alternative")
        eligible = frozen.shadow_preds if r.shadow else frozen.active_preds
        reference = None
        if r.port in alternatives:
            nid, value = alternatives[r.port]
            reference = loss(r.port, y, value if nid == r.node else frozen.rule_preds[r.port])
        elif compare_abstention and frozen.chosen_nodes[r.port] is None:
            # Baseline was the only selected rule-side forecast. The unused
            # trials still provide comparative evidence, never a payment.
            reference = loss(r.port, y, frozen.baseline_preds[r.port])
        result.append(RuleFact(r, y - r.prediction, loss(r.port, y, r.prediction),
                               loss(r.port, y, frozen.formal_preds[r.port]),
                               loss(r.port, y, frozen.baseline_preds[r.port]),
                               role, tuple(consumers.get(r.node, ())), r.node not in eligible[r.port],
                               reference))
    return tuple(result)


@dataclass(frozen=True)
class PathStats:
    """No observations of the other arm are included in this denominator."""
    node: str
    version: tuple
    path: tuple[int, ...] | None
    shadow: bool
    n: int
    residual_sum: float
    loss_sum: float
    formal_sum: float
    baseline_sum: float
    direct: int
    assisted: int
    upstream: int
    historical_only: int = 0

    @property
    def key(self):
        return self.node, self.version, self.path, self.shadow

    @property
    def mean_loss(self):
        return self.loss_sum / self.n

    @classmethod
    def of(cls, fact):
        r = fact.run
        return cls(r.node, r.version, r.path, r.shadow, 1, fact.residual, fact.loss,
                   fact.formal_loss, fact.baseline_loss, int(fact.role == "direct"),
                   int(fact.role == "assisted"), int(bool(fact.consumers)), int(fact.historical_only))

    @classmethod
    def decode(cls, fields):
        return cls(**{**fields, "version": tuple(fields["version"]),
                      "path": None if fields["path"] is None else tuple(fields["path"])})

    @classmethod
    def combine(cls, rows):
        totals = {}
        for r in rows:
            a = totals.get(r.key)
            totals[r.key] = r if a is None else cls(
                *r.key, a.n + r.n, a.residual_sum + r.residual_sum,
                a.loss_sum + r.loss_sum, a.formal_sum + r.formal_sum,
                a.baseline_sum + r.baseline_sum, a.direct + r.direct,
                a.assisted + r.assisted, a.upstream + r.upstream, a.historical_only + r.historical_only)
        return tuple(totals.values())
