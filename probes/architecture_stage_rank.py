"""Offline shadow ranking on a fixed pair of successors.

The local policy stays the committed action. The shadow order is recorded
beside it. Pairing reads outcomes already stored for those actions.
"""

import json
from pathlib import Path

from core.arch.stage_demand import (
    Composition,
    PredictedSuccessor,
    ScopedNode,
    StageLedger,
    StageLink,
    wire_factor_demand,
)
from core.arch.stage_rank import (
    ActionAccount,
    ActionOutcome,
    Situation,
    TransitionCase,
    compare_paired,
    rank_situation,
)


HEIGHT, ALIGN, DRIFT, CROSSING = 0, 1, 4, 5


def ledger(support=6, confidence=1.0):
    nodes = (
        ScopedNode(HEIGHT, "height", "instant", 0, 1),
        ScopedNode(ALIGN, "align", "instant", 1, 2),
        ScopedNode(DRIFT, "drift", "stage", key_signal="drift"),
        ScopedNode(CROSSING, "crossing", "stage", key_signal="crossing"),
    )
    return StageLedger(
        nodes,
        (Composition(CROSSING, (ALIGN,), support, confidence),),
        (StageLink(DRIFT, CROSSING, (ALIGN,), support, 1.0, 0.0),),
    )


def demand(book):
    return wire_factor_demand(
        book, CROSSING, 3.0, (),
        (
            PredictedSuccessor(0, (HEIGHT,), 1.0),
            PredictedSuccessor(1, (HEIGHT, ALIGN), 0.2),
        ),
    )


def evidence(with_hits, without_hits):
    rows = []
    for index in range(6):
        rows.append(TransitionCase((ALIGN,), index < with_hits))
        rows.append(TransitionCase((), index < without_hits))
    return tuple(rows)


def situations(book, table):
    demand_trace = demand(book)
    return tuple(
        Situation(
            demand_trace,
            (ActionAccount(0, 0.1, 0.1), ActionAccount(1, 0.0, 0.0)),
            table,
            (
                ActionOutcome(0, False, 0.4, 0.5),
                ActionOutcome(1, True, 0.1, 0.1),
            ),
        )
        for _ in range(10)
    )


def dump(report):
    sample = None if not report.changes else {
        "action": report.changes[0].action,
        "stage_id": report.changes[0].stage_id,
        "factor_ids": list(report.changes[0].factor_ids),
        "cause_action": report.changes[0].cause_action,
        "successor_nodes": list(report.changes[0].successor_nodes),
        "local_rank": report.changes[0].local_rank,
        "shadow_rank": report.changes[0].shadow_rank,
    }
    return {
        "reorders": report.reorders,
        "local_reached": report.local_reached,
        "shadow_reached": report.shadow_reached,
        "local_cost": report.local_cost,
        "shadow_cost": report.shadow_cost,
        "local_risk": report.local_risk,
        "shadow_risk": report.shadow_risk,
        "change": sample,
    }


def main():
    lifting = compare_paired(situations(ledger(), evidence(6, 0)))
    flat = compare_paired(situations(ledger(), evidence(3, 3)))
    unsupported = compare_paired(situations(ledger(support=0, confidence=0.0), evidence(6, 0)))
    decision = rank_situation(
        demand(ledger()),
        (ActionAccount(0, 0.1, 0.1), ActionAccount(1, 0.0, 0.0)),
        evidence(6, 0),
    )
    body = {
        "committed_action": decision.committed_action,
        "shadow_action": decision.shadow_action,
        "lifting": dump(lifting),
        "no_lift": dump(flat),
        "unsupported": dump(unsupported),
    }
    path = Path("results") / "architecture_stage_rank.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    print(json.dumps(body, indent=2))


if __name__ == "__main__":
    main()
