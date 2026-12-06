"""One stage transition: value passes only when the successor fills the factor.

Names such as drift and crossing are adapter labels. The ledger does not
read a task. Dropping the factor or moving it off the composition is the
negative control. Nothing is written into an edge bank or a planner.
"""

import json
from pathlib import Path

from core.arch import (
    Frame,
    PredictedSuccessor,
    ScopedNode,
    StageLedger,
    replay_nodes,
    wire_factor_demand,
)
from core.arch.stage_demand import Composition, StageLink


HEIGHT, ALIGN, DRIFT, CROSSING = 0, 2, 4, 5
STAGE_VALUE = 3.0


def ledger():
    nodes = (
        ScopedNode(HEIGHT, "height", "instant", 0, 1),
        ScopedNode(1, "speed", "instant", 1, 2),
        ScopedNode(ALIGN, "align", "instant", 2, 3),
        ScopedNode(DRIFT, "drift", "stage", key_signal="drift"),
        ScopedNode(CROSSING, "crossing", "stage", key_signal="crossing"),
    )
    return StageLedger(
        nodes,
        (Composition(CROSSING, (ALIGN,), 5, 0.8),),
        (StageLink(DRIFT, CROSSING, (ALIGN,), 5, 0.9, 0.0),),
    )


def successors():
    return (
        PredictedSuccessor(0, (HEIGHT,), 1.0),
        PredictedSuccessor(1, (HEIGHT, ALIGN), 0.2),
    )


def dump(trace):
    return {
        "required": [item.factor_id for item in trace.required_factors],
        "unknown": list(trace.unknown_factors),
        "wired_actions": [item.action for item in trace.wired],
        "next_queries": list(trace.next_queries),
        "scores": [
            {
                "action": score.action,
                "local_value": score.local_value,
                "value_passed": score.value_passed,
                "candidate_value": score.candidate_value,
            }
            for score in trace.scores
        ],
    }


def main():
    book = ledger()
    steps = replay_nodes(book, (
        Frame((HEIGHT,), "drift", vector=(1.0, 0.0, 0.0)),
        Frame((HEIGHT,), "drift", role="imagined", vector=(1.0, 0.0, 0.0)),
        Frame((HEIGHT, ALIGN), "crossing", vector=(1.0, 0.0, 1.0)),
    ))
    report = {
        "replay": [
            {
                "stage": None if step.stage is None else step.stage.name,
                "instants": [node.name for node in step.instants],
                "cut": step.cut,
                "writable": step.writable,
            }
            for step in steps
        ],
        "real": dump(wire_factor_demand(
            book, CROSSING, STAGE_VALUE, (), successors(),
        )),
        "dropped_factor": dump(wire_factor_demand(
            book.without_factor(ALIGN), CROSSING, STAGE_VALUE, (), successors(),
        )),
        "shuffled_composition": dump(wire_factor_demand(
            book.with_composition_members(CROSSING, (HEIGHT,)),
            CROSSING, STAGE_VALUE, (), successors(),
        )),
        "unsupported": dump(wire_factor_demand(
            StageLedger(
                book.nodes,
                (Composition(CROSSING, (ALIGN,), 0, 0.0),),
                (StageLink(DRIFT, CROSSING, (ALIGN,), 0, 1.0, 0.0),),
            ),
            CROSSING, STAGE_VALUE, (), successors(),
        )),
    }
    path = Path("results") / "architecture_stage_demand.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
