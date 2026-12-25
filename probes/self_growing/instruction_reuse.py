"""Paired test of whether STUDY can turn a committed write into an operand.

An imperfect initial rule keeps the previous outcome and applies only the
sign of x. The environment also changes its magnitude. The exact transition,
the relevant memory port and the time to switch are not supplied to STUDY.
"""
from __future__ import annotations

import argparse
import json
from math import fsum

import numpy as np

from core.self_growing import GrowthConfig, RuleProgram, SelfGrowingRuntime, Tape, instruction


def coarse_rule() -> RuleProgram:
    x, previous, zero, positive, negated, output, actual = range(2, 9)
    words = [
        instruction("gt", positive, x, zero),
        instruction("neg", negated, previous),
        instruction("select", output, positive, previous, negated),
        instruction("copy", previous, actual),
    ]
    return RuleProgram(Tape.assemble([0, 1, 0, 0, 0, 0, 0], words),
                       (("x", x), ("feedback.actual", actual)), output, split=3)


def audit(seed=13, *, internal=True, raw=False):
    rng = np.random.default_rng(seed)
    runtime = SelfGrowingRuntime(
        ("x",), growth_config=GrowthConfig(history_window=16, study_surprise_threshold=.005,
                                           enable_internal_operands=internal))
    initial = runtime.propose_program(coarse_rule())
    y = 1.
    events = []
    for i in range(100):
        x = float(rng.choice([-1, 1]) * rng.uniform(.94, 1.06))
        receipt = runtime.predict([x])
        y *= x
        report = runtime.settle(receipt, y)
        events.append(dict(index=i, x=x, previous=receipt.node_map.get("vm.context.after"),
                           source=receipt.chosen_source, output=receipt.formal_pred, actual=y,
                           installed=report["processor"].get("installed"), promoted=report["promoted"],
                           actions=[s["action"] for s in report["execution"]["transitions"]]))
    learned = [e["index"] for e in events if e["source"] not in (initial, "v2_ridge")]
    first = learned[0] if learned else None
    return dict(seed=seed, internal=internal, first_learned_use=first, learned_uses=len(learned),
                rules={k: v.expr.format() for k, v in runtime.bound_exprs.items()},
                tail_mae=fsum(abs(e["output"] - e["actual"]) for e in events[-50:]) / 50,
                cost=runtime.kernel.total_cost_spent,
                events=events if raw else [e for e in events if e["installed"] or e["promoted"]
                                           or (first is not None and e["index"] in (first, first + 1))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    print(json.dumps([audit(args.seed, internal=i, raw=args.raw) for i in (False, True)],
                     allow_nan=False, indent=2))
