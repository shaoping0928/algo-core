"""Can a world rule correct a forecast it cannot use as an arithmetic operand?

Run with python -m probes.rule_operand_audit. Both arms receive the same
pre-action forecast b. Only the second operand changes from noise d to b.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from core.arch.world_rules import WorldRuleBank


TRAIN, HOLDOUT = 192, 64
ARMS = ("noise_operand", "baseline_operand")


def evaluate(x, second, baseline, actions, actual):
    bank = WorldRuleBank(1)
    learner = bank.learners[0]
    inputs = np.column_stack((x, second))
    predictions = baseline[:, None].copy()
    for i in range(TRAIN):
        bank.apply(inputs[i:i+1], actions[i:i+1], predictions[i:i+1], learn=True)
        bank.settle(actual[i:i+1])

    before = learner.clock, learner.feedback_count, learner.active()
    bank.apply(inputs[TRAIN:], actions[TRAIN:], predictions[TRAIN:], learn=False)
    if before != (learner.clock, learner.feedback_count, learner.active()):
        raise RuntimeError("frozen evaluation changed rule evidence")
    proposals = [e for e in learner.events if e["action"] == "propose"]
    promotions = [e for e in learner.events if e["action"] == "active"]
    return dict(proposals=len(proposals), first_proposal=next(iter(proposals), None),
                first_promotion=next(iter(promotions), None), active=learner.active(),
                holdout_mse=float(np.mean((predictions[TRAIN:, 0] - actual[TRAIN:]) ** 2)))


def paired(seed):
    rng = np.random.default_rng(seed)
    x, b, d = rng.uniform([-1., 9., -1.], [1., 11., 1.], (TRAIN + HOLDOUT, 3)).T
    actions = np.arange(len(x)) % 2
    actual = b + x
    return dict(seed=seed, baseline_mse=float(np.mean((b[TRAIN:] - actual[TRAIN:]) ** 2)),
                **{arm: evaluate(x, second, b, actions, actual)
                   for arm, second in zip(ARMS, (d, b), strict=True)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("results/feedback_integrity/rule_operand_audit.json"))
    args = parser.parse_args()
    rows = [paired(seed) for seed in range(5)]
    summary = {arm: dict(proposals=sum(r[arm]["proposals"] for r in rows),
                         seeds_promoted=sum(r[arm]["first_promotion"] is not None for r in rows),
                         holdout_mse=mean(r[arm]["holdout_mse"] for r in rows)) for arm in ARMS}
    result = dict(train=TRAIN, holdout=HOLDOUT, target="b + x", forecast="b",
                  operands=dict(noise_operand=["x", "d", "action"],
                                baseline_operand=["x", "b", "action"]),
                  summary=summary, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))
