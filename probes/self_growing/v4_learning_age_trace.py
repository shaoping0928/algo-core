"""Replay selected new problems, resetting only one component on isolated copies."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from .v4_learning_age import AGES, ROOT, _fingerprint, _trial, _write, exam, transfer


def trace(core, sample):
    cls = transfer.UnifiedSelfGrowingAgent
    stream = f"lineage_{sample[2]['agent_seed']}"
    settle, steps = cls.settle, []

    def track(agent, frozen, *args, **kwargs):
        result = settle(agent, frozen, *args, **kwargs)
        if agent.kernel.ledger.stream == stream:
            steps.append(dict(t=agent.kernel.step_clock, edit=result["edits"]["y"],
                              chosen=frozen.chosen_nodes["y"], promoted=result["promoted"],
                              next_plasticity=agent.plasticity_ctrl.plasticity["y"]))
        return result

    with patch.object(cls, "settle", track):
        result = _trial(core, sample, "full")
    if len(steps) != transfer.TRAIN:
        raise RuntimeError("Missing outer agent observations")
    return dict(result=result, steps=steps)


def replay(root, seed, indices):
    line = json.loads((root / f"line_{seed}.json").read_bytes())
    fresh = transfer.LearningCore().clone(seed_offset=seed)
    core = fresh
    for i in range(AGES[-1]):
        x, y, _ = transfer.instance(seed, i)
        core = core.clone()
        row = transfer.train(core, seed * 100 + i, x, y, mechanisms=transfer.MECHANISMS)
        if row["online"] != line["history"][i]["online"]:
            raise RuntimeError("Changed history")
    age = line["ages"][str(AGES[-1])]
    if _fingerprint(core) != age["digest"]:
        raise RuntimeError("Different starting core")
    data = {}
    for index in indices:
        sample = exam(seed, index)
        data[index] = {}
        for arm in ("full", "reset_meta", "reset_strategy"):
            parent = core.clone()
            if arm == "reset_meta":
                parent.meta = fresh.clone().meta
            if arm == "reset_strategy":
                parent.strategy = fresh.clone().strategy
            evidence = trace(parent, sample)
            result = evidence["result"]
            if arm == "full" and json.loads(json.dumps(result)) != age["arms"]["full"][index]:
                raise RuntimeError("Changed unmodified exam")
            data[index][arm] = evidence
            print(index, arm, result["timing"], result["checkpoints"][64]["mae"], result["final"],
                  Counter(s["edit"] for s in evidence["steps"][:48]), flush=True)
    _write(root / f"spotcheck_{seed}.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--seed", type=int, default=83)
    p.add_argument("--indices", type=int, choices=range(4), default=[1, 2], nargs="+")
    args = p.parse_args()
    replay(args.folder, args.seed, args.indices)
