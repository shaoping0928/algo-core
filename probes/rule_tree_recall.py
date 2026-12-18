"""Can a cold factual frame recover a formula evicted from all rule banks?

Each input is an independent one-step episode. Both arms record the same
facts. Only the permission to consult the tree during discovery changes.
No expression is installed by the probe or granted control of planning.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from math import fsum
from pathlib import Path
import pickle
from random import Random

import numpy as np

from core.arch import ExperienceTree
from core.arch.types import Signal, Transition
from core.arch.world_rules import WorldRuleBank


LEARN, DRAIN, TRAIN, HOLD = 160, 128, 192, 128
WINDOW = 8


def rows(seed, count):
    rng = Random(seed)
    return [(tuple(rng.uniform(.5, 1.5) for _ in range(4)), rng.randrange(2))
            for _ in range(count)]


def target(x):
    return x[2] - (x[0] + x[1]) * x[3]


def observe(bank, tree, row, coord, label, *, consult=True):
    x, action = row
    prediction = np.zeros((1, len(x)))
    bank.apply(np.asarray([x]), [action], prediction, learn=True)
    assert not prediction.any() and not bank.control.allowed()
    actual = np.zeros(len(x))
    actual[coord] = label(x)
    frame = len(tree.frames)
    feedback = bank.settle(actual, tree=tree if consult else None)
    transition = Transition(np.asarray(x), action, actual, Signal(done=True),
                            episode=frame, info={"rule_feedback": feedback})
    if not tree.append(transition, prediction=prediction[0]):
        raise RuntimeError("duplicate experience")
    selected = feedback["selected"].get(coord)
    if selected:
        assert not selected["applied"] and selected["issued_step"] == frame + 1
    return selected, float(actual[coord])


def prepare(seed):
    bank = WorldRuleBank(4, review=True, share=True)
    for learner in bank.learners:
        learner.archive.capacity = 1
    tree = ExperienceTree(frame_window=WINDOW)
    stream = iter(rows(seed, 2*(LEARN+DRAIN)))
    for phase, label in enumerate((lambda x: (x[0]+x[1])*x[2], lambda x: x[3])):
        for _ in range(LEARN):
            observe(bank, tree, next(stream), 0, label)
        for _ in range(DRAIN):
            observe(bank, tree, next(stream), 0, lambda x: 0.)
        assert all(not m._operands() and not m.expressions for m in bank.learners)
        if phase == 0:
            parent, = bank.learners[0].archive.entries.values()
            assert parent.term == ("mul", ("add", "x0", "x1"), "x2")

    assert list(bank.learners[0].archive.entries) == [("copy", "x3")]
    assert all(not m.archive.entries for m in bank.learners[1:])
    assert all(not any(f.actual for f in m.history) for m in bank.learners)
    key = (0, *parent.source)
    hits = tree.rule_frames(*key, limit=len(tree.frames))
    assert hits[0] not in tree.frames.hot and tree.frames._disk is not None
    first, latest = (tree.frames[i].rule_uses[0] for i in (hits[-1], hits[0]))
    assert first["gain"] > 0 and first["verified_step"] == parent.stored_step
    assert latest["term"] == first["term"] and latest["issued_step"] == hits[0]+1
    source = dict(key=key, uses=len(hits), first_frame=hits[-1], last_frame=hits[0],
                  first_gain=first["gain"], last_gain=latest["gain"],
                  verified_step=parent.stored_step, term=parent.term,
                  remaining=list(bank.learners[0].archive.entries))
    return bank, tree, source


def frozen(bank, held):
    snapshot = pickle.dumps(bank)
    learner = bank.learners[1]
    errors = [learner.predict((*x, float(action)), 0.) - target(x) for x, action in held]
    output = np.zeros((len(held), len(bank.learners)))
    bank.apply(np.asarray([x for x, _ in held]), [a for _, a in held], output)
    assert not output.any() and snapshot == pickle.dumps(bank)
    return dict(exact=sum(abs(e) < 1e-9 for e in errors),
                mse=fsum(e*e for e in errors)/len(errors), active=learner.active())


def trial(initial, source, train, held, consult):
    bank, tree = deepcopy(initial)
    learner = bank.learners[1]
    start = len(tree.frames)
    assert learner.clock == start
    errors, uses, proposals = [], [], {}
    report = {}
    for step, row in enumerate(train, 1):
        selected, actual = observe(bank, tree, row, 1, target, consult=consult)
        errors.append((actual - (selected["prediction"] if selected else 0.))**2)
        if learner.clock % learner.interval == 0:
            for rule in learner.library.macro_rules():
                origin = rule.metadata.get("recall", {})
                if rule.metadata["born"] != learner.clock or "source_frame" not in origin:
                    continue
                assert consult and origin["source_frame"] == source["last_frame"]
                assert origin["stored_step"] == source["verified_step"]
                assert (origin["source_target"], *origin["source"]) == source["key"]
                assert rule.status == "candidate" and not learner.library.evidence_for(rule.rule_id).tries
                proposals[rule.rule_id, rule.version] = step
                report.setdefault("first_proposal", step)
        if selected:
            report.setdefault("first_selection", step)
            recall = selected.get("recall", {})
            if "source_frame" in recall:
                assert (recall["source_target"], *recall["source"]) == source["key"]
                assert recall["source_frame"] == source["last_frame"] < start - WINDOW
                born = proposals[selected["rule_id"], selected["version"]]
                assert selected["verified_step"] == start + born + 2*learner.window
                assert selected["verified_step"] < selected["issued_step"]
                uses.append(len(tree.frames)-1)
                if "first_tree_use" not in report:
                    report["first_tree_use"] = dict(step=step, frame=uses[-1], x=row[0],
                                                    action=row[1], actual=actual, **selected)
        if step in (96, TRAIN):
            report[str(step)] = frozen(bank, held)
    # Independently recover both sides of the link from the committed tree.
    assert tree.rule_frames(*source["key"], before=start, limit=1) == (source["last_frame"],)
    derived = tree.rule_frames(*source["key"], as_source=True, limit=len(tree.frames))
    assert derived == tuple(reversed(uses))
    return dict(**report, proposals=len(proposals), tree_uses=len(uses),
                indexed_derivations=len(derived), online_mse=fsum(errors)/len(errors))


def run(seed):
    bank, tree, source = prepare(seed)
    train, held = rows(seed+10000, TRAIN), rows(seed+20000, HOLD)
    return dict(seed=seed, source=source, start=len(tree.frames), **{
        arm: trial((bank, tree), source, train, held, consult)
        for arm, consult in (("archive_only", False), ("with_tree", True))})


def summarize(runs):
    summary = {}
    for arm in ("archive_only", "with_tree"):
        group = [r[arm] for r in runs]
        first = Counter(r["first_tree_use"]["step"] for r in group if "first_tree_use" in r)
        summary[arm] = dict(first_tree_steps=first, tree_uses=sum(r["tree_uses"] for r in group),
                            online_mse=fsum(r["online_mse"] for r in group)/len(group))
        for step in ("96", str(TRAIN)):
            summary[arm][step] = dict(exact=sum(r[step]["exact"] for r in group),
                                      mse=fsum(r[step]["mse"] for r in group)/len(group))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(401, 417))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path(
        "results/feedback_integrity/rule_context/tree_recall.json"))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, args.seeds))
    summary = summarize(runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(learn=LEARN, drain=DRAIN, train=TRAIN, hold=HOLD,
                                        frame_window=WINDOW, archive_capacity=1,
                                        summary=summary, runs=runs), indent=2, allow_nan=False),
                        encoding="utf8")
    print(json.dumps(summary, allow_nan=False))
