"""Track when two individually uninformative columns reach a joint rule trial.

The learner sees eight anonymous floats, the constant baseline zero and one
observed target at a time. Column identity is used only for scoring the audit.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean

from core.arch.world_rules import WorldRuleBank


LAYOUTS = {"first": (0, 1), "split": (0, 7), "last": (6, 7)}
TRAIN = 256


def samples(seed, case, positions):
    rng = Random(seed)
    rows = []
    for _ in range(TRAIN // 32):
        if case in ("balanced", "small"):
            # Exactly balanced signs in each target class. Every individual
            # input is independent of the target in each discovery block.
            xy = list(product((-1., 1.), repeat=2)) * 8
            rng.shuffle(xy)
            block = [[a, b] for a, b in xy]
            scale = .125 if case == "small" else 1.
            for _ in range(6):
                for sign in (-1, 1):
                    values = [-scale, scale] * 8
                    rng.shuffle(values)
                    for x in block:
                        if x[0] * x[1] == sign:
                            x.append(values.pop())
        else:
            block = [rng.choices((-1., 1.), k=8) for _ in range(32)]
        for a, b, *x in block:
            x.insert(positions[0], a)
            x.insert(positions[1], b)
            flip = case == "noisy" and rng.random() < .2
            rows.append((tuple(x), -a*b if flip else a*b))
    return rows


def run(job):
    case, layout, seed, width = job
    model = WorldRuleBank(1).learners[0]
    model.width = width
    positions = LAYOUTS[layout]
    forms = {f"mul(x{i},x{j})" for i, j in (positions, positions[::-1])}
    train = samples(seed, case, positions)
    losses = [mean((x[i] - y)**2 for x, y in train[:model.window]) for i in range(8)]
    ranks = sorted(range(8), key=losses.__getitem__)
    for x, y in train:
        model.predict(x, 0., learn=True)
        model.settle(y)
    events = [e for e in model.events if e["expression"] in forms]
    proposed = [e["step"] for e in events if e["action"] == "propose"]
    active = [e["step"] for e in events if e["action"] == "active"]
    selected = 0
    errors = []
    for x, y in samples(seed + 100000, case, positions):
        trace = {}
        pred = model.predict(x, 0., trace=trace)
        selected += int(trace["expression"] in forms)
        errors.append((pred - y)**2)
    if not proposed:
        stage = "not_proposed"
    elif not active:
        stage = "pending_only" if proposed[0] + 2 * model.window > TRAIN else "not_promoted"
    elif not selected:
        stage = "not_used_at_freeze"
    else:
        stage = "used"
    return dict(case=case, layout=layout, seed=seed, width=width,
                first_operand_ranks=[ranks.index(i) + 1 for i in positions], initial_mse=losses,
                proposals=model.serial, pair_events=events, active=model.active(),
                stage=stage, selected=selected, mse=mean(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/feedback_integrity/rule_breadth_audit.json"))
    out = parser.parse_args().out
    cases = ("balanced", "small", "iid", "noisy")
    seeds = (37, 47, 57, 67, 77)
    widths = (6, 8)
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(run, product(cases, LAYOUTS, seeds, widths)))
    summary = []
    for case, width in product(cases, widths):
        group = [r for r in rows if (r["case"], r["width"]) == (case, width)]
        counts = Counter(r["stage"] for r in group)
        by_layout = {k: sum(r["stage"] == "used" for r in group if r["layout"] == k)
                     for k in LAYOUTS}
        summary.append(dict(case=case, width=width, stages=counts, used=by_layout,
                            mse=mean(r["mse"] for r in group)))
        print(summary[-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(train=TRAIN, test=TRAIN, summary=summary, rows=rows),
                              indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
