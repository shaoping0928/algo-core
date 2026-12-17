"""Compare frozen rule selection on paired inputs with unseen symbols.

A and B are two distinct characters. M is a Boolean cue for copying A
(False) or B (True). Layout is the order of these three inputs to predict().
Only the observed character is passed to settle(), never a rule identifier.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path
from random import Random
from statistics import mean
from string import ascii_lowercase, ascii_uppercase

from core.arch import ResidualRuleSearch


BLOCK = 128
MIXED = 368
TEST_PAIRS = 256


def samples(seed, schedule, layout):
    rng = Random(seed)
    train_pairs = rng.sample(list(permutations(ascii_lowercase, 2)), 2 * BLOCK + MIXED)
    test_pairs = rng.sample(list(permutations(ascii_uppercase, 2)), TEST_PAIRS)
    first = schedule == "B->A"
    modes = [first] * BLOCK + [not first] * BLOCK
    modes.extend(bool(rng.getrandbits(1)) for _ in range(MIXED))
    if schedule == "mixed":
        rng.shuffle(modes)

    def row(pair, mode):
        a, b = pair
        cue = bool(rng.getrandbits(1)) if schedule == "random_cue" else mode
        values = {"A": a, "B": b, "M": cue}
        return tuple(values[k] for k in layout), b if mode else a

    train = [row(pair, mode) for pair, mode in zip(train_pairs, modes)]
    # Test both targets on each held pair. A fixed choice scores exactly 50%.
    test = [row(pair, mode) for pair in test_pairs for mode in (False, True)]
    return train, test


def score(learner, train, test):
    for inputs, actual in train:
        learner.predict(inputs, "?", learn=True)
        learner.settle(actual)
    active = learner.active()
    hits = sum(learner.predict(inputs, "?") == actual for inputs, actual in test)
    if learner.active() != active:
        raise RuntimeError("active rules changed during frozen evaluation")
    return dict(active=active, hits=hits, accuracy=hits / len(test))


def run(seed=7):
    cases = [(schedule, "".join(layout)) for schedule in ("A->B", "B->A")
             for layout in permutations("ABM")]
    # Hold the operands and targets fixed while randomizing the visible cue.
    # Separately check discovery without the two pure training blocks.
    cases.extend([("random_cue", "ABM"), ("mixed", "ABM")])
    rows = []
    for schedule, layout in cases:
        train, test = samples(seed, schedule, layout)
        rows.append(dict(schedule=schedule, layout=layout,
                         default=score(ResidualRuleSearch(), train, test),
                         context=score(ResidualRuleSearch(context_selection=True), train, test)))
    return dict(seed=seed, block=BLOCK, mixed=MIXED, test=2 * TEST_PAIRS, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run(args.seed)
    print(f"seed={args.seed} train={BLOCK}+{BLOCK}+{MIXED} frozen={result['test']}")
    print("schedule   layout  default  context  active (default | context if different)")
    for row in result["rows"]:
        default, context = row["default"], row["context"]
        active = ", ".join(default["active"]) or "-"
        if default["active"] != context["active"]:
            active += " | " + (", ".join(context["active"]) or "-")
        print(f"{row['schedule']:10} {row['layout']:6} {default['accuracy']:8.2%}"
              f" {context['accuracy']:8.2%}  {active}")
    staged = [row for row in result["rows"] if row["schedule"] in ("A->B", "B->A")]
    print("Staged mean", *(f"{arm}={mean(r[arm]['accuracy'] for r in staged):.2%}"
                           for arm in ("default", "context")))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")
