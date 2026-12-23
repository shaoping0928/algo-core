"""Exercise pointer audits on independent T5 and T6 splits without an external corpus.

The two clauses are supplied as two records, each with the same start marker
so the first symbol can also be forecast. No slot annotations enter the model.
"""
import argparse
import json
from pathlib import Path
import pickle
from random import Random

from probes import pointer_birth_comparison as birth
from probes.sentence_curriculum_probe import build_tiers


def run(tier, seed, capacity):
    def documents(part, pool, count):
        rng = Random(f"{seed}:{tier['name']}:{part}")
        for _ in range(count):
            text, _ = tier["render"](tier["sample_fn"](rng, pool))
            # T5/T6 both have two clauses, split at their first punctuation.
            cut = next(i for i, ch in enumerate(text) if ch in "，。")
            yield "^" + text[:cut] + "\n^" + text[cut+1:]

    base, rank = birth.bridge.build_ngram_baseline(documents("base", "allowed", 512))
    train = list(documents("learn", "allowed", 160))
    test = list(documents("test", "test_combo", 128))
    results = {}
    for arm in ("search_only", "discovery"):
        cfg = birth.arm_configs()[arm]
        ctrl, stats = birth.fit_with_births(cfg, train, base, audit=True, max_rules=capacity)
        plain, reference = birth.fit_with_births(cfg, train, base, max_rules=capacity)
        if (pickle.dumps(ctrl.rules) != pickle.dumps(plain.rules)
                or {k: v for k, v in stats.items() if k != "lifecycle"} != reference):
            raise AssertionError("instrumentation changed training")
        scores = birth.bridge.evaluate_arm(arm, ctrl, stats["conflicts"], test, base, rank)
        results[arm] = dict(train=stats, frozen_combo=scores["all"], unchanged=True, capacity=capacity)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--capacity", type=int, default=birth.MAX_RULES)
    parser.add_argument("--output", type=Path, default=Path("results/rule_lifecycle/curriculum.json"))
    args = parser.parse_args()
    report = {}
    for tier in build_tiers(args.seed)[5:7]:
        name = tier["name"]
        report[name] = run(tier, args.seed, args.capacity)
        for arm, row in report[name].items():
            audit = row["train"]["lifecycle"]
            print(name, arm, audit["events"], "rejected", audit["rejected"]["net_gain"],
                  "screen", audit["displaced_by_history"]["net_gain"],
                  "frozen", row["frozen_combo"]["net"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
