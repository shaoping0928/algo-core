"""Simple sentence curriculum diagnostic.

Starts from one short Chinese SVO sentence and gradually adds a second
sentence, more lexical combinations, place phrases, time adverbials and
simple two-clause sentences.  Uses the same feature discovery / validation
loop as ``simple_text_curriculum_probe`` to inspect what rules the system
proposes on straightforward sentences before more complex text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from probes.simple_text_curriculum_probe import run_level  # noqa: E402


def _repeat(pattern: str, length: int = 6000) -> str:
    if not pattern:
        raise ValueError("pattern must be nonempty")
    repeats = length // len(pattern) + 1
    return (pattern * repeats)[:length]


def build_sentence_curriculum():
    patterns = [
        (
            "one_svo",
            "single subject-verb-object sentence repeated",
            ["小猫吃鱼。\n"],
        ),
        (
            "two_svo",
            "two simple SVO sentences alternating",
            ["小猫吃鱼。\n", "小狗吃肉。\n"],
        ),
        (
            "five_svo",
            "five simple SVO sentences in a cycle",
            [
                "小猫吃鱼。\n",
                "小狗吃肉。\n",
                "小鸟吃虫。\n",
                "小鱼吃米。\n",
                "小羊吃草。\n",
            ],
        ),
        (
            "place_svo",
            "SVO with a place phrase (在...里/上)",
            [
                "小猫在家里吃鱼。\n",
                "小狗在院子里吃肉。\n",
                "小鸟在树上吃虫。\n",
                "小鱼在水里吃米。\n",
                "小羊在山坡上吃草。\n",
            ],
        ),
        (
            "time_place_svo",
            "time adverbial + place phrase + SVO",
            [
                "早上，小猫在家里吃鱼。\n",
                "中午，小狗在院子里吃肉。\n",
                "下午，小鸟在树上吃虫。\n",
                "晚上，小鱼在水里吃米。\n",
                "夜里，小羊在山坡上吃草。\n",
            ],
        ),
        (
            "two_clause_svo",
            "two simple clauses separated by a comma",
            [
                "小猫在家里吃鱼，小狗在院子里吃肉。\n",
                "小鸟在树上吃虫，小鱼在水里吃米。\n",
                "小羊在山坡上吃草，小猫在门口晒太阳。\n",
            ],
        ),
    ]
    return [
        {
            "name": name,
            "description": description,
            "patterns": patterns_for_level,
            "text": _repeat("".join(patterns_for_level)),
        }
        for name, description, patterns_for_level in patterns
    ]


def run_curriculum(**kwargs):
    results = []
    for level in build_sentence_curriculum():
        result = run_level(
            level["name"], level["text"],
            max_offset=kwargs.get("max_offset", 32),
            max_primitive_proposals=kwargs.get(
                "max_primitive_proposals", 4,
            ),
            max_compositions=kwargs.get("max_compositions", 3),
            max_bucket_count=kwargs.get("max_bucket_count", 1024),
            composition_rounds=kwargs.get("composition_rounds", 3),
            factor_epochs=kwargs.get("factor_epochs", 4),
            factor_batch=kwargs.get("factor_batch", 512),
            validation_folds=kwargs.get("validation_folds", 2),
        )
        result["description"] = level["description"]
        result["sentence_patterns"] = level["patterns"]
        result["pattern_chars"] = len("".join(level["patterns"]))
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-offset", type=int, default=32)
    parser.add_argument("--max-primitive-proposals", type=int, default=4)
    parser.add_argument("--max-compositions", type=int, default=3)
    parser.add_argument("--max-bucket-count", type=int, default=1024)
    parser.add_argument("--composition-rounds", type=int, default=3)
    parser.add_argument("--factor-epochs", type=int, default=4)
    parser.add_argument("--factor-batch", type=int, default=512)
    parser.add_argument("--validation-folds", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run_curriculum(
        max_offset=args.max_offset,
        max_primitive_proposals=args.max_primitive_proposals,
        max_compositions=args.max_compositions,
        max_bucket_count=args.max_bucket_count,
        composition_rounds=args.composition_rounds,
        factor_epochs=args.factor_epochs,
        factor_batch=args.factor_batch,
        validation_folds=args.validation_folds,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
