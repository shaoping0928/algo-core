"""Probe: fuzzy regional pointers and experience-based candidate rationality.

Two controls are included:

* an exact relative-offset rule learned on fixed-length records and evaluated
  on records where inserted filler tokens shift the value offset;
* a fuzzy controller on an ambiguous scene where structured compatibility ties
  the correct element and a decoy until empirical experience separates them.

The fuzzy controller only learns from next-content loss; no task reward or
hand-written utility label is used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (
    ContextProfile,
    FailureDrivenPointerRules,
    FuzzyPointerConfig,
    FuzzyReferenceController,
)


QUERY = ContextProfile(
    channels={"surface": (1.0, 0.0, 0.0)},
    context={"situation": (1.0, 0.0, 0.0)},
)
CORRECT = ContextProfile(
    channels={"surface": (0.0, 1.0, 0.0)},
    context={"situation": (1.0, 0.0, 0.0)},
)
DECOY = ContextProfile(
    channels={"surface": (1.0, 0.0, 0.0)},
    context={"situation": (0.0, 1.0, 0.0)},
)


def exact_control():
    rules = FailureDrivenPointerRules(window=8)
    entities = [f"e{i}" for i in range(4)]
    seen_records = [
        ("fact", entity, "=", f"v{i}", ".") for i, entity in enumerate(entities)
    ]
    target = entities[0]
    answer = "v0"
    context = (99, target, 98, 97)
    rule = rules.observe_failure(context, answer, seen_records)
    hits = total = 0
    for index in range(12):
        entity = f"e{index % 4}"
        value = f"v{index % 4}"
        filler = f"x{index}"
        records = [
            ("fact", entity, "=", filler, value, "."),
            ("fact", f"other{index}", "=", f"z{index}", "."),
        ]
        total += 1
        prediction, _ = rules.select(context[:1] + (entity,) + context[2:], records)
        hits += int(prediction == value)
    return {
        "derived_rule": None if rule is None else {
            "query_offset": rule.query_offset,
            "memory_offset": rule.memory_offset,
        },
        "hits": hits,
        "total": total,
        "accuracy": hits / total if total else 0.0,
    }


def build_fuzzy_episode(controller, episode):
    controller.begin_episode()
    correct = f"v{episode}"
    decoy = f"d{episode}"
    correct_node = controller.remember(correct, CORRECT)
    decoy_node = controller.remember(decoy, DECOY)
    root = controller.group((correct_node, decoy_node))
    controller.focus(root)
    return correct, decoy


def fuzzy_control(episodes, tests):
    trained = FuzzyReferenceController(
        config=FuzzyPointerConfig(use_experience=True),
    )
    training = []
    for episode in range(episodes):
        actual, decoy = build_fuzzy_episode(trained, episode)
        result = trained.forecast(
            (episode, "query"), QUERY,
            baseline="fallback", learn=True,
        )
        training.append({
            "episode": episode,
            "prediction": result.value,
            "reason": result.reason,
            "correct": result.value == actual,
        })
        trained.observe_result(
            actual, context=(episode, "query"), prediction=result.value,
        )
    trained_hits = trained_total = 0
    for episode in range(episodes, episodes + tests):
        actual, decoy = build_fuzzy_episode(trained, episode)
        result = trained.forecast(
            (episode, "query"), QUERY, baseline="fallback",
        )
        trained_total += 1
        trained_hits += int(result.value == actual)

    structured = FuzzyReferenceController(
        config=FuzzyPointerConfig(use_experience=False),
    )
    structured_hits = structured_total = 0
    for episode in range(episodes + tests):
        actual, decoy = build_fuzzy_episode(structured, episode)
        result = structured.forecast(
            (episode, "query"), QUERY, baseline="fallback",
        )
        structured_total += 1
        structured_hits += int(result.value == actual)

    return {
        "training": training,
        "cold_hits": sum(item["correct"] for item in training[:1]),
        "trained": {
            "hits": trained_hits,
            "total": trained_total,
            "accuracy": trained_hits / trained_total if trained_total else 0.0,
        },
        "structured_only": {
            "hits": structured_hits,
            "total": structured_total,
            "accuracy": (
                structured_hits / structured_total if structured_total else 0.0
            ),
        },
        "experience": {
            "entries": len(trained.experience.entries),
            "nodes": len(trained.experience.nodes),
            "step": trained.experience.step,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--tests", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = {
        "exact": exact_control(),
        "fuzzy": fuzzy_control(args.episodes, args.tests),
    }
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
