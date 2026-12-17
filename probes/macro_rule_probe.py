"""Probe: two-step macro rule recall, binding, execution and child credit.

Atomic steps are fuzzy memory lookups over two relation trees:
    key -> intermediate -> answer
The macro rule chains the two lookups using parameterised slots.  It starts
as a candidate, is validated on independent factual outcomes, promotes to
active, and then answers unseen query keys in frozen evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (
    AtomicRule,
    ContextProfile,
    FuzzyPointerConfig,
    FuzzyReferenceController,
    MacroRule,
    MacroRuleController,
    RuleLibrary,
    RuleProfile,
    RuleSlot,
    RuleStep,
    StepResult,
)


def embed(token, width=32):
    digest = hashlib.sha256(str(token).encode()).digest()
    return tuple(
        (digest[index % len(digest)] - 127.5) / 127.5
        for index in range(width)
    )


class LookupOperation:
    def __init__(self, controller, channel):
        self.controller = controller
        self.channel = channel

    def __call__(self, binding, context):
        token = binding.get("key")
        if token is None:
            return StepResult(success=False, reason="missing_key")
        profile = ContextProfile(context={self.channel: embed(token)})
        value = self.controller.predict(None, profile, baseline=None)
        if value is None:
            return StepResult(success=False, reason="unresolved")
        return StepResult({"value": value})


def build_lookup_memory(relations, channel):
    controller = FuzzyReferenceController(
        config=FuzzyPointerConfig(use_experience=False),
    )
    leaves = []
    for key, value in relations.items():
        leaves.append(controller.remember(
            value,
            ContextProfile(context={channel: embed(key)}),
        ))
    root = controller.group(leaves)
    controller.focus(root)
    return controller


def run(count=8, train=4, tests=16):
    keys = [f"key-{index}" for index in range(count)]
    intermediates = {
        key: f"mid-{index}" for index, key in enumerate(keys)
    }
    answers = {
        intermediates[key]: f"answer-{index}"
        for index, key in enumerate(keys)
    }
    keys_to_answers = {
        key: answers[intermediates[key]] for key in keys
    }
    first = build_lookup_memory(intermediates, "r1")
    second = build_lookup_memory(answers, "r2")
    library = RuleLibrary(min_confirmations=2)
    lookup1 = AtomicRule(
        "lookup_r1", ("key",), ("value",),
        LookupOperation(first, "r1"),
    )
    lookup2 = AtomicRule(
        "lookup_r2", ("key",), ("value",),
        LookupOperation(second, "r2"),
    )
    library.register_atomic(lookup1)
    library.register_atomic(lookup2)
    profile = ContextProfile(context={"task": embed("compose_relations")})
    macro = MacroRule(
        "compose_relations",
        slots=(RuleSlot("key"),),
        steps=(
            RuleStep("s1", "lookup_r1", {"key": "key"}, {"value": "mid"}),
            RuleStep("s2", "lookup_r2", {"key": "mid"}, {"value": "answer"}),
        ),
        outputs=("answer",),
        status="candidate",
        profile=RuleProfile([profile]),
    )
    library.register_macro(macro)
    controller = MacroRuleController(library)

    online = []
    for episode in range(train):
        key = keys[episode % len(keys)]
        prediction = controller.predict(
            profile, {"key": key}, baseline="fallback", learn=True,
        )
        online.append({
            "key": key,
            "prediction": prediction.value,
            "reason": prediction.reason,
            "correct": prediction.value == keys_to_answers[key],
            "status_before": "candidate" if episode < 2 else macro.status,
        })
        controller.observe_result(
            keys_to_answers[key], prediction=prediction.value,
        )
    active = library.get_rule("compose_relations").status

    hits = total = 0
    by_key = {}
    for index in range(tests):
        key = keys[index % len(keys)]
        prediction = controller.predict(
            profile, {"key": key}, baseline="fallback",
        )
        hit = int(prediction.value == keys_to_answers[key])
        hits += hit
        total += 1
        by_key[key] = hit
    single_hits = 0
    for key in keys:
        single = first.predict(
            None, ContextProfile(context={"r1": embed(key)}), baseline=None,
        )
        single_hits += int(single == keys_to_answers[key])
    evidence = {
        "macro": dict(tries=library.evidence_for("compose_relations").tries,
                      hits=library.evidence_for("compose_relations").hits,
                      status=active),
        "lookup_r1": dict(tries=library.evidence_for("lookup_r1").tries,
                          hits=library.evidence_for("lookup_r1").hits),
        "lookup_r2": dict(tries=library.evidence_for("lookup_r2").tries,
                          hits=library.evidence_for("lookup_r2").hits),
    }
    return {
        "keys": count,
        "train": train,
        "tests": tests,
        "online": online,
        "macro_status": active,
        "macro_profile_contexts": len(
            library.get_rule("compose_relations").profile.contexts
        ),
        "frozen": {
            "macro_hits": hits,
            "total": total,
            "macro_accuracy": hits / total if total else 0.0,
            "single_step_hits": single_hits,
            "single_step_total": len(keys),
            "baseline_accuracy": 0.0,
        },
        "evidence": evidence,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--train", type=int, default=4)
    parser.add_argument("--tests", type=int, default=16)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(args.count, args.train, args.tests)
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
