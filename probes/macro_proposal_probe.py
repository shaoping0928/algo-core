"""Probe: automatic macro-rule proposal, promotion and frozen reuse.

Two fuzzy lookup operations are exposed as atomic rules with typed interfaces.
``MacroRuleProposer.chain`` automatically wires the first rule's output to the
second rule's input, proposes a candidate macro rule, and the normal
self-supervised controller validates it before frozen evaluation.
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
    AtomicRule,
    ContextProfile,
    FuzzyPointerConfig,
    FuzzyReferenceController,
    MacroRuleController,
    MacroRuleProposer,
    RuleLibrary,
)
from probes.macro_rule_probe import LookupOperation, build_lookup_memory, embed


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
        input_kinds=("ref",), output_kinds=("ref",),
    )
    lookup2 = AtomicRule(
        "lookup_r2", ("key",), ("value",),
        LookupOperation(second, "r2"),
        input_kinds=("ref",), output_kinds=("value",),
    )
    library.register_atomic(lookup1)
    library.register_atomic(lookup2)
    profile = ContextProfile(context={"task": embed("compose_relations")})
    proposer = MacroRuleProposer(library)
    macro = proposer.chain(
        lookup1, lookup2, rule_id="compose_relations", profile=profile,
    )
    initial_status = macro.status
    controller = MacroRuleController(library)

    online = []
    for episode in range(train):
        key = keys[episode % len(keys)]
        prediction = controller.predict(
            profile, {"key": key}, baseline="fallback", learn=True,
        )
        status_before = library.get_rule("compose_relations").status
        online.append({
            "key": key,
            "prediction": prediction.value,
            "reason": prediction.reason,
            "correct": prediction.value == keys_to_answers[key],
            "status_before": status_before,
        })
        controller.observe_result(
            keys_to_answers[key], prediction=prediction.value,
        )
    active = library.get_rule("compose_relations").status

    hits = 0
    for index in range(tests):
        key = keys[index % len(keys)]
        prediction = controller.predict(
            profile, {"key": key}, baseline="fallback",
        )
        hits += int(prediction.value == keys_to_answers[key])

    single_hits = 0
    for key in keys:
        single = first.predict(
            None, ContextProfile(context={"r1": embed(key)}), baseline=None,
        )
        single_hits += int(single == keys_to_answers[key])

    evidence = {
        "macro": dict(
            tries=library.evidence_for("compose_relations").tries,
            hits=library.evidence_for("compose_relations").hits,
            status=active,
        ),
        "lookup_r1": dict(
            tries=library.evidence_for("lookup_r1").tries,
            hits=library.evidence_for("lookup_r1").hits,
        ),
        "lookup_r2": dict(
            tries=library.evidence_for("lookup_r2").tries,
            hits=library.evidence_for("lookup_r2").hits,
        ),
    }
    return {
        "keys": count,
        "train": train,
        "tests": tests,
        "proposal": {
            "operators": [item.metadata.get("operator") for item in proposer.proposals],
            "count": len(proposer.proposals),
            "rule_id": macro.rule_id,
            "version": macro.version,
            "level": macro.level,
            "status_initial": initial_status,
            "slots": [
                {"name": slot.name, "kind": slot.kind}
                for slot in macro.slots
            ],
            "steps": [
                {
                    "step_id": step.step_id,
                    "rule_id": step.rule_id,
                    "inputs": dict(step.inputs),
                    "outputs": dict(step.outputs),
                }
                for step in macro.steps
            ],
            "outputs": list(macro.outputs),
            "profile_contexts": len(macro.profile.contexts),
        },
        "online": online,
        "macro_status": active,
        "frozen": {
            "macro_hits": hits,
            "total": tests,
            "macro_accuracy": hits / tests if tests else 0.0,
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
