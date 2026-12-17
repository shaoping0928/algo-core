"""Context-dependent rule-composition diagnostic.

Each episode supplies its own raw token fact context:

    fact <subject> = <intermediate> .
    fact <intermediate> = <answer> .
    fact <distractor> = <value> .

The atomic rule ``lookup_fact`` scans the current context only and returns the
unique value for a subject.  A two-hop rule is automatically composed by
``MacroRuleProposer.chain`` from two applications of the same atomic rule.

Held-out episodes use unseen subject/intermediate/answer tokens; ambiguous or
missing facts must fail safely and be recorded in the failure log.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    AtomicRule,
    ContextProfile,
    MacroRuleController,
    MacroRuleProposer,
    RuleBinding,
    RuleLibrary,
    StepResult,
)


def lookup_fact(binding, context):
    subject = binding.get("subject")
    if subject is None:
        return StepResult(success=False, reason="missing_subject")
    tokens = tuple(context or ())
    values = []
    for index in range(len(tokens) - 4):
        if (
            tokens[index] == "fact"
            and tokens[index + 1] == subject
            and tokens[index + 2] == "="
            and tokens[index + 4] == "."
        ):
            value = tokens[index + 3]
            if value not in values:
                values.append(value)
    if not values:
        return StepResult(success=False, reason="missing_fact")
    if len(values) > 1:
        return StepResult(success=False, reason="ambiguous_fact")
    return StepResult({"value": values[0]})


def encode_episode(query_subject, intermediate, answer, offset):
    facts = [
        ("fact", query_subject, "=", intermediate, "."),
        ("fact", intermediate, "=", answer, "."),
        ("fact", f"distractor_{offset}_a", "=", f"noise_{offset}_a", "."),
        ("fact", f"distractor_{offset}_b", "=", f"noise_{offset}_b", "."),
    ]
    context = tuple(token for fact in facts for token in fact)
    return query_subject, intermediate, answer, context


def run(seed: int = 7):
    profile = ContextProfile(context={"task": (1.0, 0.0)})
    library = RuleLibrary(min_confirmations=2)
    atomic = AtomicRule(
        "lookup_fact",
        ("subject",),
        ("value",),
        lookup_fact,
        input_kinds=("symbol",),
        output_kinds=("symbol",),
    )
    library.register_atomic(atomic)
    proposer = MacroRuleProposer(library)
    macro = proposer.chain(
        atomic, atomic, rule_id="two_hop_fact", profile=profile,
    )
    controller = MacroRuleController(library)

    train_episodes = [
        encode_episode(f"s{index}", f"m{index}", f"a{index}", index)
        for index in range(4)
    ]
    train_rows = []
    for subject, intermediate, answer, context in train_episodes[:2]:
        prediction = controller.predict(
            profile, {"subject": subject},
            baseline="fallback", learn=True, context=context,
        )
        train_rows.append({
            "subject": subject,
            "context": list(context),
            "prediction": prediction.value,
            "reason": prediction.reason,
            "correct": prediction.value == answer,
            "status_before": library.get_rule("two_hop_fact").status,
        })
        controller.observe_result(answer, prediction=prediction.value)
    status_after_training = library.get_rule("two_hop_fact").status

    test_episodes = [
        encode_episode(f"q{100 + index}", f"x{100 + index}", f"v{100 + index}", 10 + index)
        for index in range(6)
    ]
    evidence_before = (
        library.evidence_for("two_hop_fact").tries,
        library.evidence_for("two_hop_fact").hits,
    )
    test_hits = 0
    atomic_hits = 0
    test_rows = []
    for subject, intermediate, answer, context in test_episodes:
        prediction = controller.predict(
            profile, {"subject": subject},
            baseline="fallback", context=context,
        )
        hit = int(prediction.value == answer)
        test_hits += hit
        atomic_result = atomic.apply(
            RuleBinding({"subject": subject}), context,
        )
        atomic_value = (
            atomic_result.bindings.get("value")
            if atomic_result.success else None
        )
        atomic_hits += int(atomic_value == answer)
        test_rows.append({
            "subject": subject,
            "prediction": prediction.value,
            "reason": prediction.reason,
            "correct": bool(hit),
            "one_hop": atomic_value,
            "trace": [
                {
                    "step_id": step.step_id,
                    "outputs": dict(step.outputs.values),
                }
                for step in (prediction.result.trace if prediction.result else ())
            ],
        })
    evidence_after = (
        library.evidence_for("two_hop_fact").tries,
        library.evidence_for("two_hop_fact").hits,
    )

    ambiguous_context = (
        "fact", "qAmb", "=", "mA", ".", "fact", "qAmb", "=", "mB", ".",
    )
    ambiguous_pred = controller.predict(
        profile, {"subject": "qAmb"},
        baseline="fallback", learn=True, context=ambiguous_context,
    )
    ambiguous_macro_reason = (
        ambiguous_pred.candidates[0].result.reason
        if ambiguous_pred.candidates else None
    )
    ambiguous_step = (
        ambiguous_pred.candidates[0].result.failed_step
        if ambiguous_pred.candidates else None
    )
    controller.observe_result("fallback", prediction=ambiguous_pred.value)
    failure_ambiguous = (
        controller.failures[-1] if controller.failures else None
    )

    missing_context = ("fact", "qMiss", "=", "mMissing", ".")
    missing_pred = controller.predict(
        profile, {"subject": "qMiss"},
        baseline="fallback", learn=True, context=missing_context,
    )
    missing_reason = (
        missing_pred.candidates[0].result.reason
        if missing_pred.candidates else None
    )
    missing_step = (
        missing_pred.candidates[0].result.failed_step
        if missing_pred.candidates else None
    )
    controller.observe_result("fallback", prediction=missing_pred.value)
    failure_missing = (
        controller.failures[-1] if controller.failures else None
    )

    rule_content = {
        "rule_id": macro.rule_id,
        "version": macro.version,
        "level": macro.level,
        "status": macro.status,
        "slots": [
            {"name": slot.name, "kind": slot.kind, "required": slot.required}
            for slot in macro.slots
        ],
        "steps": [
            {
                "step_id": step.step_id,
                "rule_id": step.rule_id,
                "version": step.version,
                "inputs": dict(step.inputs),
                "outputs": dict(step.outputs),
            }
            for step in macro.steps
        ],
        "outputs": list(macro.outputs),
        "output_kinds": list(macro.output_kinds),
        "condition": macro.condition is not None,
        "profile_contexts": len(macro.profile.contexts),
        "metadata": dict(macro.metadata),
    }
    return {
        "rule_content": rule_content,
        "proposal": {
            "count": len(proposer.proposals),
            "operators": [
                item.metadata.get("operator")
                for item in proposer.proposals
            ],
        },
        "train": train_rows,
        "status_after_training": status_after_training,
        "frozen": {
            "hits": test_hits,
            "total": len(test_episodes),
            "accuracy": test_hits / len(test_episodes),
            "one_hop_hits": atomic_hits,
            "evidence_unchanged": evidence_before == evidence_after,
            "rows": test_rows,
        },
        "failures": {
            "ambiguous": {
                "prediction": ambiguous_pred.value,
                "reason": ambiguous_pred.reason,
                "macro_reason": ambiguous_macro_reason,
                "failed_step": ambiguous_step,
                "logged": (
                    failure_ambiguous.reason
                    if failure_ambiguous is not None else None
                ),
            },
            "missing_second_hop": {
                "prediction": missing_pred.value,
                "reason": missing_pred.reason,
                "macro_reason": missing_reason,
                "failed_step": missing_step,
                "logged": (
                    failure_missing.reason
                    if failure_missing is not None else None
                ),
            },
        },
        "evidence": {
            "macro": {
                "tries": library.evidence_for("two_hop_fact").tries,
                "hits": library.evidence_for("two_hop_fact").hits,
            },
            "atomic": {
                "tries": library.evidence_for("lookup_fact").tries,
                "hits": library.evidence_for("lookup_fact").hits,
            },
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(args.seed)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
