"""Quality verification and evaluation for the macro-rule layer.

Checks self-supervised invariants, profile recall ablation, deterministic
multi-size proposal runs, and graded-profile negative-transfer recovery.
All experiments are synthetic, local and task-agnostic.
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
    MacroRule,
    MacroRuleController,
    MacroRuleProposer,
    RuleLibrary,
    RuleProfile,
    RuleSlot,
    RuleStep,
    StepResult,
)
from probes.macro_proposal_probe import run as proposal_run
from probes.macro_rule_probe import LookupOperation, build_lookup_memory


def _inc(inputs, context):
    return StepResult({"y": inputs.get("x") + 1})


def _double(inputs, context):
    return StepResult({"z": inputs.get("y") * 2})


def _plus_two(inputs, context):
    return StepResult({"y": inputs.get("x") + 2})


def invariant_checks():
    library = RuleLibrary(min_confirmations=2)
    library.register_atomic(AtomicRule(
        "inc", ("x",), ("y",), _inc,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "double", ("y",), ("z",), _double,
        input_kinds=("number",), output_kinds=("number",),
    ))
    profile = ContextProfile(context={"ctx": (1.0, 0.0)})
    proposer = MacroRuleProposer(library)
    rule = proposer.chain("inc", "double", rule_id="chain", profile=profile)
    controller = MacroRuleController(library)

    def snapshot():
        evidence = library.evidence_for("chain")
        return {
            "tries": evidence.tries,
            "hits": evidence.hits,
            "misses": evidence.misses,
            "gain_sum": evidence.gain_sum,
            "status": rule.status,
            "profile_len": len(rule.profile.contexts),
            "macro_count": len(library.macro_rules()),
            "rule_events": [
                [library.evidence_for("inc").tries,
                 library.evidence_for("inc").hits],
                [library.evidence_for("double").tries,
                 library.evidence_for("double").hits],
            ],
        }

    before_predict = snapshot()
    prediction = controller.predict(
        profile, {"x": 3}, baseline="fallback", learn=True,
    )
    after_predict = snapshot()
    controller.observe_result(8, prediction=prediction.value)
    after_first_settle = snapshot()
    second = controller.predict(
        profile, {"x": 4}, baseline="fallback", learn=True,
    )
    controller.observe_result(10, prediction=second.value)
    after_second_settle = snapshot()
    frozen_before = snapshot()
    frozen_values = []
    for _ in range(5):
        result = controller.predict(profile, {"x": 5}, baseline="fallback")
        frozen_values.append(result.value)
    frozen_after = snapshot()
    invariant = (
        prediction.reason == "selected"
        and prediction.value == 8
        and second.reason == "selected"
        and second.value == 10
        and before_predict == after_predict
        and after_first_settle["hits"] == 1
        and after_first_settle["tries"] == 1
        and after_second_settle["hits"] == 2
        and after_second_settle["tries"] == 2
        and after_second_settle["status"] == "active"
        and after_second_settle["rule_events"] == [[2, 2], [2, 2]]
        and frozen_before == frozen_after
        and frozen_values == [12, 12, 12, 12, 12]
    )
    return {
        "discovery_no_credit": before_predict == after_predict,
        "settle_credits_macro_and_children": (
            after_first_settle["hits"] == 1
            and after_first_settle["tries"] == 1
            and after_second_settle["hits"] == 2
            and after_second_settle["tries"] == 2
            and after_second_settle["status"] == "active"
            and after_second_settle["rule_events"] == [[2, 2], [2, 2]]
        ),
        "frozen_predict_does_not_mutate": frozen_before == frozen_after,
        "frozen_values": frozen_values,
        "prediction": {
            "value": prediction.value,
            "reason": prediction.reason,
            "status": rule.status,
        },
        "passed": bool(invariant),
    }


def profile_ablation(count=8, train=4, tests=16):
    keys = [f"key-{index}" for index in range(count)]
    intermediates = {key: f"mid-{index}" for index, key in enumerate(keys)}
    answers = {
        intermediates[key]: f"answer-{index}"
        for index, key in enumerate(keys)
    }
    expected = {key: answers[intermediates[key]] for key in keys}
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
    proposer = MacroRuleProposer(library)
    fit_profile = ContextProfile(context={"ctx": (1.0, 0.0)})
    rule = proposer.chain(
        lookup1, lookup2, rule_id="compose_relations",
        profile=fit_profile,
    )
    controller = MacroRuleController(library)
    for episode in range(train):
        key = keys[episode % len(keys)]
        prediction = controller.predict(
            fit_profile, {"key": key}, baseline="fallback", learn=True,
        )
        controller.observe_result(expected[key], prediction=prediction.value)
    hits = 0
    for index in range(tests):
        key = keys[index % len(keys)]
        prediction = controller.predict(
            fit_profile, {"key": key}, baseline="fallback",
        )
        hits += int(prediction.value == expected[key])
    mismatched = ContextProfile(context={"ctx": (0.0, 1.0)})
    mismatched_hits = 0
    for index in range(tests):
        key = keys[index % len(keys)]
        prediction = controller.predict(
            mismatched, {"key": key}, baseline="fallback",
        )
        mismatched_hits += int(prediction.value == expected[key])
    return {
        "profile_contexts": len(rule.profile.contexts),
        "status": rule.status,
        "matching_profile_accuracy": hits / tests if tests else 0.0,
        "mismatched_profile_hits": mismatched_hits,
        "mismatched_profile_total": tests,
        "mismatched_profile_accuracy": (
            mismatched_hits / tests if tests else 0.0
        ),
    }


def determinism_sweep():
    configs = ((4, 2, 8), (6, 3, 12), (8, 4, 16), (12, 4, 20))
    runs = []
    for count, train, tests in configs:
        result = proposal_run(count, train, tests)
        runs.append({
            "config": [count, train, tests],
            "status": result["macro_status"],
            "proposal_count": result["proposal"]["count"],
            "macro_accuracy": result["frozen"]["macro_accuracy"],
            "macro_hits": result["frozen"]["macro_hits"],
            "tests": result["frozen"]["total"],
            "single_step_hits": result["frozen"]["single_step_hits"],
            "evidence_hits": result["evidence"]["macro"]["hits"],
        })
    repeat_a = proposal_run(8, 4, 16)
    repeat_b = proposal_run(8, 4, 16)
    return {
        "runs": runs,
        "deterministic": repeat_a == repeat_b,
        "all_active": all(item["status"] == "active" for item in runs),
        "all_perfect": all(
            item["macro_accuracy"] == 1.0 for item in runs
        ),
        "all_single_step_zero": all(
            item["single_step_hits"] == 0 for item in runs
        ),
    }


def negative_transfer_adaptation(episodes=4):
    library = RuleLibrary(min_confirmations=2)
    library.register_atomic(AtomicRule(
        "step_one", ("x",), ("y",), _inc,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "step_two", ("x",), ("y",), _plus_two,
        input_kinds=("number",), output_kinds=("number",),
    ))
    ctx_a = ContextProfile(context={"situation": (1.0, 0.0)})
    ctx_b = ContextProfile(context={"situation": (0.8, 0.6)})

    def make_rule(rule_id, step_id, profile, status):
        return MacroRule(
            rule_id,
            slots=(RuleSlot("x", kind="number"),),
            steps=(RuleStep("s", step_id, {"x": "x"}, {"y": "y"}),),
            outputs=("y",),
            output_kinds=("number",),
            status=status,
            profile=RuleProfile([profile]),
        )

    rule_a = make_rule("rule_a", "step_one", ctx_a, "active")
    rule_b = make_rule("rule_b", "step_two", ctx_b, "candidate")
    library.register_macro(rule_a)
    library.register_macro(rule_b)
    controller = MacroRuleController(library)

    # Seed rule_a as a validated active rule on context A.
    for _ in range(2):
        prediction = controller.predict(
            ctx_a, {"x": 5}, baseline="fallback", learn=True,
        )
        controller.observe_result(6, prediction=prediction.value)

    def evaluate(ctx, rule_id, samples=4):
        hits = 0
        for index in range(samples):
            x = 3 + index
            expected = x + (1 if rule_id == "rule_a" else 2)
            prediction = controller.predict(
                ctx, {"x": x}, baseline="fallback",
            )
            hits += int(prediction.value == expected)
        return hits, samples

    pre_a = evaluate(ctx_a, "rule_a")
    pre_b = evaluate(ctx_b, "rule_b")
    online = []
    for episode in range(episodes):
        prediction = controller.predict(
            ctx_b, {"x": 5}, baseline="fallback", learn=True,
        )
        online.append({
            "episode": episode,
            "prediction": prediction.value,
            "reason": prediction.reason,
            "rule": prediction.rule.rule_id if prediction.rule else None,
            "correct": prediction.value == 7,
            "status_before": rule_b.status,
        })
        controller.observe_result(7, prediction=prediction.value)
    post_a = evaluate(ctx_a, "rule_a")
    post_b = evaluate(ctx_b, "rule_b")
    first_correct = next(
        (item["episode"] for item in online if item["correct"]), None,
    )
    return {
        "pre": {
            "context_a_accuracy": pre_a[0] / pre_a[1],
            "context_b_accuracy": pre_b[0] / pre_b[1],
        },
        "online": online,
        "first_correct_episode": first_correct,
        "post": {
            "context_a_accuracy": post_a[0] / post_a[1],
            "context_b_accuracy": post_b[0] / post_b[1],
        },
        "rule_b_status": rule_b.status,
        "rule_a_status": rule_a.status,
    }


def run():
    return {
        "invariants": invariant_checks(),
        "ablation": profile_ablation(),
        "sweep": determinism_sweep(),
        "negative_transfer": negative_transfer_adaptation(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run()
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
