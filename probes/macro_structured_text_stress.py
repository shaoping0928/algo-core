"""Stress, baseline, evolution and failure-mode checks for macro rules on
constructed structured text.

Builds on ``probes/macro_structured_text_probe.py`` and covers the gaps of the
clean two-hop validation:

* strong baselines (fixed two-step pipeline, single steps, substitution);
* ambiguous, missing and unknown record fields with safe fallback;
* field-label variants via ``specialize`` and ``substitute``;
* noisy query cues against fuzzy retrieval.
"""
from __future__ import annotations

import argparse
import json
import math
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
    MacroRuleExecutor,
    MacroRuleProposer,
    RuleBinding,
    RuleLibrary,
)
from probes.macro_rule_probe import embed
from probes.macro_structured_text_probe import (
    LookupField,
    build_memory,
    build_records,
)


def _setup(relations, *, fields=("link", "target"), rule_id="resolve_linked_field",
           profile=None, min_confirmations=2, min_confidence=0.0):
    memory, vectors = build_memory(relations, len(relations))
    library = RuleLibrary(min_confirmations=min_confirmations)
    link_rule = AtomicRule(
        f"lookup_{fields[0]}", ("record_id",), ("link",),
        LookupField(memory, vectors, fields[0], "link"),
        input_kinds=("record_id",), output_kinds=("record_id",),
    )
    target_rule = AtomicRule(
        f"lookup_{fields[1]}", ("record_id",), ("answer",),
        LookupField(memory, vectors, fields[1], "answer"),
        input_kinds=("record_id",), output_kinds=("answer",),
    )
    library.register_atomic(link_rule)
    library.register_atomic(target_rule)
    proposer = MacroRuleProposer(library)
    macro = proposer.chain(
        link_rule, target_rule, rule_id=rule_id, profile=profile,
    )
    controller = MacroRuleController(
        library, min_confidence=min_confidence,
    )
    executor = MacroRuleExecutor(library)
    return {
        "memory": memory,
        "vectors": vectors,
        "library": library,
        "link_rule": link_rule,
        "target_rule": target_rule,
        "proposer": proposer,
        "macro": macro,
        "controller": controller,
        "executor": executor,
    }


def _train(controller, profile, ids, expected, *, variant=None):
    rows = []
    for record_id in ids:
        binding = {"record_id": record_id}
        if variant is not None:
            binding["variant"] = variant
        prediction = controller.predict(
            profile, binding, baseline="fallback", learn=True,
        )
        rows.append({
            "record": record_id,
            "value": prediction.value,
            "reason": prediction.reason,
            "correct": prediction.value == expected[record_id],
        })
        controller.observe_result(expected[record_id], prediction=prediction.value)
    return rows


def credit_and_baseline_audit(seed=7):
    ids, links, targets, expected, texts = build_records(
        "kv_records", seed, 8,
    )
    profile = ContextProfile(context={"ctx": (1.0, 0.0)})
    system = _setup(texts, profile=profile)
    controller = system["controller"]
    macro = system["macro"]
    library = system["library"]
    link_rule = system["link_rule"]
    target_rule = system["target_rule"]
    executor = system["executor"]
    train_ids = ids[:2]
    online = _train(controller, profile, train_ids, expected)
    macro_status = library.get_rule(macro.rule_id).status
    evidence_after_training = {
        "macro": [library.evidence_for(macro.rule_id).tries,
                  library.evidence_for(macro.rule_id).hits],
        "link": [library.evidence_for(link_rule.rule_id).tries,
                 library.evidence_for(link_rule.rule_id).hits],
        "target": [library.evidence_for(target_rule.rule_id).tries,
                   library.evidence_for(target_rule.rule_id).hits],
    }
    test_ids = ids[2:6]
    macro_hits = fixed_hits = link_hits = target_hits = 0
    for record_id in test_ids:
        prediction = controller.predict(
            profile, {"record_id": record_id}, baseline="fallback",
        )
        macro_hits += int(prediction.value == expected[record_id])
        link_result = link_rule.apply(
            RuleBinding({"record_id": record_id}), None,
        )
        link_hits += int(
            link_result.success
            and link_result.bindings.get("link") == expected[record_id]
        )
        if link_result.success:
            fixed_result = target_rule.apply(
                RuleBinding({"record_id": link_result.bindings.get("link")}),
                None,
            )
            fixed_hits += int(
                fixed_result.success
                and fixed_result.bindings.get("answer") == expected[record_id]
            )
        direct = target_rule.apply(
            RuleBinding({"record_id": record_id}), None,
        )
        target_hits += int(
            direct.success
            and direct.bindings.get("answer") == expected[record_id]
        )
    missing_rule = AtomicRule(
        "lookup_missing", ("record_id",), ("link",),
        LookupField(
            system["memory"], system["vectors"], "missing", "link",
        ),
        input_kinds=("record_id",), output_kinds=("record_id",),
    )
    library.register_atomic(missing_rule)
    broken = system["proposer"].substitute(
        macro, "s1", missing_rule, rule_id="broken_variant",
    )
    broken_failures = 0
    broken_wrong = 0
    for record_id in test_ids:
        result = executor.execute(broken, {"record_id": record_id})
        if not result.success:
            broken_failures += int(result.reason == "field_not_found")
        elif result.value != expected[record_id]:
            broken_wrong += 1
    evidence_before_frozen = (
        library.evidence_for(macro.rule_id).tries,
        library.evidence_for(macro.rule_id).hits,
    )
    for record_id in test_ids:
        controller.predict(profile, {"record_id": record_id}, baseline="fallback")
    evidence_after_frozen = (
        library.evidence_for(macro.rule_id).tries,
        library.evidence_for(macro.rule_id).hits,
    )
    total = len(test_ids)
    return {
        "online": online,
        "macro_status": macro_status,
        "evidence_after_training": evidence_after_training,
        "test_total": total,
        "macro_accuracy": macro_hits / total,
        "fixed_two_step_accuracy": fixed_hits / total,
        "link_only_accuracy": link_hits / total,
        "direct_target_accuracy": target_hits / total,
        "broken_substitution_failures": broken_failures,
        "broken_substitution_wrong_adoptions": broken_wrong,
        "frozen_evidence_unchanged": (
            evidence_before_frozen == evidence_after_frozen
        ),
    }


def failure_audit(seed=7):
    ids, links, targets, expected, texts = build_records(
        "kv_records", seed, 4,
    )
    relations = dict(texts)
    expected = dict(expected)
    duplicate_id = "dup-same"
    relations[duplicate_id] = (
        "record", duplicate_id, ":", "link", "=", ids[1], ";",
        "link", "=", ids[1], ";", "target", "=", targets[ids[1]], ";\n",
    )
    expected[duplicate_id] = targets[ids[1]]
    relations["bad-missing-link"] = (
        "record", "bad-missing-link", ":", "target", "=",
        targets[ids[0]], ";\n",
    )
    relations["bad-ambiguous-link"] = (
        "record", "bad-ambiguous-link", ":", "link", "=", ids[1], ";",
        "link", "=", ids[2], ";", "target", "=", targets[ids[1]], ";\n",
    )
    relations["bad-no-target-record"] = (
        "record", "bad-no-target-record", ":\n",
    )
    relations["bad-missing-target"] = (
        "record", "bad-missing-target", ":", "link", "=",
        "bad-no-target-record", ";\n",
    )
    profile = ContextProfile(context={"ctx": (1.0, 0.0)})
    system = _setup(relations, profile=profile)
    controller = system["controller"]
    library = system["library"]
    macro = system["macro"]
    _train(controller, profile, ids[:2], expected)

    valid_ids = [ids[2], ids[3], duplicate_id]
    valid_hits = 0
    for record_id in valid_ids:
        prediction = controller.predict(
            profile, {"record_id": record_id}, baseline="fallback",
        )
        valid_hits += int(prediction.value == expected[record_id])

    cases = {
        "missing_link": ("bad-missing-link", "field_not_found"),
        "ambiguous_link": ("bad-ambiguous-link", "ambiguous_field"),
        "missing_target": ("bad-missing-target", "field_not_found"),
        "unknown_record": ("bad-unknown", "unknown_record"),
    }
    failures = {}
    wrong_adoptions = 0
    for name, (record_id, expected_reason) in cases.items():
        prediction = controller.predict(
            profile, {"record_id": record_id},
            baseline="fallback", learn=True,
        )
        macro_reason = (
            prediction.candidates[0].result.reason
            if prediction.candidates else ""
        )
        fallback = prediction.value == "fallback"
        if not fallback:
            wrong_adoptions += 1
        failures[name] = {
            "prediction_reason": prediction.reason,
            "macro_reason": macro_reason,
            "fallback": fallback,
            "expected_reason": expected_reason,
        }
        controller.observe_result("fallback", prediction=prediction.value)
    evidence = library.evidence_for(macro.rule_id)
    return {
        "valid_total": len(valid_ids),
        "valid_hits": valid_hits,
        "valid_accuracy": valid_hits / len(valid_ids),
        "failures": failures,
        "wrong_adoptions": wrong_adoptions,
        "execution_failures": evidence.execution_failures,
        "applicability_failures": evidence.applicability_failures,
    }


def field_variant_evolution(seed=7):
    std_ids, _, _, std_expected, std_texts = build_records(
        "kv_records", seed, 8,
    )
    alt_ids, _, _, alt_expected, alt_texts = build_records(
        "formula_traces", seed + 100, 8,
        link_label="next", target_label="result",
    )
    relations = dict(std_texts)
    relations.update(alt_texts)
    expected = dict(std_expected)
    expected.update(alt_expected)

    memory, vectors = build_memory(relations, len(relations))
    library = RuleLibrary(min_confirmations=2)
    rules = {
        "link": AtomicRule(
            "lookup_link", ("record_id",), ("link",),
            LookupField(memory, vectors, "link", "link"),
            input_kinds=("record_id",), output_kinds=("record_id",),
        ),
        "target": AtomicRule(
            "lookup_target", ("record_id",), ("answer",),
            LookupField(memory, vectors, "target", "answer"),
            input_kinds=("record_id",), output_kinds=("answer",),
        ),
        "next": AtomicRule(
            "lookup_next", ("record_id",), ("link",),
            LookupField(memory, vectors, "next", "link"),
            input_kinds=("record_id",), output_kinds=("record_id",),
        ),
        "result": AtomicRule(
            "lookup_result", ("record_id",), ("answer",),
            LookupField(memory, vectors, "result", "answer"),
            input_kinds=("record_id",), output_kinds=("answer",),
        ),
    }
    for rule in rules.values():
        library.register_atomic(rule)
    ctx_std = ContextProfile(context={"ctx": (1.0, 0.0)})
    ctx_alt = ContextProfile(context={"ctx": (0.0, 1.0)})
    proposer = MacroRuleProposer(library)
    base = proposer.chain(
        rules["link"], rules["target"], rule_id="resolve_standard",
        profile=ctx_std,
    )
    controller = MacroRuleController(library)
    std_online = _train(
        controller, ctx_std, std_ids[:2], expected, variant="std",
    )
    specialized = proposer.specialize(
        base, lambda binding: binding.get("variant") == "alt",
        rule_id="resolve_variant", profile=ctx_alt,
    )
    step_sub = proposer.substitute(
        specialized, "s1", rules["next"], rule_id="resolve_variant",
        profile=ctx_alt,
    )
    evolved = proposer.substitute(
        step_sub, "s2", rules["result"], rule_id="resolve_variant",
        profile=ctx_alt,
    )
    alt_online = _train(
        controller, ctx_alt, alt_ids[:2], expected, variant="alt",
    )
    std_test = std_ids[2:6]
    alt_test = alt_ids[2:6]
    evidence_before = (
        library.evidence_for("resolve_variant").tries,
        library.evidence_for("resolve_variant").hits,
        library.evidence_for("lookup_next").tries,
        library.evidence_for("lookup_result").tries,
    )
    std_hits = 0
    for record_id in std_test:
        prediction = controller.predict(
            ctx_std, {"record_id": record_id, "variant": "std"},
            baseline="fallback",
        )
        std_hits += int(prediction.value == expected[record_id])
    alt_hits = 0
    for record_id in alt_test:
        prediction = controller.predict(
            ctx_alt, {"record_id": record_id, "variant": "alt"},
            baseline="fallback",
        )
        alt_hits += int(prediction.value == expected[record_id])
    guarded = controller.predict(
        ctx_alt, {"record_id": alt_test[0], "variant": "std"},
        baseline="fallback",
    )
    evidence_after = (
        library.evidence_for("resolve_variant").tries,
        library.evidence_for("resolve_variant").hits,
        library.evidence_for("lookup_next").tries,
        library.evidence_for("lookup_result").tries,
    )
    return {
        "proposal_operators": [
            item.metadata.get("operator") for item in proposer.proposals
        ],
        "proposal_count": len(proposer.proposals),
        "base_status": library.get_rule("resolve_standard").status,
        "std_online": std_online,
        "alt_online": alt_online,
        "evolved_version": evolved.version,
        "evolved_status": library.get_rule("resolve_variant").status,
        "blocked_versions": [
            {
                "version": version,
                "status": library.get_rule("resolve_variant", version).status,
                "hits": library.evidence_for("resolve_variant", version).hits,
                "execution_failures": library.evidence_for(
                    "resolve_variant", version,
                ).execution_failures,
            }
            for version in (1, 2)
        ],
        "frozen_std_hits": std_hits,
        "frozen_std_total": len(std_test),
        "frozen_alt_hits": alt_hits,
        "frozen_alt_total": len(alt_test),
        "frozen_evidence_unchanged": evidence_before == evidence_after,
        "guard_mismatch_fallback": (
            guarded.value == "fallback"
            and guarded.reason in ("execution_failed", "conflict", "low_confidence")
        ),
    }


def noisy_retrieval_audit(seed=7, min_confidence=0.2):
    ids, links, targets, expected, texts = build_records(
        "kv_records", seed, 4,
    )
    profile = ContextProfile(context={"task": embed("structured_noise_audit")})
    system = _setup(
        texts, profile=profile, min_confidence=min_confidence,
    )
    controller = system["controller"]
    vectors = system["vectors"]
    _train(controller, profile, ids[:2], expected)
    width = len(ids)
    levels = [0.0, 0.25, 0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 1.0]
    aliases = {}
    for noise in levels:
        for index, record_id in enumerate(ids):
            vector = [0.0] * width
            vector[index] = 1.0 - noise
            vector[(index + 1) % width] = noise
            norm = math.sqrt(sum(value * value for value in vector))
            vector = tuple(value / norm for value in vector)
            alias = f"q{noise}-{index}"
            aliases[alias] = vector
    vectors.update(aliases)
    rows = []
    for noise in levels:
        hits = wrong = abstentions = 0
        reasons = {}
        for index, record_id in enumerate(ids):
            alias = f"q{noise}-{index}"
            prediction = controller.predict(
                profile, {"record_id": alias}, baseline="fallback",
            )
            if prediction.value != "fallback":
                if prediction.value == expected[record_id]:
                    hits += 1
                else:
                    wrong += 1
            else:
                abstentions += 1
                detail = prediction.reason
                if detail == "execution_failed" and prediction.candidates:
                    detail = (
                        prediction.candidates[0].result.reason
                        or "execution_failed"
                    )
                reasons[detail] = reasons.get(detail, 0) + 1
        total = len(ids)
        rows.append({
            "noise": noise,
            "total": total,
            "hits": hits,
            "abstentions": abstentions,
            "wrong": wrong,
            "accuracy": hits / total,
            "abstention_rate": abstentions / total,
            "wrong_rate": wrong / total,
            "reasons": reasons,
        })
    return {"min_confidence": min_confidence, "levels": rows}


def run(seed=7):
    return {
        "baseline_credit": credit_and_baseline_audit(seed),
        "failure_audit": failure_audit(seed),
        "field_variant_evolution": field_variant_evolution(seed),
        "noisy_retrieval": noisy_retrieval_audit(seed),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(args.seed)
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
