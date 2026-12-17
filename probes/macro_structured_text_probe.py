"""Macro-rule validation on constructed structured text.

Reuses the deterministic text-scenario generators from
``probes/text_scenario_suite.py`` to build structured records in eight
different surface formats (key-value, JSON-like, logs, procedural English,
dialogue, SQL-like, Chinese notes, formula traces).

Each record is stored as a token sequence in a memory tree.  Two atomic rules
read fields from the retrieved structured text:

    lookup_link(record_id)   -> linked record id
    lookup_target(record_id) -> target token

Only chaining them resolves a two-hop relation:

    record_id --lookup_link--> linked_id --lookup_target--> answer

The macro rule is proposed automatically by ``MacroRuleProposer.chain`` from
the typed interfaces, validated online on records from four surface formats,
then frozen and evaluated on held-out records from all eight formats.
"""
from __future__ import annotations

import argparse
import json
import random
import re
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
    RuleBinding,
    RuleLibrary,
    StepResult,
)
from probes.macro_rule_probe import embed
from probes.text_scenario_suite import SCENARIOS, generate_tokens

TRAIN_FORMATS = ("kv_records", "json_config", "log_events", "dialogue_qa")
DELIMITERS = {"=", ":", "：", "is"}
_CLEAN_STRIP = "\"'`,;.。；，"
_WORD = re.compile(r"^[\w-]+$", re.UNICODE)


def clean_token(token) -> str:
    text = str(token).strip()
    while text and text[0] in "\"'":
        text = text[1:]
    while text and text[-1] in _CLEAN_STRIP:
        text = text[:-1]
    return text


def scan_field(tokens, field: str):
    """Return ``(value, reason)`` scanning ``field <delimiter> value``."""
    values = []
    for index in range(len(tokens) - 2):
        if clean_token(tokens[index]) != field:
            continue
        if clean_token(tokens[index + 1]) not in DELIMITERS:
            continue
        value = clean_token(tokens[index + 2])
        if value and value not in values:
            values.append(value)
    if not values:
        return None, "field_not_found"
    if len(values) > 1:
        return None, "ambiguous_field"
    return values[0], "ok"


def read_field(tokens, field: str):
    value, _ = scan_field(tokens, field)
    return value


RESERVED_TOKENS = {"link", "target", "record", "next", "result"}


def _payload_tokens(name: str, seed: int, count: int = 5) -> list[str]:
    tokens = generate_tokens(name, seed, max(200, count * 40))
    cleaned = []
    for token in tokens:
        value = clean_token(token)
        if not value or value in RESERVED_TOKENS:
            continue
        if not _WORD.match(value):
            continue
        if value not in cleaned:
            cleaned.append(value)
    return cleaned[:count]


def _target_tokens(name: str, seed: int, count: int) -> list[str]:
    tokens = generate_tokens(name, seed, 2400)
    cleaned = []
    for token in tokens:
        value = clean_token(token)
        if not value or value in RESERVED_TOKENS:
            continue
        if not _WORD.match(value):
            continue
        if value not in cleaned:
            cleaned.append(value)
    if len(cleaned) < count:
        raise ValueError(f"not enough target tokens for {name}: {len(cleaned)}")
    rng = random.Random(f"{name}:{seed}:targets")
    return rng.sample(cleaned, count)


def render_record(
    name: str, record_id: str, link_id: str, target: str,
    payload: list[str], *,
    link_label: str = "link", target_label: str = "target",
) -> tuple[str, ...]:
    """Render one record in the surface format of a constructed scenario."""
    body = tuple(payload)
    if name == "kv_records":
        return (
            "record", record_id, ":", link_label, "=", link_id, ";",
            target_label, "=", target, ";", *body, "\n",
        )
    if name == "json_config":
        return (
            "{", '"record"', ":", f'"{record_id}"', ",",
            f'"{link_label}"', ":", f'"{link_id}"', ",",
            f'"{target_label}"', ":", f'"{target}"', ",",
            '"payload"', ":", list(body), "}", "\n",
        )
    if name == "log_events":
        return (
            "[", "2024-03-12", "08:15:30", "]", "INFO",
            "record", "=", record_id, link_label, "=", link_id,
            target_label, "=", target, "payload", "=", *body, "\n",
        )
    if name == "procedural_en":
        return (
            "First", ",", "record", record_id, ";",
            link_label, "is", link_id, ";", target_label, "is", target, ".",
            *body, "\n",
        )
    if name == "dialogue_qa":
        return (
            "A", ":", "remember", record_id, ";",
            "B", ":", link_label, "is", link_id, ".",
            target_label, "is", target, ".", *body, "\n",
        )
    if name == "sql_queries":
        return (
            "SELECT", link_label, ",", target_label, "FROM", "records",
            "WHERE", "record", "=", record_id, "AND", link_label, "=",
            link_id, "AND", target_label, "=", target, ";", *body, "\n",
        )
    if name == "zh_notes":
        return (
            "记录", record_id, "：", link_label, "：", link_id, "；",
            target_label, "：", target, "。", *body, "\n",
        )
    if name == "formula_traces":
        return (
            "let", "record", "=", record_id, ";",
            "let", link_label, "=", link_id, ";",
            "let", target_label, "=", target, ";", *body, "\n",
        )
    raise ValueError(f"unknown scenario: {name}")


def build_records(
    name: str, seed: int, count: int = 8, *,
    link_label: str = "link", target_label: str = "target",
):
    """Create a relation ring with distinct target tokens per record."""
    targets = _target_tokens(name, seed, count)
    payload = _payload_tokens(name, seed)
    ids = [f"s{seed}-{name}-r{index:02d}" for index in range(count)]
    links = {ids[index]: ids[(index + 1) % count] for index in range(count)}
    target_by_id = {ids[index]: targets[index] for index in range(count)}
    expected = {
        record_id: target_by_id[links[record_id]] for record_id in ids
    }
    texts = {
        record_id: render_record(
            name, record_id, links[record_id], target_by_id[record_id],
            payload, link_label=link_label, target_label=target_label,
        )
        for record_id in ids
    }
    return ids, links, target_by_id, expected, texts


def build_memory(relations, width: int):
    total_tokens = sum(len(value) for value in relations.values())
    config = FuzzyPointerConfig(
        use_experience=False,
        max_nodes=max(128, 2 * len(relations) + 4),
        max_candidates=max(16, len(relations) + 4),
        max_content_items=max(1024, total_tokens + len(relations)),
    )
    controller = FuzzyReferenceController(config=config)
    keys = sorted(relations)
    index = {key: position for position, key in enumerate(keys)}
    vectors = {}
    leaves = []
    for key in keys:
        vector = [0.0] * width
        vector[index[key]] = 1.0
        vector = tuple(vector)
        vectors[key] = vector
        profile = ContextProfile(context={"record": vector})
        leaves.append(controller.remember(relations[key], profile))
    root = controller.group(leaves)
    controller.focus(root)
    return controller, vectors


class LookupField:
    def __init__(self, memory, vectors, field: str, output: str):
        self.memory = memory
        self.vectors = vectors
        self.field = field
        self.output = output

    def __call__(self, binding, context):
        record_id = binding.get("record_id")
        if record_id is None:
            return StepResult(success=False, reason="missing_record_id")
        vector = self.vectors.get(record_id)
        if vector is None:
            return StepResult(success=False, reason="unknown_record")
        profile = ContextProfile(context={"record": vector})
        prediction = self.memory.forecast(None, profile, baseline=None)
        if prediction.reason != "selected" or prediction.value is None:
            return StepResult(
                success=False,
                reason=prediction.reason or "unresolved_record",
                confidence=0.0,
            )
        scored = prediction.scored
        best = float(scored[0].score.total) if scored else 0.0
        second = float(scored[1].score.total) if len(scored) > 1 else 0.0
        confidence = max(0.0, min(1.0, best - max(0.0, second)))
        value, reason = scan_field(prediction.value, self.field)
        if value is None:
            return StepResult(success=False, reason=reason, confidence=0.0)
        return StepResult({self.output: value}, confidence=confidence)


def run_seed(seed: int, records_per_format: int = 8, train_per_format: int = 2):
    records = {}
    all_ids = []
    links = {}
    direct_targets = {}
    expected = {}
    by_format = {}
    for name in SCENARIOS:
        ids, link_map, target_map, answer_map, texts = build_records(
            name, seed, records_per_format,
        )
        by_format[name] = ids
        for record_id in ids:
            records[record_id] = texts[record_id]
            all_ids.append(record_id)
        links.update(link_map)
        direct_targets.update(target_map)
        expected.update(answer_map)

    memory, vectors = build_memory(records, len(records))
    library = RuleLibrary(min_confirmations=2)
    link_rule = AtomicRule(
        "lookup_link", ("record_id",), ("link",),
        LookupField(memory, vectors, "link", "link"),
        input_kinds=("record_id",), output_kinds=("record_id",),
    )
    target_rule = AtomicRule(
        "lookup_target", ("record_id",), ("answer",),
        LookupField(memory, vectors, "target", "answer"),
        input_kinds=("record_id",), output_kinds=("answer",),
    )
    library.register_atomic(link_rule)
    library.register_atomic(target_rule)
    profile = ContextProfile(context={"task": embed("structured_record_lookup")})
    proposer = MacroRuleProposer(library)
    macro = proposer.chain(
        link_rule, target_rule, rule_id="resolve_linked_field",
        profile=profile,
    )
    controller = MacroRuleController(library)

    train_ids = [
        record_id
        for name in TRAIN_FORMATS
        for record_id in by_format[name][:train_per_format]
    ]
    online = []
    for record_id in train_ids:
        prediction = controller.predict(
            profile, {"record_id": record_id},
            baseline="fallback", learn=True,
        )
        online.append({
            "record": record_id,
            "prediction": prediction.value,
            "reason": prediction.reason,
            "correct": prediction.value == expected[record_id],
            "status_before": library.get_rule("resolve_linked_field").status,
        })
        controller.observe_result(
            expected[record_id], prediction=prediction.value,
        )
    active_status = library.get_rule("resolve_linked_field").status

    test_ids = [
        record_id
        for name in SCENARIOS
        for record_id in by_format[name][train_per_format:train_per_format + 2]
    ]
    evidence_before = (
        library.evidence_for("resolve_linked_field").tries,
        library.evidence_for("resolve_linked_field").hits,
        library.evidence_for("lookup_link").tries,
        library.evidence_for("lookup_target").tries,
    )
    frozen = {"hits": 0, "total": 0, "by_scenario": {}}
    single_link_hits = direct_target_hits = 0
    for record_id in test_ids:
        name = record_id.split("-")[1]
        prediction = controller.predict(
            profile, {"record_id": record_id}, baseline="fallback",
        )
        hit = int(prediction.value == expected[record_id])
        frozen["hits"] += hit
        frozen["total"] += 1
        row = frozen["by_scenario"].setdefault(name, {"hits": 0, "total": 0})
        row["hits"] += hit
        row["total"] += 1
        link_result = link_rule.apply(
            RuleBinding({"record_id": record_id}), None,
        )
        target_result = target_rule.apply(
            RuleBinding({"record_id": record_id}), None,
        )
        single_link_hits += int(
            link_result.success
            and link_result.bindings.get("link") == expected[record_id]
        )
        direct_target_hits += int(
            target_result.success
            and target_result.bindings.get("answer") == expected[record_id]
        )
    evidence_after = (
        library.evidence_for("resolve_linked_field").tries,
        library.evidence_for("resolve_linked_field").hits,
        library.evidence_for("lookup_link").tries,
        library.evidence_for("lookup_target").tries,
    )
    for name, row in frozen["by_scenario"].items():
        row["accuracy"] = row["hits"] / row["total"]
    return {
        "seed": seed,
        "proposal": {
            "count": len(proposer.proposals),
            "operator": macro.metadata.get("operator"),
            "rule_id": macro.rule_id,
            "status_initial": online[0]["status_before"] if online else None,
            "slots": [slot.name for slot in macro.slots],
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
        },
        "online": online,
        "macro_status": active_status,
        "frozen": {
            "hits": frozen["hits"],
            "total": frozen["total"],
            "accuracy": (
                frozen["hits"] / frozen["total"] if frozen["total"] else 0.0
            ),
            "by_scenario": frozen["by_scenario"],
            "single_link_hits": single_link_hits,
            "direct_target_hits": direct_target_hits,
            "baseline_accuracy": 0.0,
        },
        "evidence": {
            "macro": {
                "tries": library.evidence_for("resolve_linked_field").tries,
                "hits": library.evidence_for("resolve_linked_field").hits,
            },
            "lookup_link": {
                "tries": library.evidence_for("lookup_link").tries,
                "hits": library.evidence_for("lookup_link").hits,
            },
            "lookup_target": {
                "tries": library.evidence_for("lookup_target").tries,
                "hits": library.evidence_for("lookup_target").hits,
            },
        },
        "frozen_evidence_unchanged": evidence_before == evidence_after,
        "train_formats": list(TRAIN_FORMATS),
        "test_formats": list(SCENARIOS),
    }


def summarize(records):
    scenarios = list(SCENARIOS)
    by_scenario = {}
    for name in scenarios:
        hits = sum(
            record["frozen"]["by_scenario"][name]["hits"]
            for record in records
        )
        total = sum(
            record["frozen"]["by_scenario"][name]["total"]
            for record in records
        )
        by_scenario[name] = {
            "hits": hits,
            "total": total,
            "accuracy": hits / total if total else 0.0,
        }
    frozen_hits = sum(record["frozen"]["hits"] for record in records)
    frozen_total = sum(record["frozen"]["total"] for record in records)
    return {
        "seeds": [record["seed"] for record in records],
        "all_active": all(
            record["macro_status"] == "active" for record in records
        ),
        "all_frozen_evidence_unchanged": all(
            record["frozen_evidence_unchanged"] for record in records
        ),
        "frozen_hits": frozen_hits,
        "frozen_total": frozen_total,
        "frozen_accuracy": (
            frozen_hits / frozen_total if frozen_total else 0.0
        ),
        "by_scenario": by_scenario,
        "train_formats": list(TRAIN_FORMATS),
        "unseen_formats": [
            name for name in SCENARIOS if name not in TRAIN_FORMATS
        ],
    }


def run(seeds=(7, 17, 27)):
    records = [run_seed(seed) for seed in seeds]
    return {"records": records, "summary": summarize(records)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(tuple(args.seeds))
    print(json.dumps(result["summary"], indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
