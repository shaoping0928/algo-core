"""Curriculum diagnostic: run feature discovery on very simple repeated text.

Starts from constant / short-period strings and only gradually reaches a
repeated short Chinese Q&A template.  The goal is to inspect what rules the
system proposes at the simplest levels before exposing it to complex text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    ContextFeatureLibrary,
    FeatureContentGate,
    FeatureFactorConfig,
    FeatureProposalConfig,
    FeatureProposalEngine,
    FeatureProfiler,
    SparseFeatureFactorHead,
    feature_expression,
)


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


def _nll_top1(probs, targets):
    chosen = probs[np.arange(len(targets)), targets]
    nll = float(-np.mean(np.log(np.maximum(chosen, 1e-12))))
    top1 = float(np.mean(probs.argmax(axis=1) == targets))
    return {"tokens": int(len(targets)), "nll": nll, "top1": top1}


def _content_samples(stream, node, vocab, profiler, limit=2):
    buckets = profiler.buckets(stream, node)
    tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
    n = len(buckets)
    if n == 0:
        return []
    chosen = []
    seen = set()
    for position in range(0, n, max(1, n // 32)):
        bucket = int(buckets[position])
        if bucket in seen:
            continue
        seen.add(bucket)
        chosen.append((position, bucket))
        if len(chosen) >= limit:
            break
    rows = []
    for position, bucket in chosen:
        start = max(0, position - 8)
        context = "".join(
            vocab[int(token)]
            for token in tokens[start:position + 1]
        )
        target_id = (
            int(tokens[position + 1])
            if position + 1 < len(tokens) else None
        )
        rows.append({
            "position": int(position),
            "bucket": bucket,
            "context": context,
            "next_token": (
                vocab[target_id] if target_id is not None else None
            ),
        })
    return rows


def build_curriculum():
    qa_one = "问：你好\n答：你好\n"
    qa_two = "问：你好\n答：你好\n问：再见\n答：再见\n"
    return [
        {
            "name": "constant_a",
            "description": "single character repeated",
            "text": "a" * 6000,
        },
        {
            "name": "alternating_ab",
            "description": "period-2 alternation",
            "text": "ab" * 3000,
        },
        {
            "name": "cycle_abc",
            "description": "period-3 cycle",
            "text": "abc" * 2000,
        },
        {
            "name": "run_aaab",
            "description": "period-4 run pattern",
            "text": "aaab" * 1500,
        },
        {
            "name": "run_aaabbb",
            "description": "period-6 run pattern",
            "text": "aaabbb" * 1000,
        },
        {
            "name": "repeated_qa_simple",
            "description": "one short Q&A template repeated",
            "text": qa_one * 600,
        },
        {
            "name": "repeated_qa_two",
            "description": "two short Q&A templates alternating",
            "text": qa_two * 300,
        },
    ]


def run_level(
    name, text, *,
    train_length=3600,
    discovery_length=800,
    val_length=800,
    test_length=800,
    max_offset=24,
    max_primitive_proposals=4,
    max_compositions=3,
    max_bucket_count=128,
    composition_rounds=3,
    factor_epochs=4,
    factor_batch=512,
    promotion_gain=1e-4,
    promotion_relative_gain=1e-4,
    validation_folds=2,
):
    total = len(text)
    train_text = text[:train_length]
    discovery_text = text[train_length:train_length + discovery_length]
    val_text = text[train_length + discovery_length:
                     train_length + discovery_length + val_length]
    test_text = text[train_length + discovery_length + val_length:
                     train_length + discovery_length + val_length + test_length]
    vocab = ["<UNK>"] + sorted(set(train_text))
    ids = {char: index for index, char in enumerate(vocab)}

    def encode(value):
        return np.asarray([ids.get(char, 0) for char in value],
                          dtype=np.int32)

    train = encode(train_text)
    discovery = encode(discovery_text)
    val = encode(val_text)
    test = encode(test_text)
    train_targets = train[1:]
    val_targets = val[1:]
    test_targets = test[1:]

    # Unigram base logits learned from train; deep features must improve on it.
    counts = np.bincount(train_targets, minlength=len(vocab)).astype(np.float64)
    counts[0] = 0.0
    prior = (counts + 1e-9) / (counts.sum() + 1e-9 * len(vocab))
    log_prior = np.log(prior).astype(np.float32)
    train_logits = np.tile(log_prior, (len(train_targets), 1))
    val_logits = np.tile(log_prior, (len(val_targets), 1))
    test_logits = np.tile(log_prior, (len(test_targets), 1))
    base_val_probs = _softmax(val_logits)

    library = ContextFeatureLibrary(
        max_nodes=64,
        promotion_gain=promotion_gain,
        promotion_relative_gain=promotion_relative_gain,
        min_validations=validation_folds,
    )
    profiler = FeatureProfiler(library, vocab)
    engine = FeatureProposalEngine(
        library, profiler,
        config=FeatureProposalConfig(
            max_offset=max_offset,
            max_primitive_proposals=max_primitive_proposals,
            windows=(4, 8),
            max_compositions=max_compositions,
            max_bucket_count=max_bucket_count,
            composition_mode="folded",
            max_composition_rounds=composition_rounds,
        ),
    )
    content_gate = FeatureContentGate()

    current_train_logits = train_logits.copy()
    current_val_logits = val_logits.copy()
    current_val_probs = base_val_probs.copy()
    valid_positions = np.arange(len(val_targets))
    folds = [
        fold for fold in np.array_split(valid_positions, validation_folds)
        if len(fold)
    ]
    accepted_factors = {}
    accepted_ids = []

    def proposal_record(proposal, audit):
        record = proposal.summary()
        record["bucket_audit"] = {
            "unique_buckets": audit.unique_buckets,
            "top_bucket": audit.top_bucket,
            "top_bucket_share": audit.top_bucket_share,
            "normalized_entropy": audit.normalized_entropy,
        }
        if proposal.node is not None:
            record["content_samples"] = _content_samples(
                train, proposal.node, vocab, profiler,
            )
        return record

    def evaluate_proposal(proposal):
        nonlocal current_train_logits, current_val_logits
        nonlocal current_val_probs
        node = proposal.node
        buckets_train = profiler.buckets(train, node)
        buckets_val = profiler.buckets(val, node)
        audit = profiler.audit(train, node)
        gate_reason = content_gate.check(audit, None)
        if gate_reason is not None:
            library.record_rejection(node.feature_id, gate_reason)
            proposal.status = "candidate"
            proposal.rejection_reason = gate_reason
            return proposal_record(proposal, audit)
        factor = SparseFeatureFactorHead(
            len(vocab), profiler.bucket_count(node),
            FeatureFactorConfig(
                lr=0.05, weight_decay=1e-4, epochs=factor_epochs,
                batch_size=factor_batch, seed=7,
            ),
        )
        factor.fit(current_train_logits, buckets_train, train_targets)
        candidate_val_logits = (
            current_val_logits + factor.W[buckets_val]
        )
        candidate_val_probs = _softmax(candidate_val_logits)
        fold_gains = []
        for fold in folds:
            fold_targets = val_targets[fold]
            before_true = current_val_probs[fold, fold_targets]
            after_true = candidate_val_probs[fold, fold_targets]
            nll_before = float(-np.mean(np.log(np.maximum(
                before_true, 1e-12,
            ))))
            nll_after = float(-np.mean(np.log(np.maximum(
                after_true, 1e-12,
            ))))
            fold_gains.append(library.record_validation(
                node.feature_id, nll_before, nll_after, int(len(fold)),
            ))
        proposal.validation_gains = fold_gains
        proposal.status = node.status
        if node.status == "active":
            accepted_factors[node.key] = factor
            accepted_ids.append(node.feature_id)
            current_train_logits = (
                current_train_logits + factor.W[buckets_train]
            )
            current_val_logits = candidate_val_logits
            current_val_probs = candidate_val_probs
        else:
            proposal.rejection_reason = "validation_gain_below_threshold"
        return proposal_record(proposal, audit)

    primitive_proposals = engine.propose_primitives(train, discovery)
    primitive_rows = []
    for proposal in primitive_proposals:
        if not proposal.selected:
            primitive_rows.append(proposal.summary())
        else:
            primitive_rows.append(evaluate_proposal(proposal))

    round_history = engine.run_composition_rounds(
        train, discovery, lambda proposal, round_index: evaluate_proposal(proposal),
        max_rounds=composition_rounds,
    )
    composition_rounds_rows = []
    for round_record in round_history:
        records_by_key = {}
        for item in round_record["assessed"]:
            if item["record"] is not None:
                records_by_key[item["feature_key"]] = item["record"]
        proposal_rows = []
        for summary in round_record["proposal_summaries"]:
            key = f"{summary['feature_id']}@{summary['version']}"
            proposal_rows.append(records_by_key.get(key, summary))
        composition_rounds_rows.append({
            "round": round_record["round"],
            "active_before": round_record["active_before"],
            "proposals": proposal_rows,
            "promoted": round_record["promoted"],
            "stopped_reason": round_record["stopped_reason"],
        })

    base_test = _nll_top1(_softmax(test_logits), test_targets)
    deep_test_logits = test_logits.copy()
    for node in library.active_nodes():
        factor = accepted_factors.get(node.key)
        if factor is None:
            continue
        deep_test_logits = (
            deep_test_logits + factor.W[profiler.buckets(test, node)]
        )
    deep_test = _nll_top1(_softmax(deep_test_logits), test_targets)

    registry = []
    for node in library.nodes():
        registry.append({
            "feature_key": node.key,
            "feature_id": node.feature_id,
            "kind": node.kind,
            "status": node.status,
            "bucket_count": profiler.bucket_count(node),
            "expression": feature_expression(library, node),
            "reuse_count": node.metadata.get("reuse_count"),
            "composition_depth": node.metadata.get("composition_depth"),
            "evidence": {
                "evaluations": node.evidence.evaluations,
                "rejections": node.evidence.rejections,
                "mean_gain": node.evidence.mean_gain,
                "mean_relative_gain": node.evidence.mean_relative_gain,
                "mean_size_penalty": node.evidence.mean_size_penalty,
                "mean_adjusted_gain": node.evidence.mean_adjusted_gain,
                "mean_adjusted_relative_gain": (
                    node.evidence.mean_adjusted_relative_gain
                ),
            },
            "rejection_reasons": node.metadata.get("rejection_reasons", []),
        })

    return {
        "name": name,
        "text_preview": text[:48],
        "token_count": len(text),
        "vocab": vocab,
        "selected_primitive_ids": [
            p.feature_id for p in primitive_proposals if p.selected
        ],
        "primitive_rows": primitive_rows,
        "promoted_primitive_ids": [
            p.feature_id for p in primitive_proposals
            if p.selected and p.status == "active"
        ],
        "composition_rounds": composition_rounds_rows,
        "composition_decisions": engine.composition_decisions,
        "active_registry": [
            node for node in registry if node["status"] == "active"
        ],
        "registry": registry,
        "accepted_ids": accepted_ids,
        "frozen_test": {"base": base_test, "deep_features": deep_test},
    }


def run_curriculum(**kwargs):
    results = []
    for level in build_curriculum():
        results.append(run_level(
            level["name"], level["text"], **kwargs,
        ))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-offset", type=int, default=24)
    parser.add_argument("--max-primitive-proposals", type=int, default=4)
    parser.add_argument("--max-compositions", type=int, default=3)
    parser.add_argument("--max-bucket-count", type=int, default=128)
    parser.add_argument("--composition-rounds", type=int, default=3)
    parser.add_argument("--factor-epochs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    results = run_curriculum(
        max_offset=args.max_offset,
        max_primitive_proposals=args.max_primitive_proposals,
        max_compositions=args.max_compositions,
        max_bucket_count=args.max_bucket_count,
        composition_rounds=args.composition_rounds,
        factor_epochs=args.factor_epochs,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
