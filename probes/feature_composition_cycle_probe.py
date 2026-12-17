"""Controlled self-supervised diagnostic of the full feature proposal cycle.

Code supplies only raw operators.  The system scans them on a synthetic
order-3 Markov token stream, proposes and validates primitive features, then
repeatedly composes active features, validates each composition on held-out
folds, records provenance, reuses promoted compositions as parents, and
re-composes deeper features until no new composition candidate remains.

The stream has engineered main effects, a pair interaction, and a triple
interaction over the three preceding tokens.  This is a mechanism diagnostic:
it makes the system's proposal/validation/reuse/re-composition lifecycle
observable; it is not a claim about semantic feature discovery on real text.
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


def _nll_true(probs, targets, valid=None):
    if valid is None:
        valid = np.ones(len(targets), dtype=bool)
    chosen = probs[np.nonzero(valid)[0], targets[valid]]
    return float(-np.mean(np.log(np.maximum(chosen, 1e-12))))


def _top1(probs, targets, valid=None):
    if valid is None:
        valid = np.ones(len(targets), dtype=bool)
    predicted = probs.argmax(axis=1)
    return float(np.mean(predicted[valid] == targets[valid]))


def markov_next_probabilities(a, b, c):
    """Return next-token distribution over tokens 1..3 for state (a, b, c)."""
    logits = np.zeros(3, dtype=np.float64)
    main_weight = 0.3
    pair_weight = 0.6
    triple_weight = 2.5
    pair_token = (a + b) % 3
    triple_token = (a + 2 * b + 2 * c) % 3
    for previous in (a, b, c):
        logits[(previous - 1) % 3] += main_weight
    logits[pair_token] += pair_weight
    logits[triple_token] += triple_weight
    logits -= logits.max()
    exp = np.exp(logits)
    return exp / exp.sum()


def generate_stream(length: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    tokens = np.zeros(length, dtype=np.int32)
    # Warm up with three random content tokens 1..3.
    for index in range(3):
        tokens[index] = int(rng.integers(1, 4))
    for position in range(3, length):
        a, b, c = (
            int(tokens[position - 1]),
            int(tokens[position - 2]),
            int(tokens[position - 3]),
        )
        probs = markov_next_probabilities(a, b, c)
        sample = int(rng.choice(3, p=probs))
        tokens[position] = sample + 1
    return tokens


def content_samples(stream, node, vocab, profiler, limit=3):
    buckets = profiler.buckets(stream, node)
    tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
    n = len(buckets)
    if n == 0:
        return []
    chosen = []
    seen = set()
    step = max(1, n // 64)
    for position in range(0, n, step):
        bucket = int(buckets[position])
        if bucket in seen:
            continue
        seen.add(bucket)
        chosen.append((position, bucket))
        if len(chosen) >= limit:
            break
    rows = []
    for position, bucket in chosen:
        start = max(0, position - 5)
        context = "".join(
            vocab[int(token)]
            for token in tokens[start:position + 1]
        )
        target_id = (
            int(tokens[position + 1])
            if position + 1 < len(tokens) else None
        )
        target = vocab[target_id] if target_id is not None else None
        rows.append({
            "position": int(position),
            "bucket": bucket,
            "context": context,
            "next_token": target,
        })
    return rows


def library_registry(library, profiler):
    rows = []
    for node in library.nodes():
        evidence = node.evidence
        rows.append({
            "feature_key": node.key,
            "feature_id": node.feature_id,
            "version": node.version,
            "kind": node.kind,
            "level": node.level,
            "status": node.status,
            "bucket_count": profiler.bucket_count(node),
            "expression": feature_expression(library, node),
            "params": dict(node.params),
            "evidence": {
                "proposals": evidence.proposals,
                "evaluations": evidence.evaluations,
                "rejections": evidence.rejections,
                "mean_gain": evidence.mean_gain,
                "mean_relative_gain": evidence.mean_relative_gain,
                "mean_size_penalty": evidence.mean_size_penalty,
                "mean_adjusted_gain": evidence.mean_adjusted_gain,
                "mean_adjusted_relative_gain": (
                    evidence.mean_adjusted_relative_gain
                ),
                "validated_tokens": evidence.validated_tokens,
            },
            "metadata": dict(node.metadata),
        })
    return rows


def run(
    *,
    seed: int = 7,
    train_length: int = 24000,
    discovery_length: int = 8000,
    val_length: int = 8000,
    test_length: int = 8000,
    hidden: int = 64,
    epochs: int = 4,
    batch_size: int = 512,
    factor_epochs: int = 4,
    factor_batch: int = 512,
    promotion_gain: float = 1e-4,
    promotion_relative_gain: float = 1e-4,
    validation_folds: int = 2,
    max_offset: int = 4,
    max_primitive_proposals: int = 5,
    max_compositions: int = 8,
    max_bucket_count: int = 512,
    composition_mode: str = "folded",
    composition_rounds: int = 5,
):
    del hidden, epochs, batch_size
    vocab = ["<UNK>", "1", "2", "3"]
    total = train_length + discovery_length + val_length + test_length
    stream = generate_stream(total, seed=seed)
    train = stream[:train_length]
    discovery = stream[train_length:train_length + discovery_length]
    val = stream[
        train_length + discovery_length:
        train_length + discovery_length + val_length
    ]
    test = stream[train_length + discovery_length + val_length:]
    train_logits = np.zeros((len(train) - 1, len(vocab)), dtype=np.float32)
    val_logits = np.zeros((len(val) - 1, len(vocab)), dtype=np.float32)
    test_logits = np.zeros((len(test) - 1, len(vocab)), dtype=np.float32)
    train_targets = train[1:]
    val_targets = val[1:]
    test_targets = test[1:]

    library = ContextFeatureLibrary(
        max_nodes=128,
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
            windows=(8, 16),
            max_compositions=max_compositions,
            max_bucket_count=max_bucket_count,
            composition_mode=composition_mode,
            max_composition_rounds=composition_rounds,
        ),
    )

    current_train_logits = train_logits.copy()
    current_val_logits = val_logits.copy()
    current_val_probs = _softmax(current_val_logits)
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
        node = proposal.node
        if node is not None:
            record["content_samples"] = content_samples(
                train, node, vocab, profiler,
            )
        return record

    def evaluate_proposal(proposal):
        nonlocal current_train_logits, current_val_logits
        nonlocal current_val_probs
        node = proposal.node
        buckets_train = profiler.buckets(train, node)
        buckets_val = profiler.buckets(val, node)
        audit = profiler.audit(train, node)
        factor = SparseFeatureFactorHead(
            len(vocab), profiler.bucket_count(node),
            FeatureFactorConfig(
                lr=0.05, weight_decay=1e-4, epochs=factor_epochs,
                batch_size=factor_batch, seed=seed,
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
            continue
        primitive_rows.append(evaluate_proposal(proposal))

    primitive_stage = {
        "selected": [
            proposal.feature_id for proposal in primitive_proposals
            if proposal.selected
        ],
        "promoted_active": [
            proposal.feature_id for proposal in primitive_proposals
            if proposal.selected and proposal.status == "active"
        ],
        "rejected": [
            {
                "feature_id": proposal.feature_id,
                "status": proposal.status,
                "rejection_reason": proposal.rejection_reason,
                "validation_gains": list(proposal.validation_gains),
            }
            for proposal in primitive_proposals
            if proposal.selected and proposal.status != "active"
        ],
        "not_selected": [
            proposal.feature_id for proposal in primitive_proposals
            if not proposal.selected
        ],
    }

    def validate_composition(proposal, round_index):
        del round_index
        return evaluate_proposal(proposal)

    round_history = engine.run_composition_rounds(
        train, discovery, validate_composition,
        max_rounds=composition_rounds,
    )
    composition_round_rows = []
    for round_record in round_history:
        records_by_key = {}
        for item in round_record["assessed"]:
            if item["record"] is not None:
                records_by_key[item["feature_key"]] = item["record"]
        proposal_rows = []
        for summary in round_record["proposal_summaries"]:
            key = f"{summary['feature_id']}@{summary['version']}"
            proposal_rows.append(records_by_key.get(key, summary))
        composition_round_rows.append({
            "round": round_record["round"],
            "active_before": round_record["active_before"],
            "decisions": round_record["decisions"],
            "proposals": proposal_rows,
            "assessed": [
                {
                    "feature_key": item["feature_key"],
                    "status": item["status"],
                    "rejection_reason": item["rejection_reason"],
                }
                for item in round_record["assessed"]
            ],
            "active_after": round_record["active_after"],
            "promoted": round_record["promoted"],
            "stopped_reason": round_record["stopped_reason"],
        })

    def snapshot(stream_tokens, logits):
        probs = _softmax(logits)
        targets = stream_tokens[1:]
        valid = (targets > 0) & (targets < len(vocab))
        return {
            "tokens": int(np.sum(valid)),
            "nll": _nll_true(probs, targets, valid),
            "top1": _top1(probs, targets, valid),
        }

    base_test = snapshot(test, test_logits)
    deep_test_logits = test_logits.copy()
    for node in library.active_nodes():
        factor = accepted_factors.get(node.key)
        if factor is None:
            continue
        buckets = profiler.buckets(test, node)
        deep_test_logits = deep_test_logits + factor.W[buckets]
    deep_test = snapshot(test, deep_test_logits)

    return {
        "seed": seed,
        "stream": {
            "train": int(len(train)),
            "discovery": int(len(discovery)),
            "val": int(len(val)),
            "test": int(len(test)),
        },
        "config": {
            "max_offset": max_offset,
            "max_primitive_proposals": max_primitive_proposals,
            "max_compositions": max_compositions,
            "max_bucket_count": max_bucket_count,
            "composition_mode": composition_mode,
            "composition_rounds": composition_rounds,
            "validation_folds": len(folds),
            "promotion_gain": promotion_gain,
            "promotion_relative_gain": promotion_relative_gain,
            "factor_epochs": factor_epochs,
            "factor_batch": factor_batch,
        },
        "primitive_scan": {
            "selected": primitive_stage["selected"],
            "promoted_active": primitive_stage["promoted_active"],
            "rejected": primitive_stage["rejected"],
            "not_selected": primitive_stage["not_selected"],
        },
        "primitive_proposals": primitive_rows,
        "composition_rounds": composition_round_rows,
        "composition_decisions": engine.composition_decisions,
        "accepted_ids": accepted_ids,
        "library_registry": library_registry(library, profiler),
        "frozen_test": {"base": base_test, "deep_features": deep_test},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-length", type=int, default=24000)
    parser.add_argument("--discovery-length", type=int, default=8000)
    parser.add_argument("--val-length", type=int, default=8000)
    parser.add_argument("--test-length", type=int, default=8000)
    parser.add_argument("--factor-epochs", type=int, default=4)
    parser.add_argument("--factor-batch", type=int, default=512)
    parser.add_argument("--promotion-gain", type=float, default=1e-4)
    parser.add_argument(
        "--promotion-relative-gain", type=float, default=1e-4,
    )
    parser.add_argument("--validation-folds", type=int, default=2)
    parser.add_argument("--max-offset", type=int, default=4)
    parser.add_argument("--max-primitive-proposals", type=int, default=5)
    parser.add_argument("--max-compositions", type=int, default=8)
    parser.add_argument("--max-bucket-count", type=int, default=512)
    parser.add_argument(
        "--composition-mode", choices=("product", "folded"),
        default="folded",
    )
    parser.add_argument("--composition-rounds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        seed=args.seed,
        train_length=args.train_length,
        discovery_length=args.discovery_length,
        val_length=args.val_length,
        test_length=args.test_length,
        factor_epochs=args.factor_epochs,
        factor_batch=args.factor_batch,
        promotion_gain=args.promotion_gain,
        promotion_relative_gain=args.promotion_relative_gain,
        validation_folds=args.validation_folds,
        max_offset=args.max_offset,
        max_primitive_proposals=args.max_primitive_proposals,
        max_compositions=args.max_compositions,
        max_bucket_count=args.max_bucket_count,
        composition_mode=args.composition_mode,
        composition_rounds=args.composition_rounds,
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
