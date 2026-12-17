"""Greedy self-supervised growth of deep context features.

Candidate feature nodes are registered in ``ContextFeatureLibrary`` and
evaluated one by one.  For each candidate a sparse feature-factor head is
trained on the training stream to add a categorical logit residual; it is
promoted to active only when independent validation NLL improves.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    ContextFeatureConfig,
    ContextFeatureLibrary,
    ContextFeatureNode,
    ContextualSymbolConfig,
    ContextualSymbolModel,
    FeatureFactorConfig,
    FeatureProfiler,
    SparseFeatureFactorHead,
    VerifiedMemoryConfig,
    build_symbol_world,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)

_FORMAT_CHARS = set("问答：\n")
_PUNCT = set("，。！？；：、,.!?;:\"'“”‘’()（）《》[]{}")


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(np.clip(shifted, -30.0, 0.0))
    return (exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)).astype(
        np.float32,
    )


def true_probs(probs, targets):
    valid = targets > 0
    values = np.ones(len(targets), dtype=np.float64)
    rows = np.nonzero(valid)[0]
    values[rows] = np.asarray(probs, dtype=np.float64)[
        rows, targets[rows]
    ]
    return values, valid


def nll_true(values, valid):
    if not np.any(valid):
        return float("inf")
    return float(-np.mean(np.log(np.maximum(values[valid], 1e-12))))


def tune_weight(base_true, other_true, valid):
    best_weight = 0.0
    best_nll = nll_true(base_true, valid)
    for step in range(1, 21):
        weight = step * 0.05
        score = nll_true(
            (1.0 - weight) * base_true + weight * other_true, valid,
        )
        if score < best_nll:
            best_weight = weight
            best_nll = score
    return best_weight, best_nll


def metrics(probs, targets):
    valid = targets > 0
    if not np.any(valid):
        return {"tokens": 0, "nll": float("nan"), "top1": 0.0}
    p = np.asarray(probs[valid], dtype=np.float64)
    t = targets[valid]
    rows = np.arange(len(t))
    nll = float(-np.mean(np.log(np.maximum(p[rows, t], 1e-12))))
    top1 = float(np.mean(p.argmax(axis=1) == t))
    return {"tokens": int(len(t)), "nll": nll, "top1": top1}


def roles_for_rows(rows):
    roles = []
    for question, answer in rows:
        text = format_pair(question, answer)
        answer_start = text.find("答：") + 2
        for index, char in enumerate(text):
            if char in _FORMAT_CHARS:
                roles.append("format")
            elif char in _PUNCT:
                roles.append("punct")
            elif index >= answer_start:
                roles.append("answer_content")
            else:
                roles.append("question_content")
    return np.asarray(roles)


def role_mutual_information(buckets, roles):
    buckets = np.asarray(buckets)
    roles = np.asarray(roles)
    total = len(buckets)
    if total == 0:
        return 0.0
    role_counts = Counter(roles.tolist())
    entropy_role = -sum(
        (count / total) * np.log(count / total)
        for count in role_counts.values()
    )
    if entropy_role <= 1e-12:
        return 0.0
    joint = Counter(zip(buckets.tolist(), roles.tolist()))
    bucket_totals = Counter(buckets.tolist())
    conditional = 0.0
    for (bucket, role), count in joint.items():
        conditional -= (count / total) * np.log(
            count / max(bucket_totals[bucket], 1)
        )
    return float(max(0.0, (entropy_role - conditional) / entropy_role))


def role_metrics(probs, targets, roles):
    role_targets = roles[1:1 + len(probs)]
    valid = targets > 0
    result = {}
    for role in sorted(set(role_targets.tolist())):
        mask = valid & (role_targets == role)
        if not np.any(mask):
            continue
        p = np.asarray(probs[mask], dtype=np.float64)
        t = targets[mask]
        rows = np.arange(len(t))
        result[role] = {
            "tokens": int(len(t)),
            "nll": float(-np.mean(np.log(np.maximum(
                p[rows, t], 1e-12,
            )))),
            "top1": float(np.mean(p.argmax(axis=1) == t)),
        }
    return result


def run(
    data: Path,
    *,
    train_pairs: int = 1600,
    val_pairs: int = 300,
    test_pairs: int = 300,
    seed: int = 7,
    vocab_size: int = 512,
    hidden: int = 128,
    epochs: int = 2,
    batch_size: int = 256,
    factor_epochs: int = 2,
    factor_batch: int = 512,
    promotion_gain: float = 1e-4,
    promotion_relative_gain: float = 1e-4,
    validation_folds: int = 2,
    max_role_proxy_mi: float = 0.25,
    log_every: int = 2000,
):
    if type(validation_folds) is not int or validation_folds < 1:
        raise ValueError("validation_folds must be a positive integer")
    pairs, bad = load_pairs(data)
    rng = random.Random(seed)
    total = min(train_pairs + val_pairs + test_pairs, len(pairs))
    indices = rng.sample(range(len(pairs)), total)
    train_rows = [pairs[i] for i in indices[:train_pairs]]
    val_rows = [pairs[i] for i in indices[train_pairs:train_pairs + val_pairs]]
    test_rows = [pairs[i] for i in indices[train_pairs + val_pairs:total]]
    train_chars = []
    for question, answer in train_rows:
        train_chars.extend(format_pair(question, answer))
    counts = Counter(train_chars)
    vocab = ["<UNK>"] + [
        token for token, _ in counts.most_common(vocab_size - 1)
    ]
    ids = {token: index for index, token in enumerate(vocab)}

    def encode_rows(rows):
        chars = []
        for question, answer in rows:
            chars.extend(format_pair(question, answer))
        return np.asarray(
            [ids.get(char, 0) for char in chars], dtype=np.int32,
        )

    train = np.asarray(
        [ids.get(char, 0) for char in train_chars], dtype=np.int32,
    )
    val = encode_rows(val_rows)
    test = encode_rows(test_rows)
    model = build_symbol_world(
        vocab, hidden_dim=hidden, batch_size=batch_size,
        seed=seed, propagation="conditional",
    )
    wrapper = ContextualSymbolModel(
        model,
        ContextualSymbolConfig(
            context=ContextFeatureConfig(
                orders=(1, 2, 3, 4, 6), alpha=0.2,
                structural_weight=0.4,
            ),
            memory=VerifiedMemoryConfig(
                k=16, temperature=0.1, stride=8,
                similarity_threshold=0.5, confidence_threshold=0.0,
                weight=0.1,
            ),
            context_weight=0.3,
        ),
    )
    started = time.time()
    wrapper.fit_stream(
        train, epochs=epochs, stream_chunks=32, window_steps=128,
        log_every=log_every,
    )
    train_seconds = time.time() - started

    # Base logits and shallow context mixture baseline.
    train_logits, _ = wrapper.sequence_logits_hidden(train)
    base_val_logits, _ = wrapper.sequence_logits_hidden(val)
    base_test_logits, _ = wrapper.sequence_logits_hidden(test)
    train_targets = train[1:1 + len(train_logits)]
    val_targets = val[1:1 + len(base_val_logits)]
    test_targets = test[1:1 + len(base_test_logits)]

    # Tune shallow context weights on validation.
    base_val_probs = softmax(base_val_logits)
    suffix_val, structural_val = (
        wrapper.context_features.separate_probabilities(val)
    )
    base_true_val, val_valid = true_probs(base_val_probs, val_targets)
    suffix_true, _ = true_probs(suffix_val, val_targets)
    structural_true, _ = true_probs(structural_val, val_targets)
    w_struct, _ = tune_weight(suffix_true, structural_true, val_valid)
    shallow_val_probs = (
        (1.0 - w_struct) * suffix_val
        + w_struct * structural_val
    ).astype(np.float32)
    shallow_true_val, _ = true_probs(shallow_val_probs, val_targets)
    w_context, _ = tune_weight(
        base_true_val, shallow_true_val, val_valid,
    )
    wrapper.context_features.config = ContextFeatureConfig(
        orders=(1, 2, 3, 4, 6), alpha=0.2, structural_weight=w_struct,
    )
    wrapper.context_features.suffix.config = wrapper.context_features.config
    wrapper.context_features.structural.config = wrapper.context_features.config

    # Greedy candidate feature growth.
    def add_bucketed_inplace(target, table, buckets, chunk=8192):
        for start in range(0, len(target), chunk):
            stop = min(start + chunk, len(target))
            target[start:stop] += table[buckets[start:stop]]

    valid_positions = np.nonzero(val_valid)[0]
    folds = [
        fold for fold in np.array_split(valid_positions, validation_folds)
        if len(fold)
    ]
    library = ContextFeatureLibrary(
        max_nodes=32, promotion_gain=promotion_gain,
        promotion_relative_gain=promotion_relative_gain,
        min_validations=len(folds),
    )
    candidates = [
        ContextFeatureNode(
            "deep_offset_8", "symbol_offset", {"offset": 8}, level=2,
        ),
        ContextFeatureNode(
            "deep_offset_16", "symbol_offset", {"offset": 16}, level=2,
        ),
        ContextFeatureNode(
            "deep_offset_32", "symbol_offset", {"offset": 32}, level=2,
        ),
        ContextFeatureNode(
            "segment_start", "segment_start", {}, level=2,
        ),
        ContextFeatureNode(
            "segment_length", "segment_length", {"buckets": (4, 8, 16, 32)},
            level=2,
        ),
        ContextFeatureNode(
            "symbol_recency", "symbol_recency",
            {"max_distance": 64, "buckets": (1, 2, 4, 8, 16, 32)},
            level=2,
        ),
        ContextFeatureNode(
            "window_diversity_32", "window_diversity",
            {
                "window": 32,
                "buckets": (2, 4, 8, 12, 16, 24, 32),
            },
            level=2,
        ),
        ContextFeatureNode(
            "segment_dominant", "segment_dominant", {}, level=2,
        ),
        ContextFeatureNode(
            "suffix_recency_2", "suffix_recency",
            {
                "order": 2, "max_distance": 128,
                "buckets": (1, 2, 4, 8, 16, 32, 64),
            },
            level=3,
        ),
        ContextFeatureNode(
            "compose_length_recency", "pair_compose",
            {
                "left": {"feature_id": "segment_length", "version": 1},
                "right": {"feature_id": "symbol_recency", "version": 1},
            },
            level=3,
        ),
    ]
    for node in candidates:
        library.register(node)
    profiler = FeatureProfiler(library, vocab)

    train_roles = roles_for_rows(train_rows)[1:1 + len(train_logits)]
    current_train_logits = train_logits
    current_val_logits = base_val_logits
    current_val_probs = base_val_probs
    current_val_nll = nll_true(base_true_val, val_valid)
    accepted = []
    accepted_factors = {}
    candidate_rows = []
    for node in candidates:
        buckets_train = profiler.buckets(train, node)
        buckets_val = profiler.buckets(val, node)
        bucket_audit = profiler.audit(train, node)
        role_mi = role_mutual_information(buckets_train, train_roles)
        content_audit = {
            "unique_buckets": bucket_audit.unique_buckets,
            "top_bucket": bucket_audit.top_bucket,
            "top_bucket_share": bucket_audit.top_bucket_share,
            "normalized_entropy": bucket_audit.normalized_entropy,
            "role_mutual_information": role_mi,
        }
        if role_mi > max_role_proxy_mi:
            library.record_rejection(node.feature_id, "role_proxy")
            candidate_rows.append({
                "feature_id": node.feature_id,
                "kind": node.kind,
                "params": dict(node.params),
                "status": node.status,
                "rejection_reason": "role_proxy",
                "bucket_audit": content_audit,
                "evidence_rejections": node.evidence.rejections,
            })
            continue
        bucket_count = profiler.bucket_count(node)
        factor = SparseFeatureFactorHead(
            len(vocab), bucket_count,
            FeatureFactorConfig(
                lr=0.01, weight_decay=1e-4, epochs=factor_epochs,
                batch_size=factor_batch, seed=seed,
            ),
        )
        factor.fit(current_train_logits, buckets_train, train_targets)
        candidate_val_logits = (
            current_val_logits + factor.W[buckets_val]
        )
        candidate_val_probs = softmax(candidate_val_logits)
        candidate_true, _ = true_probs(
            candidate_val_probs, val_targets,
        )
        candidate_val_nll = nll_true(candidate_true, val_valid)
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
        overall_gain = current_val_nll - candidate_val_nll
        row = {
            "feature_id": node.feature_id,
            "kind": node.kind,
            "params": dict(node.params),
            "status": node.status,
            "validation_nll_before": current_val_nll,
            "validation_nll_after": candidate_val_nll,
            "validation_gain": node.evidence.mean_gain,
            "validation_fold_gains": fold_gains,
            "validation_gain_overall": overall_gain,
            "validation_relative_gain": node.evidence.mean_relative_gain,
            "evidence_evaluations": node.evidence.evaluations,
            "evidence_rejections": node.evidence.rejections,
            "evidence_mean_gain": node.evidence.mean_gain,
            "bucket_audit": content_audit,
            "head_last_loss": factor.last_loss,
        }
        candidate_rows.append(row)
        if node.status == "active":
            accepted.append(row)
            accepted_factors[node.key] = factor
            add_bucketed_inplace(
                current_train_logits, factor.W, buckets_train,
            )
            current_val_logits = candidate_val_logits
            current_val_probs = candidate_val_probs
            current_val_nll = candidate_val_nll

    # Evaluate frozen test.
    base_test_probs = softmax(base_test_logits)
    suffix_test, structural_test = (
        wrapper.context_features.separate_probabilities(test)
    )
    shallow_test_probs = (
        (1.0 - w_struct) * suffix_test
        + w_struct * structural_test
    ).astype(np.float32)
    shallow_mix_test = (
        (1.0 - w_context) * base_test_probs
        + w_context * shallow_test_probs
    ).astype(np.float32)
    deep_val_probs = softmax(current_val_logits)
    deep_true_val, _ = true_probs(deep_val_probs, val_targets)
    w_deep_context, _ = tune_weight(
        deep_true_val, shallow_true_val, val_valid,
    )
    deep_test_logits = base_test_logits.copy()
    for node in library.active_nodes():
        factor = accepted_factors[node.key]
        buckets_test = profiler.buckets(test, node)
        add_bucketed_inplace(deep_test_logits, factor.W, buckets_test)
    deep_test_probs = softmax(deep_test_logits)
    deep_shallow_mix = (
        (1.0 - w_deep_context) * deep_test_probs
        + w_deep_context * shallow_test_probs
    ).astype(np.float32)

    roles = roles_for_rows(test_rows)
    evaluation = {
        "baseline": metrics(base_test_probs, test_targets),
        "shallow_context": metrics(shallow_mix_test, test_targets),
        "deep_features": metrics(deep_test_probs, test_targets),
        "deep_plus_shallow_context": metrics(
            deep_shallow_mix, test_targets,
        ),
    }
    breakdown = {
        "baseline": role_metrics(
            base_test_probs, test_targets, roles,
        ),
        "shallow_context": role_metrics(
            shallow_mix_test, test_targets, roles,
        ),
        "deep_features": role_metrics(
            deep_test_probs, test_targets, roles,
        ),
        "deep_plus_shallow_context": role_metrics(
            deep_shallow_mix, test_targets, roles,
        ),
    }
    return {
        "data": str(data),
        "pairs_train": len(train_rows),
        "pairs_val": len(val_rows),
        "pairs_test": len(test_rows),
        "bad_rows": bad,
        "vocab": len(vocab),
        "hidden": hidden,
        "epochs": epochs,
        "train_seconds": round(train_seconds, 2),
        "factor_epochs": factor_epochs,
        "promotion_gain": promotion_gain,
        "promotion_relative_gain": promotion_relative_gain,
        "max_role_proxy_mi": max_role_proxy_mi,
        "validation_folds": len(folds),
        "shallow_tuning": {
            "w_struct": w_struct,
            "w_context": w_context,
        },
        "deep_tuning": {"w_deep_context": w_deep_context},
        "candidates": candidate_rows,
        "accepted": [row["feature_id"] for row in accepted],
        "library_statuses": {
            node.feature_id: node.status for node in library.nodes()
        },
        "evaluation": evaluation,
        "role_breakdown": breakdown,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=1600)
    parser.add_argument("--val-pairs", type=int, default=300)
    parser.add_argument("--test-pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--factor-epochs", type=int, default=2)
    parser.add_argument("--factor-batch", type=int, default=512)
    parser.add_argument("--promotion-gain", type=float, default=1e-4)
    parser.add_argument(
        "--promotion-relative-gain", type=float, default=1e-4,
    )
    parser.add_argument("--validation-folds", type=int, default=2)
    parser.add_argument("--max-role-proxy-mi", type=float, default=0.25)
    parser.add_argument("--log-every", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs,
        val_pairs=args.val_pairs, test_pairs=args.test_pairs,
        seed=args.seed, vocab_size=args.vocab, hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size,
        factor_epochs=args.factor_epochs, factor_batch=args.factor_batch,
        promotion_gain=args.promotion_gain,
        promotion_relative_gain=args.promotion_relative_gain,
        validation_folds=args.validation_folds,
        max_role_proxy_mi=args.max_role_proxy_mi,
        log_every=args.log_every,
    )
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
