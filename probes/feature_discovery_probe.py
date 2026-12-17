"""Diagnostic of the system's own feature discovery, composition, proposal
and validation workflow.

This probe does not hand-list final feature candidates.  ``FeatureProposalEngine``
scans generic raw operators, ranks proposals by validation bucket likelihood
gain, registers selected nodes, then repeatedly composes active features
(including promoted compositions), validates them, records reuse provenance
and re-composes until no new candidate is available.  Each proposal record
reports its operator, trigger, parents, expression, discovery score/rank,
content audit, fold gains and final status.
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
    ContextualSymbolConfig,
    ContextualSymbolModel,
    FeatureCompositionTransition,
    FeatureContentGate,
    FeatureFactorConfig,
    FeatureProposalConfig,
    FeatureProposalEngine,
    FeatureProfiler,
    FeatureRejectionTransition,
    FeatureScanTransition,
    FeatureValidationTransition,
    SparseFeatureFactorHead,
    TransitionKernel,
    TransitionSession,
    TransitionState,
    VerifiedMemoryConfig,
    build_symbol_world,
)
from probes.deep_feature_growth_probe import (  # noqa: E402
    metrics,
    nll_true,
    role_metrics,
    role_mutual_information,
    roles_for_rows,
    softmax,
    true_probs,
    tune_weight,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)


def add_bucketed_inplace(target, table, buckets, chunk=8192):
    for start in range(0, len(target), chunk):
        stop = min(start + chunk, len(target))
        target[start:stop] += table[buckets[start:stop]]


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
    if len(chosen) < limit:
        for position in range(n):
            bucket = int(buckets[position])
            if bucket in seen:
                continue
            seen.add(bucket)
            chosen.append((position, bucket))
            if len(chosen) >= limit:
                break
    rows = []
    for position, bucket in chosen:
        start = max(0, position - 12)
        context = "".join(
            vocab[int(token)]
            if 0 <= int(token) < len(vocab) else "<UNK>"
            for token in tokens[start:position + 1]
        )
        target_id = (
            int(tokens[position + 1])
            if position + 1 < len(tokens) else None
        )
        target = (
            vocab[target_id]
            if target_id is not None and 0 <= target_id < len(vocab)
            else None
        )
        rows.append({
            "position": int(position),
            "bucket": int(bucket),
            "context": context,
            "next_token": target,
        })
    return rows


def scan_summary(proposals):
    operators = {}
    selected = []
    not_selected = []
    skipped = []
    for proposal in proposals:
        row = operators.setdefault(proposal.operator, {
            "candidates": 0,
            "positive_scores": 0,
            "selected": 0,
            "best_feature": None,
            "best_score": None,
            "score_sum": 0.0,
        })
        row["candidates"] += 1
        row["score_sum"] += float(proposal.discovery_score)
        if proposal.discovery_score > 0.0:
            row["positive_scores"] += 1
        if (
            row["best_score"] is None
            or proposal.discovery_score > row["best_score"]
        ):
            row["best_score"] = float(proposal.discovery_score)
            row["best_feature"] = proposal.feature_id
        if proposal.selected:
            row["selected"] += 1
            selected.append(proposal.feature_id)
        elif proposal.status == "skipped":
            skipped.append({
                "feature_id": proposal.feature_id,
                "parents": [list(item) for item in proposal.parents],
                "bucket_count": proposal.bucket_count,
                "rejection_reason": proposal.rejection_reason,
            })
        else:
            not_selected.append(proposal.feature_id)
    return {
        "total_candidates": len(proposals),
        "operators": operators,
        "selected": selected,
        "not_selected": not_selected,
        "skipped": skipped,
    }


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
                "size_penalty_last": evidence.size_penalty_last,
                "adjusted_gain_last": evidence.adjusted_gain_last,
                "validation_gain_sum": evidence.validation_gain_sum,
                "validated_tokens": evidence.validated_tokens,
            },
            "metadata": dict(node.metadata),
        })
    return rows


def run(
    data: Path,
    *,
    train_pairs: int = 1600,
    discovery_pairs: int = 200,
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
    min_normalized_entropy: float = 0.25,
    max_top_bucket_share: float = 0.8,
    max_offset: int = 32,
    max_primitive_proposals: int = 6,
    max_compositions: int = 2,
    max_bucket_count: int = 1024,
    composition_mode: str = "folded",
    composition_rounds: int = 3,
    log_every: int = 2000,
):
    pairs, bad = load_pairs(data)
    rng = random.Random(seed)
    total = min(
        train_pairs + discovery_pairs + val_pairs + test_pairs,
        len(pairs),
    )
    indices = rng.sample(range(len(pairs)), total)
    train_rows = [pairs[i] for i in indices[:train_pairs]]
    discovery_end = train_pairs + discovery_pairs
    discovery_rows = [
        pairs[i] for i in indices[train_pairs:discovery_end]
    ]
    val_end = discovery_end + val_pairs
    val_rows = [pairs[i] for i in indices[discovery_end:val_end]]
    test_rows = [pairs[i] for i in indices[val_end:total]]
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
    discovery = encode_rows(discovery_rows)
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

    train_logits, _ = wrapper.sequence_logits_hidden(train)
    base_val_logits, _ = wrapper.sequence_logits_hidden(val)
    base_test_logits, _ = wrapper.sequence_logits_hidden(test)
    train_targets = train[1:1 + len(train_logits)]
    val_targets = val[1:1 + len(base_val_logits)]
    test_targets = test[1:1 + len(base_test_logits)]

    base_val_probs = softmax(base_val_logits)
    suffix_val, structural_val = (
        wrapper.context_features.separate_probabilities(val)
    )
    base_true_val, val_valid = true_probs(base_val_probs, val_targets)
    suffix_true, _ = true_probs(suffix_val, val_targets)
    structural_true, _ = true_probs(structural_val, val_targets)
    w_struct, _ = tune_weight(suffix_true, structural_true, val_valid)
    shallow_val_probs = (
        (1.0 - w_struct) * suffix_val + w_struct * structural_val
    ).astype(np.float32)
    shallow_true_val, _ = true_probs(shallow_val_probs, val_targets)
    w_context, _ = tune_weight(
        base_true_val, shallow_true_val, val_valid,
    )

    train_roles = roles_for_rows(train_rows)[1:1 + len(train_logits)]
    valid_positions = np.nonzero(val_valid)[0]
    folds = [
        fold for fold in np.array_split(valid_positions, validation_folds)
        if len(fold)
    ]
    library = ContextFeatureLibrary(
        max_nodes=64, promotion_gain=promotion_gain,
        promotion_relative_gain=promotion_relative_gain,
        min_validations=len(folds),
    )
    profiler = FeatureProfiler(library, vocab, boundary_ids=[i for i, v in enumerate(vocab) if v == "\n"])
    engine = FeatureProposalEngine(
        library, profiler,
        config=FeatureProposalConfig(
            max_offset=max_offset,
            max_primitive_proposals=max_primitive_proposals,
            max_compositions=max_compositions,
            max_bucket_count=max_bucket_count,
            composition_mode=composition_mode,
            max_composition_rounds=composition_rounds,
        ),
    )

    current_train_logits = train_logits
    current_val_logits = base_val_logits
    current_val_probs = base_val_probs
    current_val_nll = nll_true(base_true_val, val_valid)
    accepted_factors = {}
    accepted_ids = []
    content_gate = FeatureContentGate(
        max_role_mi=max_role_proxy_mi,
        min_normalized_entropy=min_normalized_entropy,
        max_top_bucket_share=max_top_bucket_share,
    )
    transition_kernel = TransitionKernel(max_episodes=4096)
    transition_session = TransitionSession(kernel=transition_kernel)
    scan_transition = transition_kernel.register(
        FeatureScanTransition(engine)
    )
    validation_transition = transition_kernel.register(
        FeatureValidationTransition()
    )
    rejection_transition = transition_kernel.register(
        FeatureRejectionTransition()
    )
    composition_transition = transition_kernel.register(
        FeatureCompositionTransition(engine)
    )

    def proposal_record(proposal, audit, role_mi):
        record = proposal.summary()
        record["bucket_audit"] = {
            "unique_buckets": audit.unique_buckets,
            "top_bucket": audit.top_bucket,
            "top_bucket_share": audit.top_bucket_share,
            "normalized_entropy": audit.normalized_entropy,
            "role_mutual_information": role_mi,
        }
        record["evidence_rejections"] = (
            proposal.node.evidence.rejections
            if proposal.node is not None else 0
        )
        if proposal.node is not None:
            record["content_samples"] = content_samples(
                train, proposal.node, vocab, profiler,
            )
        return record

    def evaluate_proposal(proposal):
        nonlocal current_val_logits, current_val_probs
        node = proposal.node
        buckets_train = profiler.buckets(train, node)
        buckets_val = profiler.buckets(val, node)
        audit = profiler.audit(train, node)
        role_mi = role_mutual_information(buckets_train, train_roles)
        gate_reason = content_gate.check(audit)
        if gate_reason is not None:
            rejection_result = transition_session.run(
                rejection_transition,
                TransitionState(
                    values={
                        "feature_id": node.feature_id,
                        "version": node.version,
                        "reason": gate_reason,
                    },
                    artifacts={"feature_library": library},
                ),
            )
            if not rejection_result.success:
                raise RuntimeError(
                    "feature rejection transition failed: "
                    f"{rejection_result.reason}"
                )
            proposal.status = "candidate"
            proposal.rejection_reason = gate_reason
            return proposal_record(proposal, audit, role_mi)
        factor = SparseFeatureFactorHead(
            len(vocab), profiler.bucket_count(node),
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
            validation_result = transition_session.run(
                validation_transition,
                TransitionState(
                    values={
                        "feature_id": node.feature_id,
                        "version": node.version,
                        "nll_before": nll_before,
                        "nll_after": nll_after,
                        "tokens": int(len(fold)),
                    },
                    artifacts={"feature_library": library},
                ),
            )
            if not validation_result.success:
                raise RuntimeError(
                    "feature validation transition failed: "
                    f"{validation_result.reason}"
                )
            fold_gains.append(float(validation_result.outputs["gain"]))
        proposal.validation_gains = fold_gains
        proposal.status = node.status
        if node.status == "active":
            accepted_factors[node.key] = factor
            accepted_ids.append(node.feature_id)
            add_bucketed_inplace(
                current_train_logits, factor.W, buckets_train,
            )
            current_val_logits = candidate_val_logits
            current_val_probs = candidate_val_probs
        else:
            proposal.rejection_reason = "validation_gain_below_threshold"
        return proposal_record(proposal, audit, role_mi)

    scan_result = transition_session.run(
        scan_transition,
        TransitionState(artifacts={
            "feature_engine": engine,
            "feature_library": library,
            "train_stream": train,
            "discovery_stream": discovery,
        }),
    )
    if not scan_result.success:
        raise RuntimeError(
            f"feature scan transition failed: {scan_result.reason}"
        )
    primitive_proposals = list(
        scan_result.state.artifacts["last_feature_proposals"]
    )
    primitive_rows = []
    for proposal in primitive_proposals:
        if not proposal.selected:
            primitive_rows.append(proposal.summary())
            continue
        primitive_rows.append(evaluate_proposal(proposal))

    active_nodes = library.active_nodes()

    def validate_composition(proposal, round_index):
        return evaluate_proposal(proposal)

    composition_round_history = []
    for round_index in range(1, composition_rounds + 1):
        active_before_nodes = library.active_nodes()
        keys_before = {node.key for node in active_before_nodes}
        composition_result = transition_session.run(
            composition_transition,
            TransitionState(
                values={"round_index": round_index},
                artifacts={
                    "feature_engine": engine,
                    "feature_library": library,
                    "train_stream": train,
                    "discovery_stream": discovery,
                    "active_feature_nodes": active_before_nodes,
                },
            ),
        )
        if not composition_result.success:
            raise RuntimeError(
                "feature composition transition failed: "
                f"{composition_result.reason}"
            )
        proposals = list(
            composition_result.state.artifacts[
                "last_feature_proposals"
            ]
        )
        assessed = []
        for proposal in proposals:
            if proposal.selected and proposal.node is not None:
                record = validate_composition(proposal, round_index)
                assessed.append({
                    "feature_key": proposal.node.key,
                    "status": proposal.status,
                    "rejection_reason": proposal.rejection_reason,
                    "record": record,
                })
            else:
                assessed.append({
                    "feature_key": (
                        proposal.node.key
                        if proposal.node is not None
                        else f"{proposal.feature_id}@{proposal.version}"
                    ),
                    "status": proposal.status,
                    "rejection_reason": proposal.rejection_reason,
                    "record": None,
                })
        active_after_nodes = library.active_nodes()
        promoted = [
            node.key for node in active_after_nodes
            if node.key not in keys_before
        ]
        decisions = [
            dict(decision)
            for decision in engine.composition_decisions
            if decision["round"] == round_index
        ]
        stopped_reason = None
        if not proposals:
            stopped_reason = "no_new_composition_candidates"
        elif not promoted and not any(p.rejection_reason == "selection_budget" for p in proposals):
            stopped_reason = "no_promoted_compositions"
        elif round_index == composition_rounds:
            stopped_reason = "max_rounds_reached"
        composition_round_history.append({
            "round": round_index,
            "active_before": sorted(keys_before),
            "decisions": decisions,
            "proposal_summaries": [
                proposal.summary() for proposal in proposals
            ],
            "assessed": assessed,
            "active_after": sorted(
                node.key for node in active_after_nodes
            ),
            "promoted": promoted,
            "stopped_reason": stopped_reason,
        })
        if stopped_reason is not None:
            break
    composition_rows = []
    composition_round_rows = []
    for round_record in composition_round_history:
        records_by_key = {}
        for item in round_record["assessed"]:
            if item["record"] is not None:
                records_by_key[item["feature_key"]] = item["record"]
        proposal_rows = []
        for summary in round_record["proposal_summaries"]:
            key = f"{summary['feature_id']}@{summary['version']}"
            proposal_rows.append(
                records_by_key.get(key, summary)
            )
        composition_rows.extend(proposal_rows)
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

    validate_stage = {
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
                "kind": proposal.kind,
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

    # Frozen test evaluation.
    base_test_probs = softmax(base_test_logits)
    suffix_test, structural_test = (
        wrapper.context_features.separate_probabilities(test)
    )
    shallow_test_probs = (
        (1.0 - w_struct) * suffix_test + w_struct * structural_test
    ).astype(np.float32)
    shallow_mix_test = (
        (1.0 - w_context) * base_test_probs
        + w_context * shallow_test_probs
    ).astype(np.float32)
    deep_test_logits = base_test_logits.copy()
    for node in library.active_nodes():
        factor = accepted_factors.get(node.key)
        if factor is None:
            continue
        add_bucketed_inplace(
            deep_test_logits,
            factor.W,
            profiler.buckets(test, node),
        )
    deep_test_probs = softmax(deep_test_logits)
    deep_val_probs = softmax(current_val_logits)
    deep_true_val, _ = true_probs(deep_val_probs, val_targets)
    w_deep_context, _ = tune_weight(
        deep_true_val, shallow_true_val, val_valid,
    )
    deep_shallow_mix = (
        (1.0 - w_deep_context) * deep_test_probs
        + w_deep_context * shallow_test_probs
    ).astype(np.float32)

    roles = roles_for_rows(test_rows)
    transition_log = {
        "episode_count": len(transition_kernel.episodes),
        "episodes": [
            {
                "episode_id": episode.episode_id,
                "transition_id": episode.transition_id,
                "version": episode.version,
                "success": episode.result.success,
                "reason": episode.result.reason,
                "outputs": dict(episode.result.outputs),
                "artifact_changes": len(
                    episode.result.artifact_changes
                ),
            }
            for episode in transition_kernel.episodes
        ],
        "stats": {
            f"{transition.spec.transition_id}@{transition.spec.version}": {
                "attempts": stats.attempts,
                "successes": stats.successes,
                "failures": stats.failures,
                "feedback_count": stats.feedback_count,
                "mean_gain": stats.mean_gain,
            }
            for transition in (
                scan_transition, validation_transition,
                rejection_transition, composition_transition,
            )
            for stats in [transition_kernel.stats(
                transition.spec.transition_id,
                transition.spec.version,
            )]
        },
    }
    return {
        "data": str(data),
        "pairs_train": len(train_rows),
        "pairs_discovery": len(discovery_rows),
        "pairs_val": len(val_rows),
        "pairs_test": len(test_rows),
        "bad_rows": bad,
        "vocab": len(vocab),
        "hidden": hidden,
        "epochs": epochs,
        "train_seconds": round(train_seconds, 2),
        "shallow_tuning": {
            "w_struct": w_struct,
            "w_context": w_context,
        },
        "discovery": {
            "conf": {
                "max_offset": max_offset,
                "max_primitive_proposals": max_primitive_proposals,
                "max_compositions": max_compositions,
                "validation_folds": len(folds),
                "max_role_proxy_mi": max_role_proxy_mi,
                "min_normalized_entropy": min_normalized_entropy,
                "max_top_bucket_share": max_top_bucket_share,
                "max_bucket_count": engine.config.max_bucket_count,
                "composition_mode": engine.config.composition_mode,
                "max_composition_rounds": engine.config.max_composition_rounds,
                "adaptive_smoothing": engine.config.adaptive_smoothing,
                "reserve_exact_composition": (
                    engine.config.reserve_exact_composition
                ),
                "smoothing": engine.config.smoothing,
            },
            "stages": {
                "1_scan": scan_summary(primitive_proposals),
                "2_register_and_validate": validate_stage,
                "3_composition_rounds": composition_round_rows,
                "4_composition_decisions": engine.composition_decisions,
                "5_frozen_registry": library_registry(library, profiler),
            },
            "primitive_proposals": primitive_rows,
            "composition_proposals": composition_rows,
            "accepted": accepted_ids,
            "library_statuses": {
                node.feature_id: node.status
                for node in library.nodes()
            },
            "transition_log": transition_log,
        },
        "deep_tuning": {"w_deep_context": w_deep_context},
        "evaluation": {
            "baseline": metrics(base_test_probs, test_targets),
            "shallow_context": metrics(shallow_mix_test, test_targets),
            "deep_features": metrics(deep_test_probs, test_targets),
            "deep_plus_shallow_context": metrics(
                deep_shallow_mix, test_targets,
            ),
        },
        "role_breakdown": {
            "baseline": role_metrics(base_test_probs, test_targets, roles),
            "shallow_context": role_metrics(
                shallow_mix_test, test_targets, roles,
            ),
            "deep_features": role_metrics(
                deep_test_probs, test_targets, roles,
            ),
            "deep_plus_shallow_context": role_metrics(
                deep_shallow_mix, test_targets, roles,
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=1600)
    parser.add_argument("--discovery-pairs", type=int, default=200)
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
    parser.add_argument(
        "--min-normalized-entropy", type=float, default=0.25,
    )
    parser.add_argument(
        "--max-top-bucket-share", type=float, default=0.8,
    )
    parser.add_argument("--max-offset", type=int, default=32)
    parser.add_argument("--max-primitive-proposals", type=int, default=6)
    parser.add_argument("--max-compositions", type=int, default=2)
    parser.add_argument("--max-bucket-count", type=int, default=1024)
    parser.add_argument(
        "--composition-mode", choices=("product", "folded"),
        default="folded",
    )
    parser.add_argument("--composition-rounds", type=int, default=3)
    parser.add_argument("--log-every", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs,
        discovery_pairs=args.discovery_pairs,
        val_pairs=args.val_pairs, test_pairs=args.test_pairs,
        seed=args.seed, vocab_size=args.vocab, hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size,
        factor_epochs=args.factor_epochs, factor_batch=args.factor_batch,
        promotion_gain=args.promotion_gain,
        promotion_relative_gain=args.promotion_relative_gain,
        validation_folds=args.validation_folds,
        max_role_proxy_mi=args.max_role_proxy_mi,
        min_normalized_entropy=args.min_normalized_entropy,
        max_top_bucket_share=args.max_top_bucket_share,
        max_offset=args.max_offset,
        max_primitive_proposals=args.max_primitive_proposals,
        max_compositions=args.max_compositions,
        max_bucket_count=args.max_bucket_count,
        composition_mode=args.composition_mode,
        composition_rounds=args.composition_rounds,
        log_every=args.log_every,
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
