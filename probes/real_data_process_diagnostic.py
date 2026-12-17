"""Diagnose the actual-data process of the feature discovery probe.

Combines:
1. data split / vocabulary / UNK statistics using the same sampling as
   ``feature_discovery_probe``;
2. an audit of a saved feature discovery result JSON (candidate scan,
   promotion/rejection, composition rounds, registry);
3. a smoothing sensitivity check showing how the bucket-lookup discovery score
   treats high-cardinality offset operators.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    ContextFeatureLibrary,
    ContextFeatureNode,
    FeatureProfiler,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)


def split_and_stats(
    data: Path, *, seed: int = 7, train_pairs: int = 1600,
    discovery_pairs: int = 200, val_pairs: int = 300,
    test_pairs: int = 300, vocab_size: int = 512,
):
    pairs, bad = load_pairs(data)
    rng = random.Random(seed)
    total = min(
        train_pairs + discovery_pairs + val_pairs + test_pairs,
        len(pairs),
    )
    indices = rng.sample(range(len(pairs)), total)
    train_end = train_pairs
    discovery_end = train_end + discovery_pairs
    val_end = discovery_end + val_pairs
    rows = {
        "train": [pairs[i] for i in indices[:train_end]],
        "discovery": [
            pairs[i] for i in indices[train_end:discovery_end]
        ],
        "val": [
            pairs[i] for i in indices[discovery_end:val_end]
        ],
        "test": [pairs[i] for i in indices[val_end:total]],
    }
    train_text = "".join(
        format_pair(q, a) for q, a in rows["train"]
    )
    counts = Counter(train_text)
    vocab = ["<UNK>"] + [
        token for token, _ in counts.most_common(vocab_size - 1)
    ]
    ids = {token: index for index, token in enumerate(vocab)}
    split_stats = {}
    encoded = {}
    for name, split_rows in rows.items():
        text = "".join(format_pair(q, a) for q, a in split_rows)
        encoded[name] = text
        chars = list(text)
        unk = sum(1 for ch in chars if ch not in ids)
        role_unk = Counter()
        role_total = Counter()
        for q, a in split_rows:
            for role, value in (
                ("question", f"问：{q}\n"),
                ("answer", f"答：{a}\n"),
            ):
                role_total[role] += len(value)
                role_unk[role] += sum(
                    1 for ch in value if ch not in ids
                )
        split_stats[name] = {
            "pairs": len(split_rows),
            "chars": len(chars),
            "unique_chars": len(set(chars)),
            "unk_tokens": unk,
            "unk_rate": unk / max(len(chars), 1),
            "question_unk_rate": (
                role_unk["question"] / max(role_total["question"], 1)
            ),
            "answer_unk_rate": (
                role_unk["answer"] / max(role_total["answer"], 1)
            ),
            "rows_with_unk": sum(
                1 for q, a in split_rows
                if any(ch not in ids for ch in format_pair(q, a))
            ),
            "question_chars_mean": float(np.mean([
                len(q) for q, _ in split_rows
            ])),
            "answer_chars_mean": float(np.mean([
                len(a) for _, a in split_rows
            ])),
        }
    all_text = "".join(format_pair(q, a) for q, a in pairs)
    all_counts = Counter(all_text)
    top_coverage = sum(
        count for _, count in all_counts.most_common(vocab_size - 1)
    )
    data_stats = {
        "pairs_total": len(pairs),
        "bad_rows": bad,
        "corpus_chars": len(all_text),
        "corpus_unique_chars": len(all_counts),
        "top_vocab_coverage_of_corpus": top_coverage / max(len(all_text), 1),
        "vocab": vocab,
        "splits": split_stats,
    }
    return data_stats, encoded, vocab


def lookup_score(profiler, train, val, node, smoothing):
    vocab_size = profiler.vocab_size
    buckets_train = profiler.buckets(train, node)
    buckets_val = profiler.buckets(val, node)
    targets_train = train[1:1 + len(buckets_train)]
    targets_val = val[1:1 + len(buckets_val)]
    valid_train = (targets_train > 0) & (targets_train < vocab_size)
    valid_val = (targets_val > 0) & (targets_val < vocab_size)
    if not np.any(valid_train) or not np.any(valid_val):
        return 0.0
    train_idx = np.nonzero(valid_train)[0]
    val_idx = np.nonzero(valid_val)[0]
    train_targets = targets_train[train_idx]
    val_targets = targets_val[val_idx]
    train_buckets = buckets_train[train_idx]
    val_buckets = buckets_val[val_idx]
    global_counts = np.bincount(
        train_targets, minlength=vocab_size,
    ).astype(np.float64)
    global_counts[0] = 0.0
    global_prior = global_counts / global_counts.sum()
    counts = np.zeros(
        (profiler.bucket_count(node), vocab_size), dtype=np.float32,
    )
    np.add.at(counts, (train_buckets, train_targets), 1.0)
    counts[:, 0] = 0.0
    totals = counts.sum(axis=1, dtype=np.float64)
    probabilities = (
        counts.astype(np.float64)
        + smoothing * global_prior[None, :]
    ) / (totals[:, None] + smoothing)
    probabilities[totals == 0] = global_prior
    chosen = probabilities[val_buckets, val_targets]
    baseline = global_prior[val_targets]
    baseline_nll = float(-np.mean(np.log(np.maximum(baseline, 1e-12))))
    model_nll = float(-np.mean(np.log(np.maximum(chosen, 1e-12))))
    return baseline_nll - model_nll


def smoothing_sensitivity(encoded, vocab, smoothing_values):
    ids = {token: index for index, token in enumerate(vocab)}
    train = np.asarray(
        [ids.get(char, 0) for char in encoded["train"]], dtype=np.int32,
    )
    discovery = np.asarray(
        [ids.get(char, 0) for char in encoded["discovery"]],
        dtype=np.int32,
    )
    library = ContextFeatureLibrary(max_nodes=32)
    profiler = FeatureProfiler(library, vocab)
    nodes = [
        ContextFeatureNode(
            f"offset_{offset}", "symbol_offset", {"offset": offset},
            level=2,
        )
        for offset in (1, 2, 4, 8, 16, 32)
    ]
    nodes += [
        ContextFeatureNode(
            "segment_length", "segment_length",
            {"buckets": (4, 8, 16, 32)}, level=2,
        ),
        ContextFeatureNode("segment_dominant", "segment_dominant", {}, level=2),
    ]
    return {
        str(smoothing): {
            node.feature_id: lookup_score(
                profiler, train, discovery, node, smoothing,
            )
            for node in nodes
        }
        for smoothing in smoothing_values
    }


def audit_result(result: dict):
    discovery = result["discovery"]
    proposals = discovery["primitive_proposals"]
    by_operator = {}
    for proposal in proposals:
        row = by_operator.setdefault(proposal["operator"], {
            "candidates": 0,
            "selected": 0,
            "positive_scores": 0,
            "score_min": proposal["discovery_score"],
            "score_max": proposal["discovery_score"],
        })
        row["candidates"] += 1
        row["score_min"] = min(row["score_min"], proposal["discovery_score"])
        row["score_max"] = max(row["score_max"], proposal["discovery_score"])
        row["selected"] += int(proposal["selected"])
        row["positive_scores"] += int(proposal["discovery_score"] > 0)
    selected = []
    for proposal in proposals:
        if not proposal["selected"]:
            continue
        selected.append({
            "feature_id": proposal["feature_id"],
            "operator": proposal["operator"],
            "discovery_score": proposal["discovery_score"],
            "discovery_rank": proposal["discovery_rank"],
            "bucket_count": proposal["bucket_count"],
            "status": proposal["status"],
            "rejection_reason": proposal["rejection_reason"],
            "validation_gains": proposal["validation_gains"],
            "bucket_audit": proposal.get("bucket_audit"),
        })
    rounds = []
    for round_row in discovery["stages"]["3_composition_rounds"]:
        rounds.append({
            "round": round_row["round"],
            "active_before": round_row["active_before"],
            "promoted": round_row["promoted"],
            "stopped_reason": round_row["stopped_reason"],
            "proposals": [
                {
                    "feature_key": proposal["feature_key"],
                    "expression": proposal["expression"],
                    "status": proposal["status"],
                    "rejection_reason": proposal["rejection_reason"],
                    "discovery_score": proposal["discovery_score"],
                    "discovery_rank": proposal["discovery_rank"],
                    "bucket_count": proposal["bucket_count"],
                    "validation_gains": proposal["validation_gains"],
                }
                for proposal in round_row["proposals"]
            ],
        })
    registry = []
    for node in discovery["stages"]["5_frozen_registry"]:
        registry.append({
            "feature_key": node["feature_key"],
            "kind": node["kind"],
            "status": node["status"],
            "bucket_count": node["bucket_count"],
            "expression": node.get("expression"),
            "mean_gain": node["evidence"]["mean_gain"],
            "mean_adjusted_gain": node["evidence"].get(
                "mean_adjusted_gain",
            ),
            "mean_size_penalty": node["evidence"].get(
                "mean_size_penalty",
            ),
            "rejections": node["evidence"]["rejections"],
            "reuse_count": node["metadata"].get("reuse_count"),
            "metadata": node["metadata"],
        })
    return {
        "train_seconds": result.get("train_seconds"),
        "operators": by_operator,
        "selected": selected,
        "composition_rounds": rounds,
        "registry": registry,
        "transition_log": result["discovery"].get("transition_log"),
        "evaluation": result.get("evaluation"),
        "role_breakdown": result.get("role_breakdown"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--result", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-pairs", type=int, default=1600)
    parser.add_argument("--discovery-pairs", type=int, default=200)
    parser.add_argument("--val-pairs", type=int, default=300)
    parser.add_argument("--test-pairs", type=int, default=300)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    data_stats, encoded, vocab = split_and_stats(
        args.data, seed=args.seed, train_pairs=args.train_pairs,
        discovery_pairs=args.discovery_pairs,
        val_pairs=args.val_pairs, test_pairs=args.test_pairs,
        vocab_size=args.vocab,
    )
    output = {
        "data": data_stats,
        "smoothing_sensitivity": smoothing_sensitivity(
            encoded, vocab, (0.5, 5.0, 32.0, 50.0, 500.0),
        ),
    }
    data_stats["vocab_size"] = len(data_stats.pop("vocab"))
    if args.result is not None:
        output["process_audit"] = audit_result(json.loads(
            args.result.read_text(encoding="utf8"),
        ))
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(output, indent=2, ensure_ascii=False),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
