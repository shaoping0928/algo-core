"""Diagnostics for context feature calibration, learned gate behavior,
memory retrieval precision and role-level contributions.

Run on a smaller split for fast analysis.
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
    ContextGateConfig,
    ContextGateModel,
    ContextualSymbolConfig,
    ContextualSymbolModel,
    ContextVectorConfig,
    VerifiedMemoryConfig,
    build_gate_features,
    build_symbol_world,
)
from probes.context_fusion_probe import (  # noqa: E402
    role_metrics, roles_for_rows,
)
from probes.contextual_symbol_probe import (  # noqa: E402
    metrics, nll_true, true_probs, tune_weight,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)


def smooth_probs(probs, epsilon):
    if epsilon <= 0.0:
        return probs.astype(np.float32)
    uniform = 1.0 / probs.shape[1]
    return (
        (1.0 - epsilon) * probs.astype(np.float64)
        + epsilon * uniform
    ).astype(np.float32)


def run(
    data: Path,
    *,
    train_pairs: int = 2000,
    gate_pairs: int = 400,
    val_pairs: int = 300,
    test_pairs: int = 300,
    seed: int = 7,
    vocab_size: int = 512,
    hidden: int = 128,
    epochs: int = 2,
    batch_size: int = 256,
    log_every: int = 2000,
):
    pairs, bad = load_pairs(data)
    rng = random.Random(seed)
    total = min(train_pairs + val_pairs + test_pairs, len(pairs))
    indices = rng.sample(range(len(pairs)), total)
    train_rows = [pairs[i] for i in indices[:train_pairs]]
    val_rows = [pairs[i] for i in indices[train_pairs:train_pairs + val_pairs]]
    test_rows = [pairs[i] for i in indices[train_pairs + val_pairs:total]]
    gate_count = min(gate_pairs, max(train_pairs // 2, 1))
    fit_rows = train_rows[:train_pairs - gate_count]
    gate_rows = train_rows[train_pairs - gate_count:]
    train_chars = []
    for question, answer in fit_rows:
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
    gate_stream = encode_rows(gate_rows)
    val = encode_rows(val_rows)
    test = encode_rows(test_rows)
    model = build_symbol_world(
        vocab, hidden_dim=hidden, batch_size=batch_size,
        seed=seed, propagation="conditional",
    )
    config = ContextualSymbolConfig(
        context=ContextFeatureConfig(
            orders=(1, 2, 3, 4, 6), alpha=0.2, structural_weight=0.4,
        ),
        memory=VerifiedMemoryConfig(
            k=16, temperature=0.1, stride=8,
            similarity_threshold=0.5, confidence_threshold=0.0,
            weight=0.1,
        ),
        context_weight=0.3,
    )
    wrapper = ContextualSymbolModel(model, config)
    gated = ContextGateModel(
        wrapper,
        ContextGateConfig(
            vector=ContextVectorConfig(dim=32, window=8, orders=(2, 3, 4, 6)),
            lr=0.01, weight_decay=5e-3, epochs=3, batch_size=512, seed=seed,
        ),
    )
    started = time.time()
    wrapper.fit_stream(
        train, epochs=epochs, stream_chunks=32, window_steps=128,
        log_every=log_every,
    )
    train_seconds = time.time() - started

    # Validation tuning for post-hoc context mixing.
    val_components = wrapper.components(val)
    val_targets = val[1:]
    base_true_val, val_valid = true_probs(val_components["base"], val_targets)
    suffix_true_val, _ = true_probs(
        val_components["suffix"], val_targets,
    )
    structural_true_val, _ = true_probs(
        val_components["structural"], val_targets,
    )
    w_struct, _ = tune_weight(
        suffix_true_val, structural_true_val, val_valid,
    )
    context_true_val = (
        (1.0 - w_struct) * suffix_true_val + w_struct * structural_true_val
    )
    w_context, _ = tune_weight(base_true_val, context_true_val, val_valid)
    tuned_context = ContextFeatureConfig(
        orders=(1, 2, 3, 4, 6), alpha=0.2, structural_weight=w_struct,
    )
    wrapper.context_features.config = tuned_context
    wrapper.context_features.suffix.config = tuned_context
    wrapper.context_features.structural.config = tuned_context
    wrapper.config = ContextualSymbolConfig(
        context=tuned_context,
        memory=config.memory,
        context_weight=w_context,
    )

    # Context calibration: smoothing tuned on validation.
    best_epsilon = 0.0
    best_nll = nll_true(context_true_val, val_valid)
    for epsilon in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        value = (
            (1.0 - epsilon) * context_true_val
            + epsilon / float(len(vocab))
        )
        score = nll_true(value, val_valid)
        if score < best_nll:
            best_epsilon = epsilon
            best_nll = score
    calibrated_true_val = (
        (1.0 - best_epsilon) * context_true_val
        + best_epsilon / float(len(vocab))
    )
    w_context_cal, _ = tune_weight(
        base_true_val, calibrated_true_val, val_valid,
    )

    # Train learned gate on the disjoint calibration split.
    gated.fit_gate(gate_stream, structural_weight=w_struct)

    targets = test[1:]
    base_probs = wrapper.baseline_probabilities(test)
    raw_context = wrapper.context_features.probabilities(
        test, structural_weight=w_struct,
    )
    calibrated_context = smooth_probs(raw_context, best_epsilon)
    posthoc_raw = wrapper.predict_stream(
        test, use_context=True, use_memory=False,
    )
    posthoc_cal = (
        (1.0 - w_context_cal) * base_probs.astype(np.float64)
        + w_context_cal * calibrated_context.astype(np.float64)
    ).astype(np.float32)
    gate_probs = gated.predict_stream(
        test, use_gate=True, use_memory=False, structural_weight=w_struct,
    )
    features = gated.wrapper  # keep reference for clarity
    test_vectors = gated.vectorizer.encode(test)
    gate_features = build_gate_features(
        base_probs, raw_context, test_vectors,
    )
    gates = gated.gate.gate_values(gate_features)
    base_true, valid = true_probs(base_probs, targets)
    raw_true, _ = true_probs(raw_context, targets)
    cal_true, _ = true_probs(calibrated_context, targets)
    delta = raw_true - base_true

    # Gate calibration bins.
    bins = []
    for low, high in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6),
                      (0.6, 0.8), (0.8, 1.0001)):
        mask = valid & (gates >= low) & (gates < high)
        if not np.any(mask):
            bins.append({
                "bin": [low, high], "tokens": 0,
                "mean_gate": 0.0, "mean_context_gain": 0.0,
                "context_better_rate": 0.0,
            })
            continue
        bins.append({
            "bin": [low, high],
            "tokens": int(mask.sum()),
            "mean_gate": float(gates[mask].mean()),
            "mean_context_gain": float(delta[mask].mean()),
            "context_better_rate": float(np.mean(delta[mask] > 0)),
        })

    # Memory precision diagnostics.
    _, test_hidden = wrapper.sequence_logits_hidden(test)
    memory_probs, sim, gap, conf = wrapper.memory.retrieve(test_hidden)
    memory_true, _ = true_probs(memory_probs, targets)
    memory_argmax = memory_probs.argmax(axis=1)
    valid_rows = np.nonzero(valid)[0]
    memory_top1 = (
        float(np.mean(memory_argmax[valid] == targets[valid]))
        if valid.any() else 0.0
    )
    base_top1 = (
        float(np.mean(base_probs[valid].argmax(axis=1) == targets[valid]))
        if valid.any() else 0.0
    )
    k5 = min(5, memory_probs.shape[1])
    top5_idx = np.argpartition(
        -memory_probs, k5 - 1, axis=1,
    )[:, :k5]
    memory_top5 = (
        float(np.mean(np.any(top5_idx[valid] == targets[valid, None], axis=1)))
        if valid.any() else 0.0
    )
    similarity_quantiles = {
        "min": float(sim.min()), "median": float(np.median(sim)),
        "max": float(sim.max()), "mean": float(sim.mean()),
    }
    memory_gain = memory_true - base_true
    memory_bins = []
    for low, high in ((0.0, 0.5), (0.5, 0.65), (0.65, 0.8),
                      (0.8, 0.9), (0.9, 1.0001)):
        mask = valid & (sim >= low) & (sim < high)
        if not np.any(mask):
            memory_bins.append({
                "similarity_bin": [low, high], "tokens": 0,
                "base_top1": 0.0, "memory_top1": 0.0,
                "mean_memory_gain": 0.0,
            })
            continue
        memory_bins.append({
            "similarity_bin": [low, high],
            "tokens": int(mask.sum()),
            "base_top1": float(np.mean(
                base_probs[mask].argmax(axis=1) == targets[mask],
            )),
            "memory_top1": float(np.mean(
                memory_argmax[mask] == targets[mask],
            )),
            "mean_memory_gain": float(memory_gain[mask].mean()),
        })

    roles = roles_for_rows(test_rows)
    role_gate = {}
    role_targets = roles[1:1 + len(gates)]
    for role in sorted(set(role_targets.tolist())):
        mask = valid & (role_targets == role)
        if np.any(mask):
            role_gate[role] = {
                "tokens": int(mask.sum()),
                "mean_gate": float(gates[mask].mean()),
                "mean_context_gain": float(delta[mask].mean()),
            }
    return {
        "data": str(data),
        "pairs_train": len(fit_rows),
        "pairs_gate": len(gate_rows),
        "pairs_val": len(val_rows),
        "pairs_test": len(test_rows),
        "bad_rows": bad,
        "vocab": len(vocab),
        "hidden": hidden,
        "epochs": epochs,
        "train_seconds": round(train_seconds, 2),
        "memory_nodes": wrapper.memory.size,
        "evaluation": {
            "baseline": metrics(base_probs, targets),
            "context_raw": metrics(raw_context, targets),
            "context_calibrated": metrics(calibrated_context, targets),
            "posthoc_raw_context": metrics(posthoc_raw, targets),
            "posthoc_calibrated_context": metrics(posthoc_cal, targets),
            "learned_gate": metrics(gate_probs, targets),
        },
        "context_calibration": {
            "best_smoothing_epsilon": best_epsilon,
            "w_context_raw": w_context,
            "w_context_calibrated": w_context_cal,
            "val_nll_raw": nll_true(context_true_val, val_valid),
            "val_nll_calibrated": best_nll,
        },
        "gate": {
            "mean_gate": float(gates.mean()),
            "std_gate": float(gates.std()),
            "min_gate": float(gates.min()),
            "max_gate": float(gates.max()),
            "correlation_with_context_gain": float(
                np.corrcoef(gates[valid], delta[valid])[0, 1]
            ) if valid.sum() > 1 else 0.0,
            "bins": bins,
            "by_role": role_gate,
        },
        "memory": {
            "top1": memory_top1,
            "top5": memory_top5,
            "base_top1": base_top1,
            "mean_similarity": float(sim.mean()),
            "mean_confidence": float(conf.mean()),
            "similarity_quantiles": similarity_quantiles,
            "active_fraction_05": float(
                np.mean(
                    (sim >= 0.5) & (conf >= 0.0),
                )
            ),
            "bins": memory_bins,
        },
        "role_breakdown": {
            "baseline": role_metrics(base_probs, targets, roles),
            "posthoc_raw": role_metrics(posthoc_raw, targets, roles),
            "posthoc_calibrated": role_metrics(posthoc_cal, targets, roles),
            "learned_gate": role_metrics(gate_probs, targets, roles),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=2000)
    parser.add_argument("--gate-pairs", type=int, default=400)
    parser.add_argument("--val-pairs", type=int, default=300)
    parser.add_argument("--test-pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs,
        gate_pairs=args.gate_pairs, val_pairs=args.val_pairs,
        test_pairs=args.test_pairs, seed=args.seed,
        vocab_size=args.vocab, hidden=args.hidden, epochs=args.epochs,
        batch_size=args.batch_size, log_every=args.log_every,
    )
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
