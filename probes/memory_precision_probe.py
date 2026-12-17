"""Compare hidden-key memory retrieval with raw, centered and whitened keys."""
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
    ContextualSymbolModel,
    VerifiedLongRangeMemory,
    VerifiedMemoryConfig,
    build_symbol_world,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(np.clip(shifted, -30.0, 0.0))
    return (exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)).astype(
        np.float32,
    )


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


def retrieval_metrics(memory_probs, base_probs, targets, sim, conf):
    valid = targets > 0
    if not np.any(valid):
        return {}
    base_true = base_probs[valid, targets[valid]].astype(np.float64)
    memory_true = memory_probs[valid, targets[valid]].astype(np.float64)
    top5_idx = np.argpartition(-memory_probs, 4, axis=1)[:, :5]
    return {
        "base_top1": float(np.mean(
            base_probs[valid].argmax(axis=1) == targets[valid],
        )),
        "memory_top1": float(np.mean(
            memory_probs[valid].argmax(axis=1) == targets[valid],
        )),
        "memory_top5": float(np.mean(np.any(
            top5_idx[valid] == targets[valid, None], axis=1,
        ))),
        "mean_true_log_gain": float(np.mean(memory_true - base_true)),
        "mean_similarity": float(np.mean(sim[valid])),
        "std_similarity": float(np.std(sim[valid])),
        "median_similarity": float(np.median(sim[valid])),
        "active_fraction_05": float(np.mean(
            (sim[valid] >= 0.5) & (conf[valid] >= 0.0),
        )),
        "mean_confidence": float(np.mean(conf[valid])),
    }


def true_probs(probs, targets):
    valid = targets > 0
    values = np.ones(len(targets), dtype=np.float64)
    rows = np.nonzero(valid)[0]
    values[rows] = probs[rows, targets[rows]]
    return values, valid


def nll_from_true(values, valid):
    return float(-np.mean(np.log(np.maximum(values[valid], 1e-12))))


def tune_gate(base_true, memory_true, sim, conf, valid):
    best = {
        "similarity_threshold": 0.0,
        "confidence_threshold": 0.0,
        "weight": 0.0,
        "nll": nll_from_true(base_true, valid),
    }
    for sim_threshold in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9):
        for conf_threshold in (0.0, 0.1, 0.2, 0.4):
            active = (
                (sim >= sim_threshold) & (conf >= conf_threshold)
            )
            if not np.any(active & valid):
                continue
            for weight in (0.05, 0.1, 0.2, 0.3, 0.5):
                values = base_true.copy()
                values[active] = (
                    (1.0 - weight) * values[active]
                    + weight * memory_true[active]
                )
                score = nll_from_true(values, valid)
                if score < best["nll"]:
                    best = {
                        "similarity_threshold": sim_threshold,
                        "confidence_threshold": conf_threshold,
                        "weight": weight,
                        "nll": score,
                    }
    return best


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
    stride: int = 8,
    log_every: int = 2000,
):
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
    started = time.time()
    model.fit_stream(
        train, epochs=epochs, stream_chunks=32, window_steps=128,
        log_every=log_every,
    )
    train_seconds = time.time() - started
    wrapper = ContextualSymbolModel(model)

    hidden_train = wrapper.sequence_hidden(train)
    train_targets = train[1:1 + len(hidden_train)]
    val_logits, hidden_val = wrapper.sequence_logits_hidden(val)
    test_logits, hidden_test = wrapper.sequence_logits_hidden(test)
    base_val = softmax(val_logits)
    base_test = softmax(test_logits)
    val_targets = val[1:1 + len(base_val)]
    test_targets = test[1:1 + len(base_test)]

    variants = {
        "raw": VerifiedMemoryConfig(
            k=16, temperature=0.1, stride=stride,
        ),
        "centered": VerifiedMemoryConfig(
            k=16, temperature=0.1, stride=stride, center_keys=True,
        ),
        "whitened": VerifiedMemoryConfig(
            k=16, temperature=0.1, stride=stride,
            whiten_keys=True, whitening_ridge=1e-2,
        ),
    }
    results = {}
    for name, config in variants.items():
        memory = VerifiedLongRangeMemory(config).build(
            hidden_train, train_targets, stride=stride,
            vocab_size=len(vocab),
        )
        memory_val, sim_val, gap_val, conf_val = memory.retrieve(hidden_val)
        memory_test, sim_test, gap_test, conf_test = memory.retrieve(
            hidden_test,
        )
        base_true_val, val_valid = true_probs(base_val, val_targets)
        memory_true_val, _ = true_probs(memory_val, val_targets)
        gate = tune_gate(
            base_true_val, memory_true_val, sim_val, conf_val, val_valid,
        )
        active_test = (
            (sim_test >= gate["similarity_threshold"])
            & (conf_test >= gate["confidence_threshold"])
        )
        mixed_test = base_test.copy()
        if np.any(active_test):
            weight = gate["weight"]
            mixed_test[active_test] = (
                (1.0 - weight) * base_test[active_test]
                + weight * memory_test[active_test]
            )
        results[name] = {
            "nodes": memory.size,
            "validation_retrieval": retrieval_metrics(
                memory_val, base_val, val_targets, sim_val, conf_val,
            ),
            "test_retrieval": retrieval_metrics(
                memory_test, base_test, test_targets, sim_test, conf_test,
            ),
            "validation_gate": gate,
            "test_base": metrics(base_test, test_targets),
            "test_gated": metrics(mixed_test, test_targets),
            "test_gate_active_fraction": float(np.mean(active_test)),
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
        "variants": results,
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
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs,
        val_pairs=args.val_pairs, test_pairs=args.test_pairs,
        seed=args.seed, vocab_size=args.vocab, hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size,
        stride=args.stride, log_every=args.log_every,
    )
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
