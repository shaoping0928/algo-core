"""Compare base SymbolWorldModel against the contextual wrapper.

Runs the same clean dialogue split through:

* baseline base model;
* base + context features;
* base + verified memory;
* base + both;

and generates side-by-side continuations for held-out prompts using the same
sampling seed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    ContextFeatureConfig,
    ContextualSymbolConfig,
    ContextualSymbolModel,
    VerifiedMemoryConfig,
    build_symbol_world,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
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


def tune_memory_gate(base_true, memory_true, top_similarity, confidence, valid):
    best = {
        "similarity_threshold": 0.0,
        "confidence_threshold": 0.0,
        "weight": 0.0,
        "nll": nll_true(base_true, valid),
    }
    for sim_threshold in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        for conf_threshold in (0.0, 0.2, 0.4, 0.6, 0.8):
            active = (
                (top_similarity >= sim_threshold)
                & (confidence >= conf_threshold)
            )
            if not np.any(active & valid):
                continue
            for weight in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
                values = base_true.copy()
                values[active] = (
                    (1.0 - weight) * values[active]
                    + weight * memory_true[active]
                )
                score = nll_true(values, valid)
                if score < best["nll"]:
                    best = {
                        "similarity_threshold": sim_threshold,
                        "confidence_threshold": conf_threshold,
                        "weight": weight,
                        "nll": score,
                    }
    return best


def apply_memory_gate(base, memory, similarity, confidence, gate):
    base = np.asarray(base, dtype=np.float64)
    memory = np.asarray(memory, dtype=np.float64)
    active = (
        (similarity >= gate["similarity_threshold"])
        & (confidence >= gate["confidence_threshold"])
    )
    result = base.copy()
    if np.any(active):
        weight = gate["weight"]
        result[active] = (
            (1.0 - weight) * result[active]
            + weight * memory[active]
        )
    return result.astype(np.float32)


def run(
    data: Path,
    *,
    train_pairs: int = 3000,
    val_pairs: int = 300,
    test_pairs: int = 300,
    seed: int = 7,
    vocab_size: int = 512,
    hidden: int = 128,
    epochs: int = 2,
    batch_size: int = 256,
    length: int = 120,
    samples: int = 2,
    log_every: int = 2000,
):
    pairs, bad = load_pairs(data)
    rng = __import__("random").Random(seed)
    total = min(train_pairs + val_pairs + test_pairs, len(pairs))
    indices = rng.sample(range(len(pairs)), total)
    train_rows = [pairs[i] for i in indices[:train_pairs]]
    val_rows = [pairs[i] for i in indices[train_pairs:train_pairs + val_pairs]]
    test_rows = [
        pairs[i] for i in indices[train_pairs + val_pairs:total]
    ]
    train_chars = []
    for question, answer in train_rows:
        train_chars.extend(format_pair(question, answer))
    from collections import Counter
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
            [ids.get(ch, 0) for ch in chars], dtype=np.int32,
        )

    train = np.asarray(
        [ids.get(ch, 0) for ch in train_chars], dtype=np.int32,
    )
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
    started = time.time()
    wrapper.fit_stream(
        train, epochs=epochs, stream_chunks=32, window_steps=128,
        log_every=log_every,
    )
    train_seconds = time.time() - started

    # Validation-only tuning of context/memory fusion parameters.
    val_components = wrapper.components(val)
    val_targets = val[1:]
    base_true, val_valid = true_probs(
        val_components["base"], val_targets,
    )
    suffix_true, _ = true_probs(
        val_components["suffix"], val_targets,
    )
    structural_true, _ = true_probs(
        val_components["structural"], val_targets,
    )
    memory_true, _ = true_probs(
        val_components["memory"], val_targets,
    )
    w_struct, _ = tune_weight(suffix_true, structural_true, val_valid)
    context_true = (
        (1.0 - w_struct) * suffix_true + w_struct * structural_true
    )
    w_context, _ = tune_weight(base_true, context_true, val_valid)
    combined_true = (
        (1.0 - w_context) * base_true + w_context * context_true
    )
    gate_base = tune_memory_gate(
        base_true, memory_true, val_components["similarity"],
        val_components["confidence"], val_valid,
    )
    gate_all = tune_memory_gate(
        combined_true, memory_true, val_components["similarity"],
        val_components["confidence"], val_valid,
    )

    config = ContextualSymbolConfig(
        context=ContextFeatureConfig(
            orders=(1, 2, 3, 4, 6), alpha=0.2,
            structural_weight=w_struct,
        ),
        memory=VerifiedMemoryConfig(
            k=16, temperature=0.1, stride=8,
            similarity_threshold=gate_all["similarity_threshold"],
            confidence_threshold=gate_all["confidence_threshold"],
            weight=gate_all["weight"],
        ),
        context_weight=w_context,
    )
    wrapper.config = config
    wrapper.context_features.config = config.context
    wrapper.context_features.suffix.config = config.context
    wrapper.context_features.structural.config = config.context
    wrapper.memory.config = config.memory

    targets = test[1:]
    test_components = wrapper.components(test)
    memory_only = apply_memory_gate(
        test_components["base"], test_components["memory"],
        test_components["similarity"], test_components["confidence"],
        gate_base,
    )
    base_probs = test_components["base"]
    context_only = wrapper.predict_stream(
        test, use_context=True, use_memory=False,
    )
    both = wrapper.predict_stream(
        test, use_context=True, use_memory=True,
    )
    evaluation = {
        "baseline": metrics(base_probs, targets),
        "context_features": metrics(context_only, targets),
        "verified_memory": metrics(memory_only, targets),
        "context_plus_memory": metrics(both, targets),
    }

    # Held-out prompts not used for training/validation/test scoring.
    chosen = set(indices)
    heldout_rows = [
        pair for index, pair in enumerate(pairs) if index not in chosen
    ]
    sample_rows = rng.sample(heldout_rows, min(samples, len(heldout_rows)))
    generation = []
    for index, (question, _) in enumerate(sample_rows):
        prompt = f"问：{question}\n答："
        prompt_ids = [model.encoder.symbol_id(ch) for ch in prompt]
        baseline_ids = model.generate(
            prompt_ids, length=length, temperature=0.75, top_k=32,
            rep_penalty=1.5, seed=seed + index,
        )
        contextual_ids = wrapper.generate(
            prompt, length=length, temperature=0.75, top_k=32,
            rep_penalty=1.5, seed=seed + index,
            use_context=True, use_memory=True,
        )
        generation.append({
            "prompt": prompt,
            "baseline": model.encoder.decode_tokens(baseline_ids),
            "context_plus_memory": model.encoder.decode_tokens(
                contextual_ids,
            ),
        })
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
        "memory_nodes": wrapper.memory.size,
        "config": {
            "structural_weight": w_struct,
            "context_weight": w_context,
            "memory_gate_base": gate_base,
            "memory_gate_all": gate_all,
        },
        "evaluation": evaluation,
        "generation": generation,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=3000)
    parser.add_argument("--val-pairs", type=int, default=300)
    parser.add_argument("--test-pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--length", type=int, default=120)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs,
        val_pairs=args.val_pairs, test_pairs=args.test_pairs,
        seed=args.seed, vocab_size=args.vocab, hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size,
        length=args.length, samples=args.samples,
        log_every=args.log_every,
    )
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
