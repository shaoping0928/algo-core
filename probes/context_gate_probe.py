"""Compare fixed post-hoc context mixing with a learned logistic context gate
and diagnostic position-role breakdown."""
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
    build_symbol_world,
)
from probes.context_fusion_probe import (  # noqa: E402
    role_metrics, roles_for_rows,
)
from probes.contextual_symbol_probe import (  # noqa: E402
    metrics, nll_true, true_probs, tune_memory_gate, tune_weight,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)


def run(
    data: Path,
    *,
    train_pairs: int = 3000,
    val_pairs: int = 300,
    test_pairs: int = 300,
    gate_pairs: int = 500,
    seed: int = 7,
    vocab_size: int = 768,
    hidden: int = 192,
    epochs: int = 3,
    batch_size: int = 256,
    gate_epochs: int = 3,
    gate_batch: int = 512,
    vector_dim: int = 32,
    length: int = 100,
    samples: int = 2,
    log_every: int = 4000,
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
    gated = ContextGateModel(
        wrapper,
        ContextGateConfig(
            vector=ContextVectorConfig(
                dim=vector_dim, window=8, orders=(2, 3, 4, 6),
            ),
            lr=0.01, weight_decay=5e-3, epochs=gate_epochs,
            batch_size=gate_batch, seed=seed,
        ),
    )
    started = time.time()
    wrapper.fit_stream(
        train, epochs=epochs, stream_chunks=32, window_steps=128,
        log_every=log_every,
    )
    train_seconds = time.time() - started

    # Validation tuning for post-hoc context and memory gate.
    val_components = wrapper.components(val)
    val_targets = val[1:]
    base_true, val_valid = true_probs(val_components["base"], val_targets)
    suffix_true, _ = true_probs(val_components["suffix"], val_targets)
    structural_true, _ = true_probs(
        val_components["structural"], val_targets,
    )
    memory_true, _ = true_probs(val_components["memory"], val_targets)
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
    tuned_context = ContextFeatureConfig(
        orders=(1, 2, 3, 4, 6), alpha=0.2, structural_weight=w_struct,
    )
    wrapper.context_features.config = tuned_context
    wrapper.context_features.suffix.config = tuned_context
    wrapper.context_features.structural.config = tuned_context
    wrapper.config = ContextualSymbolConfig(
        context=tuned_context,
        memory=VerifiedMemoryConfig(
            k=16, temperature=0.1, stride=8,
            similarity_threshold=gate_all["similarity_threshold"],
            confidence_threshold=gate_all["confidence_threshold"],
            weight=gate_all["weight"],
        ),
        context_weight=w_context,
    )
    wrapper.memory.config = wrapper.config.memory

    gate_started = time.time()
    gated.fit_gate(gate_stream, structural_weight=w_struct)
    gate_seconds = time.time() - gate_started
    gate_val_probs = gated.predict_stream(
        val, use_gate=True, use_memory=False, structural_weight=w_struct,
    )
    gate_val_true, _ = true_probs(gate_val_probs, val_targets)
    gate_memory = tune_memory_gate(
        gate_val_true, memory_true, val_components["similarity"],
        val_components["confidence"], val_valid,
    )

    targets = test[1:]
    baseline_probs = wrapper.baseline_probabilities(test)
    posthoc_context = wrapper.predict_stream(
        test, use_context=True, use_memory=False,
    )
    posthoc_both = wrapper.predict_stream(
        test, use_context=True, use_memory=True,
    )
    gate_context = gated.predict_stream(
        test, use_gate=True, use_memory=False, structural_weight=w_struct,
    )
    posthoc_memory_config = wrapper.memory.config
    wrapper.memory.config = VerifiedMemoryConfig(
        k=16, temperature=0.1, stride=8,
        similarity_threshold=gate_memory["similarity_threshold"],
        confidence_threshold=gate_memory["confidence_threshold"],
        weight=gate_memory["weight"],
    )
    gate_both = gated.predict_stream(
        test, use_gate=True, use_memory=True, structural_weight=w_struct,
    )
    wrapper.memory.config = posthoc_memory_config
    evaluation = {
        "baseline": metrics(baseline_probs, targets),
        "posthoc_context": metrics(posthoc_context, targets),
        "posthoc_context_memory": metrics(posthoc_both, targets),
        "learned_context_gate": metrics(gate_context, targets),
        "learned_gate_memory": metrics(gate_both, targets),
    }
    roles = roles_for_rows(test_rows)
    breakdown = {
        "baseline": role_metrics(baseline_probs, targets, roles),
        "posthoc_context_memory": role_metrics(posthoc_both, targets, roles),
        "learned_context_gate": role_metrics(gate_context, targets, roles),
        "learned_gate_memory": role_metrics(gate_both, targets, roles),
    }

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
        posthoc_ids = wrapper.generate(
            prompt, length=length, temperature=0.75, top_k=32,
            rep_penalty=1.5, seed=seed + index,
            use_context=True, use_memory=True,
        )
        gate_ids = gated.generate(
            prompt, length=length, temperature=0.75, top_k=32,
            rep_penalty=1.5, seed=seed + index,
            use_gate=True, use_memory=True, structural_weight=w_struct,
        )
        generation.append({
            "prompt": prompt,
            "baseline": model.encoder.decode_tokens(baseline_ids),
            "posthoc": model.encoder.decode_tokens(posthoc_ids),
            "learned_gate": model.encoder.decode_tokens(gate_ids),
        })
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
        "gate_seconds": round(gate_seconds, 2),
        "memory_nodes": wrapper.memory.size,
        "gate_last_loss": gated.gate.last_loss,
        "tuned": {
            "structural_weight": w_struct,
            "context_weight": w_context,
            "memory_gate_base": gate_base,
            "memory_gate_all": gate_all,
            "memory_gate": gate_memory,
        },
        "gate_stats": {
            "bias": gated.gate.b,
            "weight_norm": float(np.linalg.norm(gated.gate.w)),
        },
        "evaluation": evaluation,
        "role_breakdown": breakdown,
        "generation": generation,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=3000)
    parser.add_argument("--gate-pairs", type=int, default=500)
    parser.add_argument("--val-pairs", type=int, default=300)
    parser.add_argument("--test-pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--vocab", type=int, default=768)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gate-epochs", type=int, default=3)
    parser.add_argument("--gate-batch", type=int, default=512)
    parser.add_argument("--vector-dim", type=int, default=32)
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=4000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs,
        gate_pairs=args.gate_pairs,
        val_pairs=args.val_pairs, test_pairs=args.test_pairs,
        seed=args.seed, vocab_size=args.vocab, hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size,
        gate_epochs=args.gate_epochs, gate_batch=args.gate_batch,
        vector_dim=args.vector_dim, length=args.length,
        samples=args.samples, log_every=args.log_every,
    )
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
