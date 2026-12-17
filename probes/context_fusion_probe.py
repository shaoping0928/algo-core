"""Compare post-hoc context mixing with an end-to-end learned context-fusion
residual head, plus position-role breakdown diagnostics.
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
    ContextFusionConfig,
    ContextFusionModel,
    ContextualSymbolConfig,
    ContextualSymbolModel,
    ContextVectorConfig,
    VerifiedMemoryConfig,
    build_symbol_world,
)
from probes.contextual_symbol_probe import (  # noqa: E402
    apply_memory_gate,
    metrics,
    nll_true,
    true_probs,
    tune_memory_gate,
    tune_weight,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)

_FORMAT_CHARS = set("问答：\n")
_PUNCT = set("，。！？；：、,.!?;:\"'“”‘’()（）《》[]{}")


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
        nll = float(-np.mean(np.log(np.maximum(p[rows, t], 1e-12))))
        top1 = float(np.mean(p.argmax(axis=1) == t))
        result[role] = {
            "tokens": int(len(t)), "nll": nll, "top1": top1,
        }
    return result


def run(
    data: Path,
    *,
    train_pairs: int = 6000,
    val_pairs: int = 300,
    test_pairs: int = 300,
    seed: int = 7,
    vocab_size: int = 768,
    hidden: int = 192,
    epochs: int = 3,
    batch_size: int = 256,
    fusion_epochs: int = 3,
    fusion_batch: int = 512,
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
    base_config = ContextualSymbolConfig(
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
    wrapper = ContextualSymbolModel(model, base_config)
    fusion_config = ContextFusionConfig(
        vector=ContextVectorConfig(
            dim=vector_dim, window=8, orders=(2, 3, 4, 6),
        ),
        lr=0.01, weight_decay=1e-4,
        epochs=fusion_epochs, batch_size=fusion_batch, seed=seed,
    )
    fusion = ContextFusionModel(wrapper, fusion_config)
    started = time.time()
    fusion.fit_stream(
        train, epochs=epochs, stream_chunks=32, window_steps=128,
        log_every=log_every,
    )
    train_seconds = time.time() - started

    # Validation tuning for post-hoc context/memory fusion.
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
    fusion_val_probs = fusion.predict_stream(
        val, use_fusion=True, use_memory=False,
    )
    fusion_true, _ = true_probs(fusion_val_probs, val_targets)
    gate_fusion = tune_memory_gate(
        fusion_true, memory_true, val_components["similarity"],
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

    targets = test[1:]
    baseline_probs = wrapper.baseline_probabilities(test)
    posthoc_context = wrapper.predict_stream(
        test, use_context=True, use_memory=False,
    )
    posthoc_both = wrapper.predict_stream(
        test, use_context=True, use_memory=True,
    )
    fusion_probs = fusion.predict_stream(
        test, use_fusion=True, use_memory=False,
    )
    fusion_memory_config = VerifiedMemoryConfig(
        k=16, temperature=0.1, stride=8,
        similarity_threshold=gate_fusion["similarity_threshold"],
        confidence_threshold=gate_fusion["confidence_threshold"],
        weight=gate_fusion["weight"],
    )
    posthoc_memory_config = wrapper.memory.config
    wrapper.memory.config = fusion_memory_config
    fusion_both = fusion.predict_stream(
        test, use_fusion=True, use_memory=True,
    )
    wrapper.memory.config = posthoc_memory_config
    # Base memory-only stats for diagnostics (independent of gate).
    _, test_hidden = wrapper.sequence_logits_hidden(test)
    _, sim, gap, conf = wrapper.memory.retrieve(test_hidden)
    active = wrapper.memory.active_mask(sim, conf)
    evaluation = {
        "baseline": metrics(baseline_probs, targets),
        "posthoc_context": metrics(posthoc_context, targets),
        "posthoc_context_memory": metrics(posthoc_both, targets),
        "learned_context_fusion": metrics(fusion_probs, targets),
        "learned_fusion_memory": metrics(fusion_both, targets),
        "memory_gate": {
            "active_fraction": float(np.mean(active)) if len(active) else 0.0,
            "active_tokens": int(active.sum()),
            "total_tokens": int(len(active)),
            "mean_similarity": float(np.mean(sim)) if len(sim) else 0.0,
            "mean_confidence": float(np.mean(conf)) if len(conf) else 0.0,
        },
    }
    roles = roles_for_rows(test_rows)
    breakdown = {
        "baseline": role_metrics(baseline_probs, targets, roles),
        "posthoc_context_memory": role_metrics(posthoc_both, targets, roles),
        "learned_context_fusion": role_metrics(fusion_probs, targets, roles),
        "learned_fusion_memory": role_metrics(fusion_both, targets, roles),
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
        fusion_ids = fusion.generate(
            prompt, length=length, temperature=0.75, top_k=32,
            rep_penalty=1.5, seed=seed + index,
            use_fusion=True, use_memory=True,
        )
        generation.append({
            "prompt": prompt,
            "baseline": model.encoder.decode_tokens(baseline_ids),
            "posthoc": model.encoder.decode_tokens(posthoc_ids),
            "learned_fusion": model.encoder.decode_tokens(fusion_ids),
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
        "fusion_last_loss": fusion.head.last_loss,
        "tuned": {
            "structural_weight": w_struct,
            "context_weight": w_context,
            "memory_gate_base": gate_base,
            "memory_gate_all": gate_all,
            "memory_gate_fusion": gate_fusion,
        },
        "evaluation": evaluation,
        "role_breakdown": breakdown,
        "generation": generation,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=6000)
    parser.add_argument("--val-pairs", type=int, default=300)
    parser.add_argument("--test-pairs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--vocab", type=int, default=768)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--fusion-epochs", type=int, default=3)
    parser.add_argument("--fusion-batch", type=int, default=512)
    parser.add_argument("--vector-dim", type=int, default=32)
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=4000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs,
        val_pairs=args.val_pairs, test_pairs=args.test_pairs,
        seed=args.seed, vocab_size=args.vocab, hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size,
        fusion_epochs=args.fusion_epochs, fusion_batch=args.fusion_batch,
        vector_dim=args.vector_dim, length=args.length,
        samples=args.samples, log_every=args.log_every,
    )
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
