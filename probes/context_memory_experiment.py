"""Ablation experiment: base symbol model vs generic context features and
gated long-range memory on the clean Chinese dialogue corpus.

Variants under frozen test evaluation:

* baseline: trained SymbolWorldModel only;
* context_features: multi-order suffix + structural context feature model;
* fixed_memory: base model mixed with hidden-key kNN memory at lambda=0.2;
* gated_memory: memory used only when validation-tuned similarity/consensus
  thresholds pass;
* context + gated_memory: combination of both enhancements.

Only true-label probabilities are used for validation hyperparameter search;
test predictions are evaluated once after freezing the choices.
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

from core.arch import build_symbol_world  # noqa: E402
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)
from probes.memory_code_knn import (  # noqa: E402
    hidden_stream, model_probs, normalize_rows,
)


def split_pairs(pairs, train_n, val_n, test_n, seed):
    rng = random.Random(seed)
    total = min(train_n + val_n + test_n, len(pairs))
    indices = rng.sample(range(len(pairs)), total)
    train = [pairs[i] for i in indices[:train_n]]
    val = [pairs[i] for i in indices[train_n:train_n + val_n]]
    test = [
        pairs[i] for i in indices[train_n + val_n:train_n + val_n + test_n]
    ]
    return train, val, test


def encode_rows(pairs, max_len=2800):
    rows = []
    ids = {}
    vocab = None
    for question, answer in pairs:
        text = format_pair(question, answer)
        rows.extend(text)
    return rows


def build_vocab(train_chars, vocab_size):
    counts = Counter(train_chars)
    vocab = ["<UNK>"] + [
        token for token, _ in counts.most_common(vocab_size - 1)
    ]
    ids = {token: index for index, token in enumerate(vocab)}
    return vocab, ids


class SuffixContextModel:
    def __init__(self, orders=(1, 2, 3, 4, 6), vocab_size=512, alpha=0.2):
        self.orders = tuple(sorted(orders))
        self.vocab_size = int(vocab_size)
        self.alpha = float(alpha)
        self.tables = {order: {} for order in self.orders}

    def fit(self, stream):
        stream = np.asarray(stream, dtype=np.int64)
        for index in range(1, len(stream)):
            target = int(stream[index])
            if target <= 0:
                continue
            for order in self.orders:
                if index < order:
                    continue
                key = tuple(int(x) for x in stream[index - order:index])
                counts = self.tables[order].get(key)
                if counts is None:
                    counts = {}
                    self.tables[order][key] = counts
                counts[target] = counts.get(target, 0) + 1
        return self

    def distribution(self, stream, position):
        """Distribution for target stream[position + 1]."""
        p = np.full(self.vocab_size, 1.0 / self.vocab_size, dtype=np.float64)
        for order in self.orders:
            if position + 1 < order:
                continue
            key = tuple(
                int(x) for x in stream[position + 1 - order:position + 1]
            )
            counts = self.tables[order].get(key)
            if not counts:
                continue
            total = sum(counts.values())
            next_p = self.alpha * p
            for token, count in counts.items():
                next_p[token] += count
            next_p /= total + self.alpha
            p = next_p
        return p


def _symbol_category(char):
    if char == "\n":
        return "nl"
    if char.isspace():
        return "space"
    code = ord(char)
    if 0x4E00 <= code <= 0x9FFF:
        return "han"
    if char.isdigit():
        return "digit"
    if char.isalpha():
        return "latin"
    if char in "，。！？；：、,.!?;:\"'“”‘’()（）[]{}":
        return "punct"
    return "other"


class StructuralContextModel:
    """Generic local structural descriptors independent of task names."""

    def __init__(self, vocab, vocab_size=512, alpha=1.0):
        self.vocab = list(vocab)
        self.vocab_size = int(vocab_size)
        self.alpha = float(alpha)
        self.counts = {}
        self.category_cache = {}

    def _category(self, token):
        token = int(token)
        value = self.category_cache.get(token)
        if value is None:
            char = self.vocab[token] if 0 <= token < len(self.vocab) else ""
            value = _symbol_category(char) if len(char) == 1 else "unk"
            self.category_cache[token] = value
        return value

    def _descriptor(self, stream, position):
        token = int(stream[position])
        prev = int(stream[position - 1]) if position > 0 else 0
        run = 1
        while (
            position - run >= 0
            and int(stream[position - run]) == token
            and run < 3
        ):
            run += 1
        line_pos = 0
        scan = position
        while scan >= 0 and line_pos < 24:
            if int(stream[scan]) == 0:
                break
            char = (
                self.vocab[int(stream[scan])]
                if int(stream[scan]) < len(self.vocab) else ""
            )
            if char == "\n":
                break
            line_pos += 1
            scan -= 1
        return (
            self._category(token),
            self._category(prev),
            line_pos // 4,
            min(run, 3),
        )

    def fit(self, stream):
        stream = np.asarray(stream, dtype=np.int64)
        for position in range(0, len(stream) - 1):
            target = int(stream[position + 1])
            if target <= 0:
                continue
            key = self._descriptor(stream, position)
            counts = self.counts.get(key)
            if counts is None:
                counts = {}
                self.counts[key] = counts
            counts[target] = counts.get(target, 0) + 1
        return self

    def distribution(self, stream, position):
        key = self._descriptor(stream, position)
        counts = self.counts.get(key)
        p = np.full(
            self.vocab_size, self.alpha / self.vocab_size, dtype=np.float64,
        )
        if counts:
            for token, count in counts.items():
                p[token] += count
            p /= p.sum()
        return p


def context_probabilities(stream, suffix_model, struct_model):
    n = max(len(stream) - 1, 0)
    suffix = np.empty((n, suffix_model.vocab_size), dtype=np.float32)
    struct = np.empty_like(suffix)
    for position in range(n):
        suffix[position] = suffix_model.distribution(stream, position)
        struct[position] = struct_model.distribution(stream, position)
    return suffix, struct


def build_memory_keys(model, train, stride=8):
    hidden = hidden_stream(model, train)
    targets = train[1:1 + len(hidden)]
    positions = [
        index for index in range(0, len(targets), stride)
        if targets[index] > 0
    ]
    keys = normalize_rows(hidden[positions])
    mem_targets = targets[positions]
    return keys, mem_targets


def retrieve_memory(
    query, keys, targets, vocab_size, k=16, temperature=0.1, batch=256,
):
    query = normalize_rows(query)
    k = min(int(k), len(keys))
    out = np.zeros((len(query), vocab_size), dtype=np.float32)
    top_similarity = np.zeros(len(query), dtype=np.float32)
    score_gap = np.zeros(len(query), dtype=np.float32)
    for start in range(0, len(query), batch):
        stop = min(start + batch, len(query))
        scores = query[start:stop] @ keys.T
        top = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        top_scores = np.take_along_axis(top_scores, order, axis=1)
        top_similarity[start:stop] = top_scores[:, 0]
        if k > 1:
            score_gap[start:stop] = top_scores[:, 0] - top_scores[:, 1]
        weights = np.exp(
            (top_scores - top_scores[:, :1]) / max(temperature, 1e-6)
        )
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        rows = np.repeat(np.arange(start, stop), k)
        cols = targets[top].reshape(-1)
        np.add.at(out, (rows, cols), weights.reshape(-1))
    confidence = out.max(axis=1) - np.partition(out, -2, axis=1)[:, -2]
    return out, top_similarity, score_gap, confidence.astype(np.float32)


def true_probs(probs, targets):
    valid = targets > 0
    out = np.ones(len(targets), dtype=np.float64)
    rows = np.nonzero(valid)[0]
    out[rows] = probs[rows, targets[rows]]
    return out, valid


def nll_from_true(values, valid):
    if not np.any(valid):
        return float("inf")
    return float(-np.mean(np.log(np.maximum(values[valid], 1e-12))))


def metrics(probs, targets):
    valid = targets > 0
    if not np.any(valid):
        return {"nll": float("nan"), "top1": 0.0, "tokens": 0}
    p = probs[valid]
    t = targets[valid]
    rows = np.arange(len(t))
    nll = float(-np.mean(np.log(np.maximum(p[rows, t], 1e-12))))
    top1 = float(np.mean(p.argmax(axis=1) == t))
    return {"nll": nll, "top1": top1, "tokens": int(len(t))}


def mix_probs(base, other, weight):
    return (
        (1.0 - weight) * base.astype(np.float64)
        + weight * other.astype(np.float64)
    )


def apply_memory(
    base, memory, top_similarity, confidence,
    sim_threshold, conf_threshold, weight,
):
    probs = base.astype(np.float64).copy()
    active = (
        (top_similarity >= sim_threshold)
        & (confidence >= conf_threshold)
    )
    if np.any(active):
        probs[active] = (
            (1.0 - weight) * probs[active]
            + weight * memory[active].astype(np.float64)
        )
    return probs, active


def tune_weight(base_true, other_true, valid):
    best_weight = 0.0
    best_score = nll_from_true(base_true, valid)
    for step in range(1, 21):
        weight = step * 0.05
        score = nll_from_true(
            (1.0 - weight) * base_true + weight * other_true, valid,
        )
        if score < best_score:
            best_weight = weight
            best_score = score
    return best_weight, best_score


def tune_memory_gate(base_true, memory_true, top_similarity, confidence, valid):
    best = {
        "sim_threshold": 0.0,
        "conf_threshold": 0.0,
        "weight": 0.0,
        "nll": nll_from_true(base_true, valid),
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
                score = nll_from_true(values, valid)
                if score < best["nll"]:
                    best = {
                        "sim_threshold": sim_threshold,
                        "conf_threshold": conf_threshold,
                        "weight": weight,
                        "nll": score,
                    }
    return best


def stream_for_pairs(pairs, ids):
    chars = []
    for question, answer in pairs:
        chars.extend(format_pair(question, answer))
    return np.asarray([ids.get(ch, 0) for ch in chars], dtype=np.int32)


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
    orders=(1, 2, 3, 4, 6),
    memory_stride: int = 8,
    memory_k: int = 16,
    memory_temperature: float = 0.1,
    log_every: int = 1000,
):
    pairs, bad = load_pairs(data)
    train_pairs_rows, val_rows, test_rows = split_pairs(
        pairs, train_pairs, val_pairs, test_pairs, seed,
    )
    train_chars = []
    for question, answer in train_pairs_rows:
        train_chars.extend(format_pair(question, answer))
    vocab, ids = build_vocab(train_chars, vocab_size)
    train = np.asarray(
        [ids.get(ch, 0) for ch in train_chars], dtype=np.int32,
    )
    val = stream_for_pairs(val_rows, ids)
    test = stream_for_pairs(test_rows, ids)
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

    suffix_model = SuffixContextModel(
        orders=orders, vocab_size=len(vocab),
    ).fit(train)
    struct_model = StructuralContextModel(
        vocab, vocab_size=len(vocab),
    ).fit(train)
    keys, memory_targets = build_memory_keys(
        model, train, stride=memory_stride,
    )

    def split_arrays(stream):
        base = model_probs(model, stream).astype(np.float32)
        targets = stream[1:1 + len(base)]
        hidden_states = hidden_stream(model, stream)
        suffix, struct = context_probabilities(
            stream, suffix_model, struct_model,
        )
        memory, top_sim, gap, conf = retrieve_memory(
            hidden_states, keys, memory_targets, len(vocab),
            k=memory_k, temperature=memory_temperature,
        )
        return base, targets, suffix, struct, memory, top_sim, gap, conf

    # Validation: tune weights and memory gate using true-label likelihood.
    (v_base, v_targets, v_suffix, v_struct, v_mem,
     v_sim, v_gap, v_conf) = split_arrays(val)
    base_true, v_valid = true_probs(v_base, v_targets)
    suffix_true, _ = true_probs(v_suffix, v_targets)
    struct_true, _ = true_probs(v_struct, v_targets)
    mem_true, _ = true_probs(v_mem, v_targets)
    w_struct, _ = tune_weight(suffix_true, struct_true, v_valid)
    ctx_true = (1.0 - w_struct) * suffix_true + w_struct * struct_true
    w_ctx, _ = tune_weight(base_true, ctx_true, v_valid)
    combined_true = (1.0 - w_ctx) * base_true + w_ctx * ctx_true
    gate_base = tune_memory_gate(
        base_true, mem_true, v_sim, v_conf, v_valid,
    )
    gate_all = tune_memory_gate(
        combined_true, mem_true, v_sim, v_conf, v_valid,
    )
    del v_base, v_suffix, v_struct, v_mem
    del base_true, suffix_true, struct_true, mem_true, ctx_true, combined_true

    # Test: apply frozen choices once.
    (t_base, t_targets, t_suffix, t_struct, t_mem,
     t_sim, t_gap, t_conf) = split_arrays(test)
    t_ctx = (
        (1.0 - w_struct) * t_suffix.astype(np.float64)
        + w_struct * t_struct.astype(np.float64)
    ).astype(np.float32)
    t_base_ctx = mix_probs(t_base, t_ctx, w_ctx).astype(np.float32)
    t_fixed_mem = mix_probs(t_base, t_mem, 0.2).astype(np.float32)
    t_gated_mem, _ = apply_memory(
        t_base, t_mem, t_sim, t_conf,
        gate_base["sim_threshold"], gate_base["conf_threshold"],
        gate_base["weight"],
    )
    t_ctx_gated_mem, _ = apply_memory(
        t_base_ctx, t_mem, t_sim, t_conf,
        gate_all["sim_threshold"], gate_all["conf_threshold"],
        gate_all["weight"],
    )

    results = {
        "baseline": metrics(t_base, t_targets),
        "context_features": metrics(t_ctx, t_targets),
        "base_plus_context": metrics(t_base_ctx, t_targets),
        "base_plus_fixed_memory": metrics(t_fixed_mem, t_targets),
        "base_plus_gated_memory": metrics(
            t_gated_mem.astype(np.float32), t_targets,
        ),
        "base_plus_context_gated_memory": metrics(
            t_ctx_gated_mem.astype(np.float32), t_targets,
        ),
    }
    return {
        "data": str(data),
        "pairs_train": len(train_pairs_rows),
        "pairs_val": len(val_rows),
        "pairs_test": len(test_rows),
        "bad_rows": bad,
        "corpus_chars": len(train),
        "vocab": len(vocab),
        "hidden": hidden,
        "epochs": epochs,
        "train_seconds": round(train_seconds, 2),
        "memory_nodes": int(len(memory_targets)),
        "orders": list(orders),
        "tuned": {
            "w_struct": w_struct,
            "w_context": w_ctx,
            "memory_gate_base": gate_base,
            "memory_gate_all": gate_all,
        },
        "test": results,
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
    parser.add_argument("--orders", nargs="+", type=int, default=[1, 2, 3, 4, 6])
    parser.add_argument("--memory-stride", type=int, default=8)
    parser.add_argument("--memory-k", type=int, default=16)
    parser.add_argument("--memory-temperature", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs,
        val_pairs=args.val_pairs, test_pairs=args.test_pairs,
        seed=args.seed, vocab_size=args.vocab, hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size,
        orders=tuple(args.orders), memory_stride=args.memory_stride,
        memory_k=args.memory_k,
        memory_temperature=args.memory_temperature,
        log_every=args.log_every,
    )
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
