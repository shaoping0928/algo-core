"""Real-code line-completion probe with memory-augmented next-token prediction.

The model and memory are trained on ``core/arch/*.py``.  Held-out lines of
5-24 tokens are completed from the previous 32 tokens with greedy decoding.
Baseline uses the model distribution; memory mixes the model with a kNN
next-token distribution from the same MemoryNode keys used by
``memory_code_knn.py``.

Metrics:

* exact line match;
* token accuracy of the generated line;
* teacher-forced top-1/top-5 on the target line;
* tokenize / ast success of prompt + generated text.

This is a small-model probe, so exact match is expected to be low.  The
relative baseline-vs-memory change is the signal.

Usage:
    python probes/memory_code_completion.py
    python probes/memory_code_completion.py --lines 20 --train-tokens 80000
"""
from __future__ import annotations

import argparse
import ast
import io
import sys
import tokenize as py_tokenize
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from probes.memory_code_knn import (  # noqa: E402
        build_data, build_graph, content_keys, hidden_stream, key_matrix,
        memory_distribution, model_probs, tokenize,
    )
except ImportError:  # direct script execution
    from memory_code_knn import (  # noqa: E402
        build_data, build_graph, content_keys, hidden_stream, key_matrix,
        memory_distribution, model_probs, tokenize,
    )
from core.arch import build_symbol_world  # noqa: E402


def softmax(logits):
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def collect_lines(model, dev, prompt_len=32, min_len=5, max_len=24):
    lines = []
    for stream in dev:
        start = 0
        for index, token_id in enumerate(stream):
            if "\n" not in model.encoder.itos[int(token_id)]:
                continue
            segment = stream[start:index + 1]
            if (
                min_len <= len(segment) <= max_len
                and start >= prompt_len
                and np.all(segment != 0)
            ):
                lines.append((
                    stream[start - prompt_len:start].copy(), segment.copy(),
                ))
            start = index + 1
    return lines


def generate(
    model, prompt, steps, keys, memory_targets, vocab_size,
    lam, k, temperature,
):
    state = None
    x, state = model._rollout_circuit_window_cpu(
        np.asarray(prompt, dtype=np.int32)[None], state,
    )
    generated = []
    for _ in range(steps):
        logits = model._batch_logits(x[0, -1:])[0]
        probs = softmax(logits)
        if lam > 0.0:
            hidden, _ = model._hidden(x[0, -1:])
            memory = memory_distribution(
                hidden, keys, memory_targets, vocab_size, k, temperature,
            )[0]
            probs = (1.0 - lam) * probs + lam * memory
        token = int(np.argmax(probs))
        generated.append(token)
        x, state = model._rollout_circuit_window_cpu(
            np.asarray([[token]], dtype=np.int32), state,
        )
    return generated


def teacher_forced(
    model, ids, start, length, keys, memory_targets, vocab_size,
    lam, k, temperature,
):
    probs_model = model_probs(model, np.asarray(ids, dtype=np.int32))
    hidden = hidden_stream(model, np.asarray(ids, dtype=np.int32))
    probs_memory = memory_distribution(
        hidden, keys, memory_targets, vocab_size, k, temperature,
    )
    probs = (1.0 - lam) * probs_model + lam * probs_memory
    positions = np.arange(start - 1, start - 1 + length)
    targets = np.asarray(ids, dtype=np.int32)[start:start + length]
    rows = probs[positions]
    top1 = float(np.mean(rows.argmax(axis=1) == targets))
    top5_index = np.argsort(-rows, axis=1)[:, :5]
    top5 = float(np.mean(
        np.any(top5_index == targets[:, None], axis=1),
    ))
    return top1, top5


def syntax_ok(text):
    text = text.replace("<UNK>", "x")
    try:
        list(py_tokenize.generate_tokens(io.StringIO(text).readline))
        tokenize_ok = True
    except (py_tokenize.TokenError, IndentationError, SyntaxError):
        tokenize_ok = False
    try:
        ast.parse(text)
        ast_ok = True
    except SyntaxError:
        ast_ok = False
    return tokenize_ok, ast_ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_ROOT, help="repository root")
    parser.add_argument("--train-tokens", type=int, default=120000)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--lines", type=int, default=40)
    parser.add_argument("--prompt", type=int, default=32)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--lambda", dest="lam", type=float, default=0.4)
    parser.add_argument("--samples", type=int, default=0)
    args = parser.parse_args()

    vocab, train, dev, total = build_data(
        args.root, args.train_tokens, args.vocab,
    )
    print("tokens=%d train=%d vocab=%d" % (total, len(train), len(vocab)))
    model = build_symbol_world(
        vocab, hidden_dim=args.hidden, batch_size=256, seed=args.seed,
        propagation="conditional",
    )
    for _ in range(args.epochs):
        model.fit_stream(
            train, epochs=1, stream_chunks=32, window_steps=128,
        )

    hidden_train = hidden_stream(model, train)
    targets_train = train[1:1 + len(hidden_train)]
    content_train = content_keys(train, 8, len(vocab))[:len(hidden_train)]
    graph = build_graph(
        hidden_train, content_train, targets_train, args.stride,
    )
    keys, memory_targets = key_matrix(graph, "hidden")
    print("memory nodes=%d" % len(keys))

    lines = collect_lines(
        model, dev, prompt_len=args.prompt,
    )[:args.lines]
    print("lines=%d" % len(lines))
    if not lines:
        return

    rows = {
        "baseline": [0, 0.0, 0.0, 0.0, 0, 0],
        "memory": [0, 0.0, 0.0, 0.0, 0, 0],
    }
    samples = []
    for prompt, target in lines:
        ids = np.concatenate([prompt, target])
        start = len(prompt)
        decoded = {}
        for name, lam in (("baseline", 0.0), ("memory", args.lam)):
            generated = generate(
                model, prompt, len(target), keys, memory_targets,
                len(vocab), lam, args.k, args.temperature,
            )
            exact = int(generated == target.tolist())
            token_acc = float(np.mean(
                np.asarray(generated) == target,
            ))
            top1, top5 = teacher_forced(
                model, ids, start, len(target), keys, memory_targets,
                len(vocab), lam, args.k, args.temperature,
            )
            prompt_text = model.encoder.decode_tokens(prompt)
            generated_text = model.encoder.decode_tokens(generated)
            decoded[name] = generated_text
            tokenize_ok, ast_ok = syntax_ok(prompt_text + generated_text)
            row = rows[name]
            row[0] += exact
            row[1] += token_acc
            row[2] += top1
            row[3] += top5
            row[4] += int(tokenize_ok)
            row[5] += int(ast_ok)
        if len(samples) < args.samples:
            samples.append({
                "prompt": model.encoder.decode_tokens(prompt),
                "target": model.encoder.decode_tokens(target),
                "baseline": decoded["baseline"],
                "memory": decoded["memory"],
            })

    total_lines = len(lines)
    print("%-8s %-6s %-9s %-6s %-6s %-11s %-6s" % (
        "method", "exact", "token_acc", "top1", "top5",
        "tokenize", "ast",
    ))
    for name, row in rows.items():
        print("%-8s %-6.3f %-9.3f %-6.3f %-6.3f %-11.3f %-6.3f" % (
            name, row[0] / total_lines, row[1] / total_lines,
            row[2] / total_lines, row[3] / total_lines,
            row[4] / total_lines, row[5] / total_lines,
        ))
    for index, sample in enumerate(samples, 1):
        print("--- sample %d ---" % index)
        print("prompt  :", sample["prompt"])
        print("target  :", sample["target"])
        print("baseline:", sample["baseline"])
        print("memory  :", sample["memory"])


if __name__ == "__main__":
    main()
