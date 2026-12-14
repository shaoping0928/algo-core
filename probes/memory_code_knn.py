"""Real-data kNN memory probe on repository code.

This is a real-code test of the memory idea, not a synthetic dialogue.  A
token-level model is trained on ``core/arch/*.py``; a memory graph stores
(hidden state or content key) -> next token pairs from the training stream.
At test time the model distribution is mixed with the retrieved token
distribution and NLL/top-1 are compared with the model-only baseline.

The datastore is intentionally a subset (stride) so the probe stays fast.  It
uses vectorised cosine retrieval over the same ``MemoryNode`` keys that
``MemoryGraph.query`` scores; the Python top-k loop is only for the experiment.

Usage:
    python probes/memory_code_knn.py
    python probes/memory_code_knn.py --train-tokens 80000 --stride 16
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import build_symbol_world  # noqa: E402
from core.arch.memory_nodes import (  # noqa: E402
    MemoryGraph, MemoryKeys, MemoryStats,
)


TOKEN_RE = re.compile(
    r"\s+|#[^\n]*|[A-Za-z_]\w*|\d+(?:\.\d*)?|"
    r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|"
    r"==|!=|<=|>=|:=|\*\*|//|<<|>>|->|\.\.\.|[^\s]"
)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def build_data(root: Path, train_tokens: int, vocab_size: int):
    files = sorted((root / "core" / "arch").rglob("*.py"))
    tokens: list[str] = []
    for path in files:
        tokens.extend(
            tokenize(path.read_text(encoding="utf8", errors="replace")),
        )
    if len(tokens) < train_tokens + 20000:
        raise ValueError("not enough tokens")
    train = tokens[:train_tokens]
    vocab = ["<UNK>"] + [
        token for token, _ in Counter(train).most_common(vocab_size - 1)
    ]
    ids = {token: index for index, token in enumerate(vocab)}
    encoded = np.asarray(
        [ids.get(token, 0) for token in tokens], dtype=np.int32,
    )
    dev = [
        encoded[start:start + 1024]
        for start in (train_tokens, train_tokens + 8000,
                      train_tokens + 16000)
    ]
    return vocab, encoded[:train_tokens], dev, len(tokens)


def hidden_stream(model, stream: np.ndarray, chunk: int = 512):
    state = None
    parts = []
    for start in range(0, len(stream) - 1, chunk):
        stop = min(start + chunk, len(stream) - 1)
        x, state = model._rollout_circuit_window_cpu(
            stream[None, start:stop], state,
        )
        hidden, _ = model._hidden(x[0])
        parts.append(hidden)
    return np.concatenate(parts, axis=0)


def model_probs(model, stream: np.ndarray, chunk: int = 512):
    state = None
    parts = []
    for start in range(0, len(stream) - 1, chunk):
        stop = min(start + chunk, len(stream) - 1)
        x, state = model._rollout_circuit_window_cpu(
            stream[None, start:stop], state,
        )
        logits = model._batch_logits(x[0])
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        parts.append(exp / exp.sum(axis=1, keepdims=True))
    return np.concatenate(parts, axis=0)


def content_keys(stream: np.ndarray, window: int, vocab_size: int):
    keys = np.zeros((len(stream), vocab_size), dtype=np.float32)
    for index in range(len(stream)):
        start = max(index - window + 1, 0)
        for token in stream[start:index + 1]:
            keys[index, int(token)] += 1.0
    return keys


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norm, 1e-12)


def build_graph(
    hidden: np.ndarray, content: np.ndarray, targets: np.ndarray,
    stride: int,
):
    graph = MemoryGraph()
    for index in range(0, len(targets), stride):
        if targets[index] == 0:
            continue
        graph.add(
            "token",
            keys=MemoryKeys(
                hidden=hidden[index], content=content[index],
            ),
            value={"next_token": int(targets[index])},
            stats=MemoryStats(count=1, support=1.0),
        )
    return graph


def key_matrix(graph: MemoryGraph, space: str):
    nodes = [node for node in graph.nodes if node.keys.get(space) is not None]
    if not nodes:
        raise ValueError("no known targets in memory")
    matrix = np.stack([node.keys.get(space) for node in nodes])
    targets = np.asarray(
        [int(node.value["next_token"]) for node in nodes], dtype=int,
    )
    return normalize_rows(matrix), targets


def memory_distribution(
    query: np.ndarray, keys: np.ndarray, targets: np.ndarray,
    vocab_size: int, k: int, temperature: float, batch: int = 256,
):
    k = min(int(k), len(keys))
    if k < 1:
        raise ValueError("positive k and non-empty memory required")
    query = normalize_rows(query)
    out = np.zeros((len(query), vocab_size), dtype=np.float64)
    for start in range(0, len(query), batch):
        stop = min(start + batch, len(query))
        scores = query[start:stop] @ keys.T
        top = np.argpartition(
            -scores, kth=k - 1, axis=1,
        )[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)
        top_scores = top_scores / max(float(temperature), 1e-6)
        top_scores = top_scores - top_scores.max(axis=1, keepdims=True)
        weights = np.exp(top_scores)
        weights = weights / weights.sum(axis=1, keepdims=True)
        np.add.at(
            out,
            (np.repeat(np.arange(start, stop), k), targets[top].reshape(-1)),
            weights.reshape(-1),
        )
    return out


def evaluate(
    probs_model: np.ndarray, probs_memory: np.ndarray,
    targets: np.ndarray, lambdas,
):
    """Match SymbolWorld evaluation: skip unknown labels, keep all logits."""
    valid = targets > 0
    if not valid.any():
        raise ValueError("no known evaluation targets")
    targets = targets[valid]
    probs_model = probs_model[valid]
    probs_memory = probs_memory[valid]
    rows = []
    vocab = probs_model.shape[1]
    smooth_memory = (
        (1.0 - 1e-6) * probs_memory
        + 1e-6 / vocab
    )
    for lam in lambdas:
        probs = (1.0 - lam) * probs_model + lam * smooth_memory
        nll = float(-np.log(
            np.maximum(probs[np.arange(len(targets)), targets], 1e-12),
        ).mean())
        top1 = float(np.mean(probs.argmax(axis=1) == targets))
        rows.append((lam, nll, top1))
    return rows


def report_scores(graph, probs_model, targets, hidden_dev, content_dev,
                  k, temperature):
    valid = targets > 0
    print("known=%d total=%d skipped_UNK=%d" % (
        valid.sum(), len(targets), (~valid).sum(),
    ))
    _, base_nll, base_top1 = evaluate(
        probs_model, np.zeros_like(probs_model), targets, [0.0],
    )[0]
    print("baseline nll=%.4f top1=%.3f" % (base_nll, base_top1))

    lambdas = (0.02, 0.05, 0.1, 0.2, 0.4)
    for space, query in (
        ("hidden", hidden_dev),
        ("content", content_dev),
    ):
        keys, memory_targets = key_matrix(graph, space)
        probs_memory = memory_distribution(
            query, keys, memory_targets, probs_model.shape[1],
            k, temperature,
        )
        memory_top1 = float(np.mean(
            probs_memory[valid].argmax(axis=1) == targets[valid],
        ))
        print("\nspace=%s memory_top1=%.3f" % (space, memory_top1))
        print("%-6s %-8s %-6s" % ("lambda", "nll", "top1"))
        for lam, nll, top1 in evaluate(
            probs_model, probs_memory, targets, lambdas,
        ):
            print("%-6.2f %-8.4f %-6.3f" % (lam, nll, top1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_ROOT, help="repository root")
    parser.add_argument("--train-tokens", type=int, default=120000)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--content-window", type=int, default=8)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.1)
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
    content_train = content_keys(train, args.content_window, len(vocab))
    content_train = content_train[:len(hidden_train)]
    graph = build_graph(
        hidden_train, content_train, targets_train, args.stride,
    )
    print("memory nodes=%d" % len(graph))

    probs_parts = []
    target_parts = []
    hidden_parts = []
    content_parts = []
    for stream in dev:
        probs = model_probs(model, stream)
        probs_parts.append(probs)
        target_parts.append(stream[1:1 + len(probs)])
        hidden = hidden_stream(model, stream)
        hidden_parts.append(hidden)
        content = content_keys(
            stream, args.content_window, len(vocab),
        )
        content_parts.append(content[:len(hidden)])
    probs_model = np.concatenate(probs_parts, axis=0)
    targets = np.concatenate(target_parts, axis=0)
    hidden_dev = np.concatenate(hidden_parts, axis=0)
    content_dev = np.concatenate(content_parts, axis=0)
    print("dev windows=%d" % len(dev))
    report_scores(graph, probs_model, targets, hidden_dev, content_dev,
                  args.k, args.temperature)


if __name__ == "__main__":
    main()
