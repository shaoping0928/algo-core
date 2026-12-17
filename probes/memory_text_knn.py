"""Real-text kNN memory probe on repository Markdown prose.

The corpus is cleaned Chinese prose from repository Markdown (fences, tables,
inline code and links removed).  A character-level model is trained on the
first part of the corpus; a memory graph stores (hidden/content key -> next
character) pairs from the training stream.  Held-out windows are scored with
the model-only distribution and with a cosine top-k memory mixture.

This mirrors probes/memory_code_knn.py, but on natural-language text.

Usage:
    python probes/memory_text_knn.py
    python probes/memory_text_knn.py --train-chars 100000 --stride 16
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
try:
    from probes.memory_code_knn import (  # noqa: E402
        hidden_stream, model_probs, report_scores,
        normalize_rows,
    )
except ImportError:  # direct script execution
    from memory_code_knn import (  # noqa: E402
        hidden_stream, model_probs, report_scores,
        normalize_rows,
    )


SKIP = {".git", ".venv", "results", "__pycache__"}
FENCE = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`]*`")
LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
HTML = re.compile(r"<[^>]+>")
MARK = re.compile(r"[*_>#]")
CN = re.compile(r"[\u4e00-\u9fff]")


def clean_markdown(root: Path) -> str:
    files = [
        path for path in root.rglob("*.md")
        if not (set(path.parts) & SKIP)
    ]
    files.sort(key=lambda path: str(path))
    lines = []
    for path in files:
        text = path.read_text(encoding="utf8", errors="replace")
        text = FENCE.sub("", text)
        text = INLINE_CODE.sub("", text)
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("|") or line.count("|") >= 3:
                continue
            line = re.sub(r"^#+\s*", "", line)
            line = re.sub(r"^[-*+]\s+", "", line)
            line = re.sub(r"^\d+\.\s+", "", line)
            line = LINK.sub(r"\1", line)
            line = HTML.sub("", line)
            line = MARK.sub("", line)
            if len(CN.findall(line)) < 10:
                continue
            if line.count("/") + line.count("_") + line.count("=") > max(
                3, len(CN.findall(line)) // 6,
            ):
                continue
            lines.append(line)
    return "\n".join(lines)


def build_data(text: str, train_chars: int, vocab_size: int):
    characters = list(text)
    if len(characters) < train_chars + 20000:
        raise ValueError("not enough characters")
    train = characters[:train_chars]
    vocab = ["<UNK>"] + [
        token for token, _ in Counter(train).most_common(vocab_size - 1)
    ]
    ids = {token: index for index, token in enumerate(vocab)}
    encoded = np.asarray(
        [ids.get(token, 0) for token in characters], dtype=np.int32,
    )
    dev = [
        encoded[start:start + 1024]
        for start in (train_chars, train_chars + 8000,
                      train_chars + 16000)
    ]
    return vocab, encoded[:train_chars], dev, len(characters)


def content_keys_at(stream, positions, window: int, vocab_size: int):
    keys = np.zeros((len(positions), vocab_size), dtype=np.float32)
    for row, position in enumerate(positions):
        start = max(int(position) - window + 1, 0)
        for token in stream[start:int(position) + 1]:
            keys[row, int(token)] += 1.0
    return normalize_rows(keys)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_ROOT, help="repository root")
    parser.add_argument("--train-chars", type=int, default=120000)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--content-window", type=int, default=8)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()

    text = clean_markdown(args.root)
    vocab, train, dev, total = build_data(
        text, args.train_chars, args.vocab,
    )
    print(
        "corpus chars=%d train=%d vocab=%d" % (
            total, len(train), len(vocab),
        )
    )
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
    positions = [i for i in range(0, len(targets_train), args.stride)
                 if targets_train[i] > 0]
    content_train = content_keys_at(
        train, positions, args.content_window, len(vocab),
    )
    graph = MemoryGraph()
    for row, position in enumerate(positions):
        graph.add(
            "char",
            keys=MemoryKeys(
                hidden=hidden_train[position], content=content_train[row],
            ),
            value={"next_token": int(targets_train[position])},
            stats=MemoryStats(count=1, support=1.0),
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
        content_parts.append(content_keys_at(
            stream, range(len(hidden)), args.content_window, len(vocab),
        ))
    probs_model = np.concatenate(probs_parts, axis=0)
    targets = np.concatenate(target_parts, axis=0)
    hidden_dev = np.concatenate(hidden_parts, axis=0)
    content_dev = np.concatenate(content_parts, axis=0)
    print("dev windows=%d" % len(dev))
    report_scores(graph, probs_model, targets, hidden_dev, content_dev,
                  args.k, args.temperature)


if __name__ == "__main__":
    main()
