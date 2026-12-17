"""Train the symbol world model on repository Markdown prose and inspect
longer Chinese-language continuations.

The cleaned corpus comes from ``probes/memory_text_knn.clean_markdown``.
Characters are used as symbols; generation is open-loop sampling from short
text prompts.  The focus is the content of the continuation, not matching a
particular held-out target.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import build_symbol_world  # noqa: E402
from probes.memory_text_knn import clean_markdown  # noqa: E402

DEFAULT_PROMPTS = (
    "新架构正在验证系统如何从真实经历中学习",
    "记忆树中的节点保存",
    "实验结果表明，",
)

_CN = re.compile(r"[\u4e00-\u9fff]")
_ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")
_CN_PUNCT = "，。；：、！？《》“”‘’（）—…"


def clean_chinese_prose(root: Path = _ROOT) -> str:
    """Keep only Chinese-heavy sentences with Chinese punctuation."""
    text = clean_markdown(root)
    lines = []
    for line in text.splitlines():
        cn = len(_CN.findall(line))
        ascii_alnum = len(_ASCII_ALNUM.findall(line))
        if cn < 10 or ascii_alnum > max(0, int(cn * 0.08)):
            continue
        cleaned = "".join(
            ch for ch in line if _CN.match(ch) or ch in _CN_PUNCT
        )
        if len(_CN.findall(cleaned)) >= 10:
            lines.append(cleaned)
    return "\n".join(lines)


def run(
    root: Path = _ROOT,
    *,
    corpus: str = "markdown",
    vocab_size: int = 512,
    hidden: int = 64,
    epochs: int = 2,
    batch_size: int = 512,
    seed: int = 7,
    length: int = 240,
    temperature: float = 0.8,
    top_k: int = 32,
    rep_penalty: float = 1.5,
    prompts=DEFAULT_PROMPTS,
    log_every: int = 1000,
):
    if corpus == "clean_chinese":
        text = clean_chinese_prose(root)
    elif corpus == "markdown":
        text = clean_markdown(root)
    else:
        raise ValueError(f"unknown corpus: {corpus}")
    if len(text) < 100:
        raise ValueError("not enough Markdown prose")
    counts = Counter(text)
    vocab = ["<UNK>"] + [
        token for token, _ in counts.most_common(vocab_size - 1)
    ]
    ids = {token: index for index, token in enumerate(vocab)}
    encoded = np.asarray([ids.get(ch, 0) for ch in text], dtype=np.int32)
    model = build_symbol_world(
        vocab, hidden_dim=hidden, batch_size=batch_size,
        seed=seed, propagation="conditional",
    )
    started = time.time()
    model.fit_stream(
        encoded, epochs=epochs, stream_chunks=32, window_steps=128,
        log_every=log_every,
    )
    train_seconds = time.time() - started

    samples = []
    for index, prompt in enumerate(prompts):
        prompt_ids = [model.encoder.symbol_id(ch) for ch in prompt]
        generated = model.generate(
            prompt_ids,
            length=length,
            temperature=temperature,
            top_k=top_k,
            rep_penalty=rep_penalty,
            seed=seed + 101 * index,
        )
        samples.append({
            "prompt": prompt,
            "seed": seed + 101 * index,
            "tokens": len(generated),
            "text": model.encoder.decode_tokens(generated),
        })
    return {
        "corpus": corpus,
        "corpus_chars": len(text),
        "unique_chars": len(counts),
        "vocab": len(vocab),
        "hidden": hidden,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "train_seconds": round(train_seconds, 2),
        "length": length,
        "temperature": temperature,
        "top_k": top_k,
        "rep_penalty": rep_penalty,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_ROOT)
    parser.add_argument(
        "--corpus", choices=("markdown", "clean_chinese"),
        default="markdown",
    )
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--length", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--rep-penalty", type=float, default=1.5)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.root, corpus=args.corpus, vocab_size=args.vocab,
        hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
        length=args.length, temperature=args.temperature,
        top_k=args.top_k, rep_penalty=args.rep_penalty,
        log_every=args.log_every,
    )
    print(
        f"chars={result['corpus_chars']} vocab={result['vocab']} "
        f"train_seconds={result['train_seconds']}",
        flush=True,
    )
    for index, sample in enumerate(result["samples"], 1):
        print(f"=== sample {index} (seed={sample['seed']}) ===")
        print(sample["prompt"] + sample["text"])
        print()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
