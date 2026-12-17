"""Train the symbol world model on all project Python files and inspect
longer sampled code generations.

This probe focuses on the content of generated code, not held-out exact
line matching.  All repository ``*.py`` files (excluding environment and
result directories) are tokenized into one stream; the model is then queried
with short code prompts and open-loop sampling.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import build_symbol_world  # noqa: E402
from probes.memory_code_knn import tokenize  # noqa: E402

EXCLUDE = {".venv", ".git", "results", "__pycache__"}

DEFAULT_PROMPTS = (
    "from __future__ import annotations\n\n",
    "def __init__(self, config):\n        self.config = config\n",
    "import numpy as np\n\n\ndef ",
)


def collect_tokens(root: Path):
    files = sorted(
        (
            path for path in root.rglob("*.py")
            if not (set(path.parts) & EXCLUDE)
        ),
        key=lambda path: str(path),
    )
    tokens: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf8", errors="replace")
        tokens.extend(tokenize(text))
    return files, tokens


def encode_tokens(vocab, tokens):
    ids = {token: index for index, token in enumerate(vocab)}
    return np.asarray([ids.get(token, 0) for token in tokens], dtype=np.int32)


def run(
    root: Path = _ROOT,
    *,
    vocab_size: int = 512,
    hidden: int = 64,
    epochs: int = 1,
    batch_size: int = 512,
    seed: int = 7,
    length: int = 320,
    temperature: float = 0.7,
    top_k: int = 16,
    rep_penalty: float = 1.25,
    prompts=DEFAULT_PROMPTS,
    log_every: int = 1000,
):
    files, tokens = collect_tokens(root)
    if len(tokens) < 100:
        raise ValueError("not enough code tokens")
    counts = Counter(tokens)
    vocab = ["<UNK>"] + [
        token for token, _ in counts.most_common(vocab_size - 1)
    ]
    encoded = encode_tokens(vocab, tokens)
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
    for index, prompt_text in enumerate(prompts):
        prompt_ids = [
            model.encoder.symbol_id(token)
            for token in tokenize(prompt_text)
        ]
        generated = model.generate(
            prompt_ids,
            length=length,
            temperature=temperature,
            top_k=top_k,
            rep_penalty=rep_penalty,
            seed=seed + 101 * index,
        )
        text = model.encoder.decode_tokens(generated)
        samples.append({
            "prompt": prompt_text,
            "seed": seed + 101 * index,
            "tokens": len(generated),
            "text": text,
        })
    return {
        "files": len(files),
        "corpus_tokens": len(tokens),
        "unique_tokens": len(counts),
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
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--length", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--rep-penalty", type=float, default=1.25)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.root, vocab_size=args.vocab, hidden=args.hidden,
        epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
        length=args.length, temperature=args.temperature,
        top_k=args.top_k, rep_penalty=args.rep_penalty,
        log_every=args.log_every,
    )
    print(
        f"files={result['files']} tokens={result['corpus_tokens']} "
        f"vocab={result['vocab']} train_seconds={result['train_seconds']}",
        flush=True,
    )
    for index, sample in enumerate(result["samples"], 1):
        print(f"=== sample {index} (seed={sample['seed']}) ===")
        print(sample["prompt"], end="")
        print(sample["text"])
        print()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
