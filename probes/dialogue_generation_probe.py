"""Train the symbol model on a clean Chinese question-answer corpus and test
open-ended continuation from held-out questions.

The dataset is JSONL with ``question`` and ``answer`` fields (for example the
qiaojiedongfeng conversational dataset).  Each pair is rendered as:

    问：<question>
    答：<answer>

A character-level SymbolWorldModel is trained on a deterministic subset (or
all pairs) and sampled from held-out question prompts.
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


def load_pairs(path: Path):
    pairs = []
    bad = 0
    with path.open(encoding="utf8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            question = row.get("question") if isinstance(row, dict) else None
            answer = row.get("answer") if isinstance(row, dict) else None
            if not isinstance(question, str) or not isinstance(answer, str):
                bad += 1
                continue
            if question and answer:
                pairs.append((question, answer))
            else:
                bad += 1
    return pairs, bad


def format_pair(question: str, answer: str) -> str:
    return f"问：{question}\n答：{answer}\n"


def run(
    data: Path,
    *,
    train_pairs: int = 5000,
    seed: int = 7,
    vocab_size: int = 512,
    hidden: int = 128,
    epochs: int = 2,
    batch_size: int = 256,
    length: int = 140,
    temperature: float = 0.75,
    top_k: int = 32,
    rep_penalty: float = 1.5,
    prompts=None,
    log_every: int = 1000,
):
    pairs, bad = load_pairs(data)
    if not pairs:
        raise ValueError("no valid question-answer pairs")
    rng = random.Random(seed)
    if train_pairs <= 0 or train_pairs > len(pairs):
        train_pairs = len(pairs)
    chosen = sorted(rng.sample(range(len(pairs)), train_pairs))
    chosen_set = set(chosen)
    train_rows = [pairs[index] for index in chosen]
    text = "".join(format_pair(question, answer) for question, answer in train_rows)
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
    if prompts is None:
        heldout = [
            pairs[index] for index in range(len(pairs))
            if index not in chosen_set
        ]
        sample_count = min(3, len(heldout))
        selected = rng.sample(heldout, sample_count) if sample_count else []
        prompts = [f"问：{question}\n答：" for question, _ in selected]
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
            "text": model.encoder.decode_tokens(generated),
            "continuation": prompt + model.encoder.decode_tokens(generated),
        })
    return {
        "data": str(data),
        "pairs_total": len(pairs),
        "pairs_train": len(train_rows),
        "bad_rows": bad,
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
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--length", type=int, default=140)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--rep-penalty", type=float, default=1.5)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run(
        args.data, train_pairs=args.train_pairs, seed=args.seed,
        vocab_size=args.vocab, hidden=args.hidden, epochs=args.epochs,
        batch_size=args.batch_size, length=args.length,
        temperature=args.temperature, top_k=args.top_k,
        rep_penalty=args.rep_penalty, log_every=args.log_every,
    )
    print(
        f"pairs_train={result['pairs_train']}/{result['pairs_total']} "
        f"chars={result['corpus_chars']} vocab={result['vocab']} "
        f"train_seconds={result['train_seconds']}",
        flush=True,
    )
    for index, sample in enumerate(result["samples"], 1):
        print(f"=== sample {index} (seed={sample['seed']}) ===")
        print(sample["continuation"])
        print()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
