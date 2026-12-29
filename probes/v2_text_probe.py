"""V2 (core/arch SymbolWorldModel) local-text binary next-char probe."""
from __future__ import annotations

import argparse
import json
import string
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from core.arch import build_symbol_world


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=128)
    args = ap.parse_args()

    text = Path(args.corpus).read_text(encoding="utf-8")
    if args.max_chars:
        text = text[: args.max_chars]
    split = int(len(text) * 0.8)
    train, test = text[:split], text[split:]

    ascii_letters = set(string.ascii_letters)
    counts = Counter(train)
    ordered = [ch for ch, _ in counts.most_common() if ch not in ascii_letters]
    charset = ["<UNK>", *string.ascii_letters]
    for ch in ordered:
        if len(charset) >= args.vocab:
            break
        if ch not in charset:
            charset.append(ch)
    world = build_symbol_world(
        charset,
        hidden_dim=args.hidden_dim,
        batch_size=64,
        seed=args.seed,
    )
    train_ids = world.encoder.encode_text(train)
    t0 = time.perf_counter()
    world.fit_stream(train_ids, epochs=args.epochs, stream_chunks=32)
    train_seconds = time.perf_counter() - t0

    letter_ids = [world.encoder.vocab[ch] for ch in string.ascii_letters
                  if ch in world.encoder.vocab]
    world.reset_state()
    # Warm the state on the end of training without scoring it.
    warm = train[-64:]
    for ch in warm:
        world.observe(world.encoder.symbol_id(ch))
    t1 = time.perf_counter()
    ys, ps, probs_std = [], [], []
    for ch in test:
        probs = world.predict_probs()
        p_ascii = float(np.sum(probs[letter_ids]))
        y = 1.0 if (ch.isascii() and ch.isalpha()) else 0.0
        ys.append(y)
        ps.append(p_ascii)
        world.observe(world.encoder.symbol_id(ch))
    eval_seconds = time.perf_counter() - t1
    y = np.asarray(ys)
    p = np.asarray(ps)
    base_rate = float(np.mean([1.0 if (c.isascii() and c.isalpha()) else 0.0 for c in train]))
    base_acc = float(np.mean((base_rate >= 0.5) == (y > 0.5)))
    base_brier = float(np.mean((base_rate - y) ** 2))
    result = {
        "model": "V2 SymbolWorldModel",
        "corpus": args.corpus,
        "chars": len(text),
        "train_chars": len(train),
        "test_chars": len(test),
        "vocab": len(charset),
        "hidden_dim": args.hidden_dim,
        "epochs": args.epochs,
        "train_seconds": round(train_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "positive_rate_train": round(base_rate, 4),
        "positive_rate_test": round(float(y.mean()), 4),
        "accuracy": round(float(np.mean((p >= 0.5) == (y > 0.5))), 4),
        "mean_brier": round(float(np.mean((p - y) ** 2)), 5),
        "mean_pred": round(float(p.mean()), 5),
        "majority_baseline": {
            "accuracy": round(base_acc, 4),
            "brier": round(base_brier, 5),
            "rate": round(base_rate, 4),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
