"""Train V4 multi-port next-character model on local text and simulate continuation."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent

LAGS = 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--train-chars", type=int, default=448)
    ap.add_argument("--generate", type=int, default=48)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    text = Path(args.corpus).read_text(encoding="utf-8").replace("\ufeff", "")
    text = text.rstrip("\n")
    train = text[: args.train_chars]
    alphabet = list(dict.fromkeys(train))
    idx = {ch: i for i, ch in enumerate(alphabet)}
    ports = tuple(f"c{i}" for i in range(len(alphabet)))
    features = [f"p{lag}_{i}" for lag in range(1, LAGS + 1) for i in range(len(alphabet))]

    def feat(window: str) -> dict[str, float]:
        row = {name: 0.0 for name in features}
        for lag in range(1, LAGS + 1):
            ch = window[-lag] if len(window) >= lag else window[0]
            j = idx.get(ch, 0)
            row[f"p{lag}_{j}"] = 1.0
        return row

    ag = UnifiedSelfGrowingAgent(
        features,
        ports,
        kernel_config=UnifiedKernelConfig(
            probability_ports=ports,
            max_active_nodes=64,
            max_active_per_port=4,
            max_shadow_per_port=4,
            min_shadow_trials=5,
            min_shadow_util_gain=0.01,
            min_shadow_rel_err_drop=0.05,
            min_shadow_win_rate=0.60,
        ),
        min_history=20,
        max_history=128,
        memory_max_slots=0,
        seed=args.seed,
        stream="v4_text_gen",
    )

    t0 = time.perf_counter()
    steps = 0
    for _ in range(max(1, args.epochs)):
        for t in range(LAGS, len(train)):
            ch = train[t]
            target = {p: 0.0 for p in ports}
            target[ports[idx[ch]]] = 1.0
            frame = ag.predict(feat(train[t - LAGS:t]))
            ag.settle(frame, target, allow_edits=True)
            steps += 1
    train_s = time.perf_counter() - t0

    # Train tail argmax accuracy on the final epoch.
    hits = 0
    tail_n = 0
    for t in range(max(LAGS, int(len(train) * 0.8)), len(train)):
        frame = ag.preview(feat(train[t - LAGS:t]))
        pred = max(ports, key=lambda p: frame.formal_preds[p])
        hits += int(pred == ports[idx[train[t]]])
        tail_n += 1
    train_acc = hits / max(tail_n, 1)

    # Generate continuation: choose highest formal probability port.
    prompt = args.prompt or train[-LAGS:]
    window = prompt[-LAGS:]
    generated = []
    trace = []
    t1 = time.perf_counter()
    for _ in range(args.generate):
        frame = ag.preview(feat(window))
        probs = {ch: frame.formal_preds[ports[idx[ch]]] for ch in alphabet}
        best = max(probs, key=probs.get)
        generated.append(best)
        trace.append({"char": best, "prob": round(float(probs[best]), 4)})
        window = (window + best)[-LAGS:]
    gen_s = time.perf_counter() - t1
    continuation = "".join(generated)
    result = {
        "corpus": args.corpus,
        "train_chars": len(train),
        "epochs": max(1, args.epochs),
        "steps": steps,
        "alphabet": len(alphabet),
        "alphabet_chars": "".join(alphabet),
        "train_tail_argmax_acc": round(train_acc, 4),
        "train_seconds": round(train_s, 2),
        "generation_seconds": round(gen_s, 2),
        "prompt": prompt,
        "continuation": prompt + continuation,
        "generated": continuation,
        "graph": {
            "active": len(ag.graph.active_nodes()),
            "consolidated": len(ag.graph.consolidated_nodes()),
            "dormant": len(ag.graph.dormant_nodes()),
            "shadow": len(ag.graph.shadow_nodes()),
        },
        "total_cost": round(float(ag.kernel.total_cost_spent), 2),
        "trace": trace[:12],
    }
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
