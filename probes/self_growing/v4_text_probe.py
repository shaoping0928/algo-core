"""Local-text binary next-character training/test probe for V4."""
from __future__ import annotations

import argparse
import json
import math
import unicodedata
from pathlib import Path

import numpy as np

from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent

CLASSES = ("boundary", "cjk", "ascii", "digit", "other")
LAGS = 4
FEATURES = tuple(
    f"lag{lag}_{cls}" for lag in range(1, LAGS + 1) for cls in CLASSES
) + ("line_pos", "since_boundary", "boundary_rate")


def _is_boundary(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("P", "Z")


def _target(ch: str, kind: str) -> bool:
    if kind == "boundary":
        return _is_boundary(ch)
    if kind == "ascii_alpha":
        return ch.isascii() and ch.isalpha()
    raise ValueError(kind)


def _cls(ch: str) -> str:
    if _is_boundary(ch):
        return "boundary"
    if "\u4e00" <= ch <= "\u9fff":
        return "cjk"
    if ch.isascii() and ch.isalnum():
        return "ascii"
    if ch.isdigit():
        return "digit"
    return "other"


def _features(text: str, t: int, ema: list[float]) -> dict[str, float]:
    row = {}
    for lag in range(1, LAGS + 1):
        ch = text[t - lag] if t - lag >= 0 else "\n"
        c = _cls(ch)
        for name in CLASSES:
            row[f"lag{lag}_{name}"] = 1.0 if c == name else 0.0
    line_start = text.rfind("\n", 0, t) + 1
    line_pos = t - line_start
    row["line_pos"] = min(line_pos, 80) / 80.0
    last = max((i for i in range(t - 1, -1, -1) if _is_boundary(text[i])), default=-1)
    row["since_boundary"] = min(t - last - 1 if last >= 0 else t, 20) / 20.0
    row["boundary_rate"] = float(ema[0])
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--train-chars", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", choices=("boundary", "ascii_alpha"), default="boundary")
    args = ap.parse_args()

    text = Path(args.corpus).read_text(encoding="utf-8")
    if args.max_chars:
        text = text[: args.max_chars]
    n = len(text)
    split = int(n * 0.8) if not args.train_chars else min(args.train_chars, n - 50)
    train_end = split
    train = text[:train_end]
    test = text[train_end:]

    ag = UnifiedSelfGrowingAgent(
        list(FEATURES),
        ("y",),
        kernel_config=UnifiedKernelConfig(probability_ports=("y",)),
        min_history=20,
        max_history=128,
        memory_max_slots=32,
        seed=args.seed,
        stream="v4_local_text",
    )
    ema = [0.5]
    train_targets = []
    train_preds = []
    tail = []
    for epoch in range(max(1, int(args.epochs))):
        tail = []
        for t in range(LAGS, len(train)):
            y = 1.0 if _target(train[t], args.target) else 0.0
            f = ag.predict(_features(train, t, ema))
            pred = float(f.formal_preds["y"])
            rep = ag.settle(f, {"y": y})
            ema[0] = 0.98 * ema[0] + 0.02 * y
            train_targets.append(y)
            train_preds.append(pred)
            if t >= max(LAGS, int(len(train) * 0.8)):
                tail.append((y, pred, rep["formal_errs"]["y"]))

    # Frozen test tokens: no validation, edits, history, or credit updates.
    test_ys, test_ps, test_brier = [], [], []
    # Carry the boundary-rate feature using train EMA at start; update only the
    # observable input feature from labels as they arrive (no parameter update).
    eval_ema = [ema[0]]
    for t in range(0, len(test)):
        source_t = train_end + t
        if source_t < LAGS:
            continue
        y = 1.0 if _target(text[source_t], args.target) else 0.0
        feat = _features(text, source_t, eval_ema)
        # predict+advance keeps stateful registers moving without learning.
        f = ag.predict(feat)
        rep = ag.advance(f, {"y": y})
        pred = float(f.formal_preds["y"])
        test_ys.append(y)
        test_ps.append(pred)
        test_brier.append(rep["formal_errs"]["y"])
        eval_ema[0] = 0.98 * eval_ema[0] + 0.02 * y

    def metrics(ys, ps, briers):
        if not ys:
            return {}
        y = np.asarray(ys); p = np.asarray(ps)
        acc = float(np.mean((p >= 0.5) == (y > 0.5)))
        p0 = min(max(float(np.clip(p, 1e-6, 1 - 1e-6).mean()), 1e-6), 1 - 1e-6)
        return {
            "n": len(ys),
            "positive_rate": round(float(y.mean()), 4),
            "pred_positive_rate": round(float((p >= 0.5).mean()), 4),
            "accuracy": round(acc, 4),
            "mean_brier": round(float(np.mean(briers)), 5),
            "mean_pred": round(float(p.mean()), 5),
        }

    baseline_rate = float(np.mean(train_targets)) if train_targets else 0.5
    y_test = np.asarray(test_ys)
    base_acc = float(np.mean((y_test > 0.5) == (baseline_rate >= 0.5))) if len(y_test) else 0.0
    base_brier = float(np.mean((baseline_rate - y_test) ** 2)) if len(y_test) else 0.0
    result = {
        "corpus": args.corpus,
        "target": args.target,
        "chars": n,
        "train_chars": len(train),
        "epochs": max(1, int(args.epochs)),
        "train_steps": len(train_targets),
        "test_chars": len(test),
        "boundary_rate_train": round(baseline_rate, 4),
        "train_tail": metrics([x[0] for x in tail], [x[1] for x in tail], [x[2] for x in tail]),
        "test": metrics(test_ys, test_ps, test_brier),
        "majority_baseline": {"accuracy": round(base_acc, 4), "brier": round(base_brier, 5), "rate": round(baseline_rate, 4)},
        "graph": {
            "active": len(ag.graph.active_nodes("y")),
            "consolidated": len(ag.graph.consolidated_nodes("y")),
            "dormant": len(ag.graph.dormant_nodes("y")),
            "memory_policies": len(ag.graph.memory.active_policies("y")),
            "memory_cases": len(ag.graph.memory.cases),
        },
        "total_cost": round(float(ag.kernel.total_cost_spent), 2),
        "test_clock_unchanged": ag.graph.port_count["y"] == len(train_targets),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
