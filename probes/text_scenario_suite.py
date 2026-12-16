"""Constructed text-scenario suite for next-token quality checks.

The repository's real-text probes cover Python code and Chinese Markdown. This
probe adds deterministic, independently generated text scenarios with very
different surface structure (records, JSON-like config, logs, procedural
English, dialogue lookup, SQL-like queries, Chinese notes, formula traces), then
measures model-only vs memory-augmented next-token NLL and top-1 on held-out
stream windows.

Scenarios and tokenizers live only in this probe. The core symbol model and
memory graph code are unchanged.

Usage:
    python probes/text_scenario_suite.py
    python probes/text_scenario_suite.py --scenarios kv_records json_config --seeds 7
    python probes/text_scenario_suite.py --output <path.json>
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import build_symbol_world  # noqa: E402
from probes.memory_code_knn import (  # noqa: E402
    build_graph, content_keys, evaluate, hidden_stream, key_matrix,
    memory_distribution, model_probs,
)

SCENARIOS = (
    "kv_records", "json_config", "log_events", "procedural_en",
    "dialogue_qa", "sql_queries", "zh_notes", "formula_traces",
)


def _kv_records(rng: random.Random, tokens: list[str]) -> None:
    keys = ["user", "role", "city", "status", "score", "team", "tier", "region", "mode"]
    values = {
        "user": [f"u{i:02d}" for i in range(12)],
        "role": ["admin", "viewer", "editor", "guest"],
        "city": ["paris", "tokyo", "lima", "oslo", "cairo", "seoul"],
        "status": ["active", "idle", "paused", "closed"],
        "score": ["010", "025", "050", "075", "100"],
        "team": ["red", "blue", "green", "gold"],
        "tier": ["t1", "t2", "t3"],
        "region": ["eu", "us", "ap", "sa"],
        "mode": ["sync", "batch", "stream"],
    }
    tokens.extend(["record", f"r{rng.randrange(23):02d}", ":"])
    width = rng.choice((3, 4, 5))
    selected = rng.sample(keys, width)
    for index, key in enumerate(selected):
        tokens.extend([key, "=", rng.choice(values[key])])
        tokens.append(";" if index < width - 1 else "\n")


def _json_config(rng: random.Random, tokens: list[str]) -> None:
    services = ["auth", "billing", "search", "media", "ledger", "notify"]
    tiers = ["dev", "stage", "prod"]
    regions = ["eu", "us", "ap"]
    cpus = ["125m", "250m", "500m"]
    memories = ["256Mi", "512Mi", "1Gi"]
    features = ["cache", "tls", "trace", "batch"]
    tokens.extend([
        "{", '"service"', ":", f'"{rng.choice(services)}"', ",",
        '"tier"', ":", f'"{rng.choice(tiers)}"', ",",
        '"replicas"', ":", str(rng.randint(1, 4)), ",",
        '"enabled"', ":", rng.choice(("true", "false")), ",",
        '"region"', ":", f'"{rng.choice(regions)}"', ",",
        '"limits"', ":", "{",
        '"cpu"', ":", f'"{rng.choice(cpus)}"', ",",
        '"memory"', ":", f'"{rng.choice(memories)}"', "}", ",",
        '"features"', ":", "[",
    ])
    chosen = rng.sample(features, rng.choice((1, 2, 3)))
    for index, feature in enumerate(chosen):
        tokens.append(f'"{feature}"')
        if index < len(chosen) - 1:
            tokens.append(",")
    tokens.extend(["]", "}", "\n"])


def _log_events(rng: random.Random, tokens: list[str]) -> None:
    services = ["auth", "billing", "search", "media", "ledger", "notify"]
    nodes = [f"n{i:02d}" for i in range(8)]
    levels = ["INFO", "WARN", "ERROR", "DEBUG"]
    events = ["cache_hit", "cache_miss", "login_ok", "login_fail",
              "timeout", "retry", "flush", "commit"]
    hours = [f"{i:02d}" for i in range(8, 19)]
    minutes = ["00", "15", "30", "45"]
    seconds = ["00", "10", "20", "30", "40", "50"]
    tokens.extend([
        "[", "2024-03-12", rng.choice(hours), ":",
        rng.choice(minutes), ":", rng.choice(seconds), "]",
        rng.choice(levels), "service", "=", rng.choice(services),
        "node", "=", rng.choice(nodes), "event", "=", rng.choice(events),
        "latency", "=", f"{rng.randint(1, 60):02d}", "ms",
        "id", "=", f"{rng.randint(1000, 1030)}", "\n",
    ])


def _procedural_en(rng: random.Random, tokens: list[str]) -> None:
    verbs = ["open", "close", "mix", "heat", "wait", "check",
             "seal", "label", "place", "remove"]
    objects = ["valve", "sample", "sensor", "tray", "bottle",
               "container", "filter", "probe"]
    colours = ["red", "blue", "green", "yellow", "gray"]
    materials = ["water", "sand", "oil", "acid", "salt", "powder"]
    numbers = ["one", "two", "three", "four", "five"]
    conditions = ["high", "low", "stable", "open", "closed"]
    sides = ["left", "right", "top", "bottom"]
    devices = ["switch", "door", "port", "vent"]
    beats = ["First", "Then", "Next", "Finally"]
    for index in range(rng.choice((4, 5, 6))):
        beat = beats[min(index, len(beats) - 1)]
        kind = rng.randrange(4)
        if kind == 0:
            tokens.extend([
                beat, ",", rng.choice(verbs), "the",
                rng.choice(colours), rng.choice(objects), ".",
            ])
        elif kind == 1:
            tokens.extend([
                beat, ",", rng.choice(verbs), rng.choice(numbers), "units", "of",
                rng.choice(materials), "with", rng.choice(materials), ".",
            ])
        elif kind == 2:
            tokens.extend([
                "If", rng.choice(objects), "is", rng.choice(conditions), ",",
                rng.choice(verbs), "the", rng.choice(sides),
                rng.choice(devices), ".",
            ])
        else:
            tokens.extend([
                beat, ",", rng.choice(verbs), "the", rng.choice(materials),
                "from", "slot", f"{rng.randrange(8):02d}", ".",
            ])
    tokens.append("\n")


def _dialogue_qa(rng: random.Random, tokens: list[str]) -> None:
    # A stable mapping is created once per generator run and reused by every
    # dialogue in that stream, so held-out streams share the training facts.
    mapping = getattr(_dialogue_qa, "_current_mapping", None)
    if mapping is None:
        values = [f"v{i:02d}" for i in range(20)]
        rng.shuffle(values)
        mapping = {f"k{i:02d}": values[i] for i in range(10)}
        _dialogue_qa._current_mapping = mapping
    facts = rng.sample(list(mapping.items()), rng.choice((1, 2)))
    tokens.extend(["A", ":", "remember", facts[0][0], "is", facts[0][1], "."])
    for key_name, value in facts[1:]:
        tokens.extend(["B", ":", "also", key_name, "is", value, "."])
    for _ in range(rng.choice((0, 1, 2))):
        tokens.extend(["A", ":", "hello", ".", "B", ":", "hi", "."])
    question_key, answer = rng.choice(facts)
    prompt = rng.choice(("what", "tell"))
    if prompt == "what":
        tokens.extend(["A", ":", "what", "is", question_key, "?"])
    else:
        tokens.extend(["A", ":", "tell", "me", question_key, "?"])
    tokens.extend(["B", ":", answer, ".\n"])


def _sql_queries(rng: random.Random, tokens: list[str]) -> None:
    tables = {
        "users": (["name", "city", "score", "role", "tier"],
                  ["city", "score", "role", "tier"]),
        "orders": (["id", "total", "status", "city", "user"],
                   ["total", "status", "city", "user"]),
        "events": (["id", "kind", "level", "time", "node"],
                   ["kind", "level", "time", "node"]),
        "items": (["sku", "price", "stock", "category", "tier"],
                  ["price", "stock", "category", "tier"]),
        "sessions": (["id", "user", "age", "device", "region"],
                     ["user", "age", "device", "region"]),
    }
    values = {
        "city": ["paris", "tokyo", "lima", "oslo"],
        "status": ["active", "idle", "closed"],
        "role": ["admin", "viewer", "editor"],
        "tier": ["t1", "t2", "t3"],
        "kind": ["cache_hit", "cache_miss", "login_ok", "login_fail"],
        "level": ["INFO", "WARN", "ERROR", "DEBUG"],
        "device": ["web", "mobile", "cli"],
        "region": ["eu", "us", "ap"],
        "category": ["book", "tool", "food", "toy"],
        "user": [f"u{i:02d}" for i in range(12)],
        "node": [f"n{i:02d}" for i in range(8)],
        "score": ["10", "50", "100"],
        "total": ["10", "50", "100"],
        "price": ["10", "50", "100"],
        "stock": ["1", "5", "20"],
        "age": ["1", "7", "30"],
        "time": ["08", "12", "18"],
    }
    ops = ["=", ">", "<", ">="]
    numeric = {"score", "total", "price", "stock", "age", "time"}
    table = rng.choice(list(tables))
    columns, predicates = tables[table]
    chosen = rng.sample(columns, 2)
    tokens.extend(["SELECT", chosen[0], ",", chosen[1], "FROM", table, "WHERE"])
    for index in range(rng.choice((1, 2))):
        predicate = rng.choice(predicates)
        op = rng.choice(ops) if predicate in numeric else rng.choice(("=", ">="))
        tokens.extend([predicate, op, rng.choice(values[predicate])])
        if index == 0 and rng.random() < 0.4:
            tokens.append("AND")
    if rng.random() < 0.6:
        tokens.extend(["ORDER", "BY", rng.choice(columns),
                       rng.choice(("ASC", "DESC"))])
    if rng.random() < 0.7:
        tokens.extend(["LIMIT", rng.choice(("5", "10", "20"))])
    tokens.append(";\n")


def _zh_notes(rng: random.Random, tokens: list[str]) -> None:
    topics = ["晨星", "青松", "白鹿", "远航", "溪流", "山岚", "新桥", "北斗"]
    people = ["林", "周", "陈", "许", "赵", "沈", "韩", "顾"]
    days = ["周一", "周二", "周三", "周四", "周五"]
    states = ["正常", "延期", "完成", "待确认", "阻塞"]
    tasks = ["检查", "同步", "整理", "更新", "复核", "测试", "记录", "修复"]
    objects = ["日志", "配置", "报告", "清单", "样例", "接口", "数据", "脚本"]
    tokens.extend([
        "会议", "记录", "：", "项目", rng.choice(topics), "，",
        "负责人", rng.choice(people), "，", "日期", rng.choice(days), "，",
        "状态", rng.choice(states), "。", "任务", "：",
        rng.choice(tasks), rng.choice(objects), "；",
        "备注", "：", rng.choice(tasks), rng.choice(objects), "。", "\n",
    ])


def _formula_traces(rng: random.Random, tokens: list[str]) -> None:
    variables = ["a", "b", "c", "d"]
    left = rng.choice(variables)
    right = rng.choice([name for name in variables if name != left])
    operator = rng.choice(("+", "-", "*"))
    x, y = rng.randint(0, 9), rng.randint(0, 9)
    result = x + y if operator == "+" else x - y if operator == "-" else x * y
    tokens.extend([
        "let", left, "=", str(x), ";",
        "let", right, "=", str(y), ";",
        "sum", "=", left, operator, right, ";",
        "print", "sum", ";",
        "result", "=", str(result), "\n",
    ])


_GENERATORS = {
    "kv_records": _kv_records,
    "json_config": _json_config,
    "log_events": _log_events,
    "procedural_en": _procedural_en,
    "dialogue_qa": _dialogue_qa,
    "sql_queries": _sql_queries,
    "zh_notes": _zh_notes,
    "formula_traces": _formula_traces,
}


def generate_tokens(name: str, seed: int, minimum: int) -> list[str]:
    if name not in _GENERATORS:
        raise ValueError(f"unknown scenario: {name}")
    rng = random.Random(f"{name}:{seed}")
    if name == "dialogue_qa":
        values = [f"v{i:02d}" for i in range(20)]
        rng.shuffle(values)
        _dialogue_qa._current_mapping = {
            f"k{i:02d}": values[i] for i in range(10)
        }
    tokens: list[str] = []
    while len(tokens) < minimum:
        _GENERATORS[name](rng, tokens)
    return tokens[:minimum]


def build_scenario_data(name: str, seed: int, train_tokens: int, vocab_size: int,
                        dev_windows: int, dev_size: int):
    windows = dev_windows
    needed = train_tokens + windows * dev_size + 8
    tokens = generate_tokens(name, seed, needed)
    train_tokens_list = tokens[:train_tokens]
    vocab = ["<UNK>"] + [
        token for token, _ in Counter(train_tokens_list).most_common(vocab_size - 1)
    ]
    ids = {token: index for index, token in enumerate(vocab)}
    encoded = np.asarray([ids.get(token, 0) for token in tokens], dtype=np.int32)
    train = encoded[:train_tokens]
    dev = [
        encoded[train_tokens + index * dev_size:
                train_tokens + (index + 1) * dev_size]
        for index in range(windows)
    ]
    return vocab, train, dev


def run_scenario(name: str, seed: int, args) -> dict:
    vocab, train, dev = build_scenario_data(
        name, seed, args.train_tokens, args.vocab,
        args.dev_windows, args.dev_size,
    )
    model = build_symbol_world(
        vocab, hidden_dim=args.hidden, batch_size=256, seed=seed,
        propagation="conditional",
    )
    for _ in range(args.epochs):
        model.fit_stream(train, epochs=1, stream_chunks=32, window_steps=128)

    hidden_train = hidden_stream(model, train)
    targets_train = train[1:1 + len(hidden_train)]
    content_train = content_keys(train, 8, len(vocab))[:len(hidden_train)]
    graph = build_graph(hidden_train, content_train, targets_train, args.stride)
    hidden_keys, memory_targets = key_matrix(graph, "hidden")
    content_keys_m, _ = key_matrix(graph, "content")

    probs_parts, target_parts, hidden_parts, content_parts = [], [], [], []
    for stream in dev:
        probs = model_probs(model, stream)
        probs_parts.append(probs)
        target_parts.append(stream[1:1 + len(probs)])
        hidden = hidden_stream(model, stream)
        hidden_parts.append(hidden)
        content = content_keys(stream, 8, len(vocab))[:len(hidden)]
        content_parts.append(content)
    probs_model = np.concatenate(probs_parts, axis=0)
    targets = np.concatenate(target_parts, axis=0)
    hidden_dev = np.concatenate(hidden_parts, axis=0)
    content_dev = np.concatenate(content_parts, axis=0)

    base = evaluate(probs_model, np.zeros_like(probs_model), targets, [0.0])[0]
    probs_mem_hidden = memory_distribution(
        hidden_dev, hidden_keys, memory_targets, len(vocab),
        args.k, args.temperature,
    )
    probs_mem_content = memory_distribution(
        content_dev, content_keys_m, memory_targets, len(vocab),
        args.k, args.temperature,
    )
    hidden_rows = evaluate(probs_model, probs_mem_hidden, targets, args.lambdas)
    content_rows = evaluate(probs_model, probs_mem_content, targets, args.lambdas)
    valid = targets > 0
    return dict(
        scenario=name, seed=seed, positions=int(len(targets)),
        known=int(valid.sum()), vocab=len(vocab), nodes=len(graph),
        baseline=dict(nll=float(base[1]), top1=float(base[2])),
        hidden={str(lam): dict(nll=float(nll), top1=float(top1))
                for lam, nll, top1 in hidden_rows},
        content={str(lam): dict(nll=float(nll), top1=float(top1))
                 for lam, nll, top1 in content_rows},
    )


def summarize(records: list[dict], lambdas) -> dict:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(record["scenario"], []).append(record)
    summary = {}
    for name, items in grouped.items():
        base_nll = float(np.mean([r["baseline"]["nll"] for r in items]))
        base_top1 = float(np.mean([r["baseline"]["top1"] for r in items]))
        row = dict(
            seeds=[r["seed"] for r in items],
            known=[r["known"] for r in items],
            vocab=[r["vocab"] for r in items],
            baseline=dict(nll=base_nll, top1=base_top1),
        )
        for space in ("hidden", "content"):
            means = {}
            for lam in lambdas:
                key = str(lam)
                means[key] = dict(
                    nll=float(np.mean([r[space][key]["nll"] for r in items])),
                    top1=float(np.mean([r[space][key]["top1"] for r in items])),
                )
            best_lam = min(means, key=lambda key: means[key]["nll"])
            row[space] = dict(best_lambda=float(best_lam), **means[best_lam])
        row["delta_hidden_nll"] = row["hidden"]["nll"] - base_nll
        row["delta_hidden_top1"] = row["hidden"]["top1"] - base_top1
        summary[name] = row
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS,
                        default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--train-tokens", type=int, default=12000)
    parser.add_argument("--vocab", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--dev-windows", type=int, default=3)
    parser.add_argument("--dev-size", type=int, default=512)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--lambdas", nargs="+", type=float,
                        default=[0.1, 0.2, 0.4])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    records = []
    for name in args.scenarios:
        for seed in args.seeds:
            record = run_scenario(name, seed, args)
            records.append(record)
            print(
                f"{name:16s} seed={seed:<3d} known={record['known']:<4d} "
                f"vocab={record['vocab']:<3d} nodes={record['nodes']:<4d} "
                f"base_nll={record['baseline']['nll']:.4f} "
                f"base_top1={record['baseline']['top1']:.3f}",
                flush=True,
            )
    summary = summarize(records, args.lambdas)
    print("\n%-16s %8s %10s %8s %10s %8s %8s %10s %8s" % (
        "scenario", "base_nll", "hid_nll", "hid_top1", "hid_lambda",
        "d_nll", "base_top1", "cont_nll", "cont_top1",
    ))
    for name in args.scenarios:
        row = summary[name]
        print("%-16s %8.4f %10.4f %8.3f %10.2f %8.4f %8.3f %10.4f %8.3f" % (
            name, row["baseline"]["nll"], row["hidden"]["nll"],
            row["hidden"]["top1"], row["hidden"]["best_lambda"],
            row["delta_hidden_nll"], row["baseline"]["top1"],
            row["content"]["nll"], row["content"]["top1"],
        ))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(dict(records=records, summary=summary), indent=2),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
