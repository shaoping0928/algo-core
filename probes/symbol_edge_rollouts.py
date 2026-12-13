"""Compare native symbol checkpoints on fixed prompts with common random numbers.

Load only trusted, locally trained pickle files created by symbol_edge_feedback.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import json
from pathlib import Path
import pickle

import numpy as np

from probes.symbol_circuit_ablation import paired, WARMUP
from probes.symbol_edge_feedback import MODES


PROMPTS = (
    "大学毕业以后，我去了北京的一家小公司。第一天上班，我",
    "为了研究这个问题，我们设计了两个实验。第一个实验的结果表明，",
    "这家小店只卖两种茶，一种是红茶，另一种是",
    "我和朋友约好明天早上十点在学校门口见面。第二天，",
    "在中国古代的历史上，有很多关于战争的故事。其中",
    "工作了三年以后，他决定回到大学，继续学习",
    "孩子问我，为什么天上的星星会发光？我想了想，说：",
    "这个城市的房价越来越高，可是人们的收入却没有",
)
BASELINES = ("circuit", "conditional")
LENGTH = 64
SAMPLES = 2


def prompts(data):
    items = [dict(kind="short", prompt=p) for p in PROMPTS]
    for offset, text in zip(data["offsets"], data["text"]):
        for start in range(0, 8192, 2048):
            if start + 64 + LENGTH <= len(text):
                items.append(dict(kind="corpus", prompt=text[start:start+64],
                                  reference=text[start+64:start+64+LENGTH], offset=int(offset)+start))
    vocab = set(data["vocab"].tolist())
    for item in items:
        item["unknown"] = sum(c not in vocab for c in item["prompt"])
    return items


def repetition(text):
    trigrams = list(zip(text, text[1:], text[2:]))
    longest = max(len(list(g)) for _, g in groupby(text))
    return dict(repeats=len(trigrams)-len(set(trigrams)), longest=longest,
                long_run=int(longest >= 8))


def replay_longest(root, items, records):
    """Compare full and muted edges after each fixed write in the longest run."""
    case = max(records, key=lambda r: r["longest"])
    with (root / f"{case['seed']}_conditional.pkl").open("rb") as f:
        model = pickle.load(f)
    text = case["text"]
    n = case["longest"]
    symbol = next(c for c, g in groupby(text) if len(list(g)) == n)
    start = text.index(symbol * n)
    prefix = items[case["prompt"]]["prompt"] + text[:start]
    ids = model.encoder.encode_text(prefix + symbol * n)
    target = int(ids[-1])
    states, _ = model._rollout_circuit_window_cpu(ids[None])
    history = states[0, len(prefix)-1:]
    head = model.edge_readout
    full = [float(model.predict_probs(s)[target]) for s in history]
    model.edge_readout = None
    muted = [float(model.predict_probs(s)[target]) for s in history]
    return dict(prompt=case["prompt"], seed=case["seed"], draw=case["draw"],
                symbol=symbol, start=start, length=n, self_edge=bool(target in head.targets[target]),
                full=full, muted=muted)


def generate(job):
    root, mode, seed, items = job
    with (root / f"{seed}_{mode}.pkl").open("rb") as f:
        model = pickle.load(f)
    with np.load(root / "data.npz") as data:
        assert model.encoder.itos == data["vocab"].tolist()
        assert model.total_tokens_trained == np.count_nonzero(data["train"][1:])
    assert model.propagation == mode and model.seed == seed
    return generate_rows(model, items)


def generate_rows(model, items):
    rows = []
    for i, item in enumerate(items):
        prefix = model.encoder.encode_text(item["prompt"])
        for j in range(SAMPLES):
            draw = 1000 + i * SAMPLES + j
            tokens = model.generate(prefix, length=LENGTH, top_k=16, temperature=0.7,
                                    rep_penalty=1., seed=draw)
            assert len(tokens) == LENGTH and min(tokens) > 0
            text = model.encoder.decode_tokens(tokens)
            rows.append(dict(prompt=i, draw=draw, seed=model.seed, text=text, **repetition(text)))
    return rows


def compare_scale(small, large, seeds, output):
    with np.load(large / "data.npz") as data, np.load(small / "data.npz") as ref:
        for name in ("offsets", "dev", "vocab", "text"):
            np.testing.assert_array_equal(data[name], ref[name])
        np.testing.assert_array_equal(data["train"][:len(ref["train"])], ref["train"])
        targets = data["dev"][:, WARMUP:]
        offsets = data["offsets"]
        items = prompts(data)
    scores = {}
    for root in (small, large):
        for mode in MODES:
            values = []
            for seed in seeds:
                with np.load(root / f"{seed}_{mode}.npz") as f:
                    values.append(f["scores"])
            scores[root, mode] = np.stack(values)
    scale = []
    for i, y in enumerate(targets):
        stats = dict(offset=int(offsets[i]))
        hits = {}
        for mode in MODES:
            change = scores[large, mode][:, i, :, 0] - scores[small, mode][:, i, :, 0]
            stats[mode] = paired(change, y > 0)
            rows = scores[large, mode][:, i]
            hits[mode] = {"top1": rows[:, :, 1] == y, "top8": rows[:, :, 2] <= 8}
        for mode in ("circuit", "off", "edge"):
            diff = [scores[root, "conditional"][:, i, :, 0] - scores[root, mode][:, i, :, 0]
                    for root in (small, large)]
            stats["change_vs_" + mode] = paired(diff[1]-diff[0], y > 0)
            stats["hits_vs_" + mode] = {
                key: paired((hits["conditional"][key].astype(float) - hits[mode][key]) * 100, y > 0)
                for key in ("top1", "top8")
            }
        scale.append(stats)
    output["scale"] = scale
    return items


def summarize(items, outputs):
    groups = {}
    for kind in ("short", "corpus", "all"):
        rows = {name: [r for r in records if kind == "all" or items[r["prompt"]]["kind"] == kind]
                for name, records in outputs.items()}
        if not any(rows.values()):
            continue
        stats = {}
        for name, records in rows.items():
            stats[name] = dict(n=len(records), repeats=float(np.mean([r["repeats"] for r in records])),
                               long_runs=sum(r["long_run"] for r in records),
                               longest=max(r["longest"] for r in records))
        # Keep all seeds for a prompt together when resampling.
        rng = np.random.default_rng(91)
        for ref in ("large_circuit", "large_edge", "small_conditional"):
            by_prompt = {}
            for a, b in zip(rows["large_conditional"], rows[ref], strict=True):
                assert all(a[k] == b[k] for k in ("prompt", "draw", "seed"))
                by_prompt.setdefault(a["prompt"], []).append(a["repeats"] - b["repeats"])
            means = np.array([np.mean(values) for values in by_prompt.values()])
            samples = rng.choice(means, size=(4000, len(means))).mean(axis=1)
            stats["difference_vs_" + ref] = dict(delta=float(means.mean()),
                                                 ci=np.quantile(samples, [.025, .975]).tolist())
        groups[kind] = stats
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("small", type=Path)
    p.add_argument("large", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 23])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    summary = {}
    items = compare_scale(args.small, args.large, args.seeds, summary)
    small_models = args.small / "rollout_models"
    if not small_models.is_dir():
        small_models = args.small
    jobs = [(label+"_"+mode, (root, mode, seed, items))
            for label, root, modes in (("small", small_models, BASELINES),
                                       ("large", args.large, MODES))
            for mode in modes for seed in args.seeds]
    outputs = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for (name, _), rows in zip(jobs, pool.map(generate, [job for _, job in jobs]), strict=True):
            outputs.setdefault(name, []).extend(rows)
    summary["rollouts"] = summarize(items, outputs)
    summary["longest_run"] = replay_longest(args.large, items, outputs["large_conditional"])
    (args.large / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    (args.large / "rollouts.json").write_text(json.dumps(dict(prompts=items, outputs=outputs),
                                                     ensure_ascii=False, indent=2), encoding="utf8")
    lines = ["# 同提示续写", "",
             f"每条展示训练种子 {args.seeds[0]} 的第一次采样，保留模型原始换行和空格。每条续写 64 字，温度 0.7，Top-16，无重复惩罚。",
             ""]
    for i, item in enumerate(items):
        lines.extend([f"## {i+1} · 提示（未知字 {item['unknown']}）", "", "~~~text", item["prompt"], "~~~", ""])
        if "reference" in item:
            lines.extend(["语料原文后续", "", "~~~text", item["reference"], "~~~", ""])
        for name, title in (("small_conditional", "262K 条件边"), ("large_circuit", "4M 原电路"),
                            ("large_edge", "4M 常数边"), ("large_conditional", "4M 条件边")):
            lines.extend([title, "", "~~~text", outputs[name][i*SAMPLES]["text"], "~~~", ""])
    (args.large / "continuations.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
