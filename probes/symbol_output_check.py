"""Fixed-prefix scale and free generation check. Use trusted local checkpoints only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import pickle

import numpy as np

from core.arch import build_symbol_world
from probes.symbol_circuit_ablation import paired, score, WARMUP
from probes.symbol_edge_rollouts import generate_rows, prompts
from probes.symbol_history_span import START
from probes.symbol_parallel_rc import SCALES


SEEDS = (7, 23)
MODES = ("base", "slow")
SIZE = 1 << 20
SMALL = Path("results/symbol_parallel_rc_262k")
SOURCE = Path("results/symbol_edge_4m")


def prepare(out):
    with np.load(SOURCE/"data.npz") as big, np.load("results/symbol_edge_262k/data.npz") as old:
        for key in ("vocab", "text", "offsets", "dev"):
            np.testing.assert_array_equal(old[key], big[key])
        np.testing.assert_array_equal(old["train"], big["train"][:SIZE//4])
        assert len(big["train"]) >= SIZE
        np.savez(out/"data.npz", train=big["train"][:SIZE],
                 **{k: old[k] for k in ("vocab", "text", "offsets", "dev")})


def train(out, mode, seed):
    with np.load(out/"data.npz") as data:
        ids, vocab = data["train"], data["vocab"].tolist()
    model = build_symbol_world(vocab, hidden_dim=64, batch_size=256, seed=seed,
                               propagation="conditional", trace_scale=SCALES[mode])
    now = perf_counter()
    print("training", mode, seed, len(ids), np.count_nonzero(ids[1:]), flush=True)
    model.fit_stream(ids, epochs=1, stream_chunks=32, window_steps=128, log_every=512)
    elapsed = perf_counter()-now
    assert model.total_tokens_trained == np.count_nonzero(ids[1:])
    with (out/f"{mode}_{seed}.pkl").open("xb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    stats = dict(seed=seed, mode=mode, seconds=elapsed, trained=int(model.total_tokens_trained))
    (out/f"{mode}_{seed}_fit.json").write_text(json.dumps(stats))
    print(stats, flush=True)


NEW = """我和小王一起去书店。他买了两本书，我只买了
大学里我学的是计算机，工作以后才发现，学校里学到的知识
如果一件商品原来的价格是100元，现在只要80元，那么
这个故事发生在一个很小的城市。那一年，我刚刚
这场比赛的上半场，两队都没有进球。下半场开始后，
有人问我，为什么要学习历史？我认为最重要的原因是
为了让孩子早点回家，母亲每天都会在学校门口等他。今天，
他给我写了一封信，信上只有一句话：“""".splitlines()
NAMES = ("262k_slow", "1m_base", "1m_slow")
TITLES = ("262K 快慢记忆", "1M 条件边基线", "1M 快慢记忆")


def evaluate_one(out, name, seed, items):
    small = name == "262k_slow"
    root = SMALL if small else out
    mode = name.split("_")[1]
    with (root/f"{mode}_{seed}.pkl").open("rb") as f:
        model = pickle.load(f)
    with np.load(out/"data.npz") as data, np.load(SMALL/"check/data.npz") as check:
        train = data["train"][:SIZE//4 if small else SIZE]
        assert model.total_tokens_trained == np.count_nonzero(train[1:])
        assert model.seed == seed and model.propagation == "conditional"
        assert (model.trace.scale if model.trace is not None else None) == SCALES[mode]
        assert data["vocab"].tolist() == check["vocab"].tolist() == model.encoder.itos
        streams = np.concatenate([data["dev"], check["dev"]])
    scores = score(model, streams)[:, START-WARMUP:]
    if small:
        for i, folder in enumerate((SMALL, SMALL/"check")):
            with np.load(folder/f"slow_{seed}.npz") as ref:
                np.testing.assert_allclose(scores[3*i:3*i+3], ref["scores"][:, START-WARMUP:],
                                           atol=1e-5, rtol=1e-6)
    samples = generate_rows(model, items)
    if small:
        old = json.loads((SMALL/f"slow_{seed}.json").read_text(encoding="utf8"))
        assert samples[:len(old)] == old
    np.savez(out/f"{name}_{seed}_scores.npz", scores=scores)
    return samples


def paired_scores(scores, labels):
    valid = labels > 0
    metrics = {}
    for k, data in scores.items():
        metrics[k] = dict(nll=float(data[..., 0][:, valid].mean()),
                          top1=float((data[..., 1] == labels)[:, valid].mean()),
                          top8=float((data[..., 2] <= 8)[:, valid].mean()))
    # Pad the final block of each window so that a draw cannot straddle two windows.
    pad = (-labels.shape[1]) % 256
    mask = np.pad(valid, ((0, 0), (0, pad))).ravel()
    for ref in NAMES[:-1]:
        diff = scores["1m_slow"][..., 0]-scores[ref][..., 0]
        arr = np.pad(diff, ((0, 0), (0, 0), (0, pad))).reshape(len(SEEDS), -1)
        metrics["vs_"+ref] = paired(arr, mask)
    return dict(known=int(valid.sum()), total=int(valid.size), **metrics)


def generation_stats(outputs, indices):
    result = {}
    grouped = {}
    for name, rows in outputs.items():
        part = [r for r in rows if r["prompt"] in indices]
        grouped[name] = np.array([np.mean([r["repeats"] for r in part if r["prompt"] == i])
                                  for i in indices])
        result[name] = dict(samples=len(part), average_repeats=float(grouped[name].mean()),
                            long_runs=sum(r["long_run"] for r in part),
                            longest=max(r["longest"] for r in part))
    for ref in NAMES[:-1]:
        delta = grouped["1m_slow"]-grouped[ref]
        boot = np.random.default_rng(91).choice(delta, (4000, len(indices))).mean(axis=1)
        result["vs_"+ref] = dict(delta=float(delta.mean()), ci=np.quantile(boot, [.025, .975]).tolist())
    return result


def readable(out, items, outputs):
    lines = ["# 同提示续写", "",
             "先列 8 条本轮自拟提示，再列 8 条原有短提示和 24 条语料前缀。"
             "每组固定取训练种子 7 的首次采样，每次 64 字，温度 0.7，Top-16，无重复惩罚。"
             "保留原样，不挑选结果。", ""]
    lookup = {k: {r["prompt"]: r for r in rows if r["seed"] == 7 and r["draw"] % 2 == 0}
              for k, rows in outputs.items()}
    order = sorted(range(len(items)), key=lambda i: items[i]["kind"] != "new")
    for n, i in enumerate(order, 1):
        item = items[i]
        label = f"语料 @{item['offset']}，未知字 {item['unknown']}" if "offset" in item else "自拟提示"
        lines.extend([f"## {n} · {label}", "", "~~~text", item["prompt"], "~~~", ""])
        if "reference" in item:
            lines.extend(["真实后续", "", "~~~text", item["reference"], "~~~", ""])
        for k, title in zip(NAMES, TITLES):
            lines.extend([title, "", "~~~text", lookup[k][i]["text"], "~~~", ""])
    (out/"continuations.md").write_text("\n".join(lines), encoding="utf8")


def evaluate(out):
    with np.load(out/"data.npz") as data, np.load(SMALL/"check/data.npz") as check:
        items = prompts(data) + [p for p in prompts(check) if p["kind"] == "corpus"]
        vocab = set(data["vocab"].tolist())
        assert all(set(text) <= vocab for text in NEW)
        items.extend(dict(kind="new", prompt=text, unknown=0) for text in NEW)
        ids = np.concatenate([data["dev"], check["dev"]])[:, START:]
        offsets = np.concatenate([data["offsets"], check["offsets"]]).tolist()
    outputs = {name: [] for name in NAMES}
    with ProcessPoolExecutor(4) as pool:
        jobs = [(name, pool.submit(evaluate_one, out, name, seed, items))
                for seed in SEEDS for name in NAMES]
        for name, job in jobs:
            outputs[name].extend(job.result())
    expected = [(r["prompt"], r["seed"], r["draw"]) for r in outputs[NAMES[0]]]
    for rows in outputs.values():
        assert [(r["prompt"], r["seed"], r["draw"]) for r in rows] == expected
    scores = {}
    for name in NAMES:
        series = []
        for seed in SEEDS:
            with np.load(out/f"{name}_{seed}_scores.npz") as saved:
                series.append(saved["scores"])
        scores[name] = np.stack(series)
    report = {"seeds": SEEDS, "size": SIZE, "offsets": offsets}
    for label, w in [("dev", slice(0, 3)), ("check", slice(3, 6))] + [
            (str(off), slice(i, i+1)) for i, off in enumerate(offsets)]:
        report[label] = paired_scores({k: a[:, w] for k, a in scores.items()}, ids[w])
    for group in ("short", "new", "corpus", "all"):
        indices = [i for i, item in enumerate(items) if group == "all" or item["kind"] == group]
        report[group] = generation_stats(outputs, indices)
    (out/"rollouts.json").write_text(json.dumps(dict(prompts=items, outputs=outputs), ensure_ascii=False),
                                     encoding="utf8")
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    readable(out, items, outputs)
    print(out/"continuations.md")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/symbol_output_1m"))
    parser.add_argument("--step", choices=("train", "test", "all"), default="all")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.step in ("train", "all"):
        if any(out.glob("*.pkl")):
            parser.error("choose a new output path for training")
        prepare(out)
        with ProcessPoolExecutor(4) as pool:
            jobs = [pool.submit(train, out, mode, seed) for seed in SEEDS for mode in MODES]
            for job in jobs:
                job.result()
    if args.step in ("test", "all"):
        evaluate(out)


if __name__ == "__main__":
    main()
