"""Compare matched conditional edge models with different RC schedules."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import json
from pathlib import Path
import pickle
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.arch import build_symbol_world
from probes.symbol_circuit_ablation import WARMUP, paired, prepare, score
from probes.symbol_edge_rollouts import generate_rows, prompts
from probes.symbol_history_span import START, transfers, state, replace_state, nll


MODES = ("legacy", "relative", "uniform", "legacy_16x", "entropy")
LAGS = (1, 8, 16, 32, 64, 96)


def train_one(root, out, mode, seed):
    with np.load(root / "data.npz") as data:
        train, vocab, dev = data["train"], data["vocab"].tolist(), data["dev"]
    model = build_symbol_world(vocab, hidden_dim=64, batch_size=256, seed=seed,
                               propagation="conditional", rc_mode="legacy" if mode == "legacy_16x" else mode)
    start = perf_counter()
    # Only the old RC formula sees the enlarged histogram. Real edges, labels,
    # gradient steps and the order of inputs are unchanged.
    intervention = nullcontext()
    if mode == "legacy_16x":
        adapt = model._adapt_node_time_constants
        intervention = patch.object(model, "_adapt_node_time_constants",
                                    lambda tokens: adapt(np.tile(tokens, 16)))
    with intervention:
        model.fit_stream(train, epochs=1, stream_chunks=32, window_steps=128)
    assert model.total_tokens_trained == np.count_nonzero(train[1:])
    path = out / mode
    path.mkdir(exist_ok=True)
    with (path / f"{seed}_conditional.pkl").open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    scores = score(model, dev)
    if mode == "legacy":
        with np.load(root / f"{seed}_conditional.npz") as old:
            np.testing.assert_allclose(scores, old["scores"], atol=1e-5, rtol=1e-6)
    np.savez(path / f"{seed}_conditional.npz", scores=scores)
    return mode, seed, round(perf_counter()-start, 1)


def measure(root, out, mode, seed):
    path = out / mode
    with (path / f"{seed}_conditional.pkl").open("rb") as f:
        model = pickle.load(f)
    assert model.rc_mode == ("legacy" if mode == "legacy_16x" else mode) and model.seed == seed
    with np.load(root / "data.npz") as data:
        train, dev, items = data["train"], data["dev"], prompts(data)
        assert model.encoder.itos == data["vocab"].tolist()
        assert model.total_tokens_trained == np.count_nonzero(train[1:])
    with np.load(path / f"{seed}_conditional.npz") as saved:
        ref = saved["scores"][:, START-WARMUP:, 0]
    table = transfers(model, max(LAGS))
    cf = model.circuit
    v = model.vocab_size
    counts = np.bincount(train, minlength=v)
    mean = (cf.R * counts / len(train)).astype("f")
    half = np.log(.5) / np.log(1. - cf.dt / (cf.R * cf.C))
    change = np.empty((len(dev), len(LAGS), dev.shape[1]-START))
    for w, stream in enumerate(dev):
        full = model._rollout_circuit_window_cpu(stream[None, :-1])[0][0]
        for lo in range(START-1, len(full), 256):
            hi = min(len(full), lo+256)
            sl = slice(lo+1-START, hi+1-START)
            x, y = full[lo:hi], stream[lo+1:hi+1]
            loss = nll(model._batch_logits(x), y)
            np.testing.assert_allclose(loss, ref[w, sl], atol=1e-5)
            for i, k in enumerate(LAGS):
                before = state(full[lo-k:hi-k], v)
                alt = replace_state(model, x, before, (mean, mean), table[k])
                change[w, i, sl] = nll(model._batch_logits(alt), y) - loss
                if lo == START-1:
                    actual, _ = model._rollout_circuit_window_cpu(
                        stream[None, lo-k+1:lo+1], (mean[None], mean[None]))
                    np.testing.assert_allclose(actual[0, -1], alt[0], atol=3e-6)
    np.savez(path / f"{seed}_span.npz", change=change, half=half)
    rows = generate_rows(model, items)
    (path / f"{seed}_samples.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    return mode, seed


def summarize(root, out, seeds):
    with np.load(root / "data.npz") as data:
        dev, offsets, items, train = data["dev"], data["offsets"], prompts(data), data["train"]
        vocab, raw = data["vocab"], data["text"]
    report = dict(seeds=seeds, start=START, lags=LAGS, train=len(train), half={}, windows=[],
                  samples={}, prompts=items)
    scores, changes, repeats = {}, {}, {}
    for mode in MODES:
        path = out / mode
        rows, span, samples = [], [], []
        for seed in seeds:
            with np.load(path / f"{seed}_conditional.npz") as saved:
                rows.append(saved["scores"][:, START-WARMUP:])
            with np.load(path / f"{seed}_span.npz") as saved:
                span.append(saved["change"])
                half = saved["half"]
            samples.extend(json.loads((path / f"{seed}_samples.json").read_text(encoding="utf8")))
        scores[mode], changes[mode] = np.stack(rows), np.stack(span)
        selected = np.unique(train[train > 0])
        report["half"][mode] = np.quantile(half[selected], [.05, .5, .95]).tolist()
        report["samples"][mode] = samples
        repeats[mode] = np.array([np.mean([r["repeats"] for r in samples if r["prompt"] == j])
                                  for j in range(len(items))])
    report["repeats"] = {}
    for mode in MODES:
        s = report["samples"][mode]
        diff = repeats[mode] - repeats["legacy"]
        boot = np.random.default_rng(91).choice(diff, size=(4000, len(items))).mean(axis=1)
        report["repeats"][mode] = dict(mean=float(repeats[mode].mean()),
                                       long_runs=sum(r["long_run"] for r in s),
                                       delta=float(diff.mean()), ci=np.quantile(boot, [.025, .975]).tolist())
    for w, stream in enumerate(dev):
        y = stream[START:]
        valid = y > 0
        item = dict(offset=int(offsets[w]), n=int(valid.sum()), pairs={}, examples=[])
        for mode in MODES:
            a = scores[mode][:, w]
            item[mode] = dict(nll=float(a[:, valid, 0].mean()),
                              top1=float((a[:, valid, 1] == y[valid]).mean()),
                              top8=float((a[:, valid, 2] <= 8).mean()),
                              span={k: paired(changes[mode][:, w, j], valid)
                                    for j, k in enumerate(LAGS)})
        for mode, ref in (("relative", "legacy"), ("uniform", "legacy"), ("relative", "uniform"),
                          ("legacy_16x", "legacy"), ("relative", "legacy_16x"),
                          ("entropy", "legacy"), ("entropy", "legacy_16x")):
            a, b = scores[mode][:, w], scores[ref][:, w]
            diff = a[:, :, 0] - b[:, :, 0]
            extra = changes[mode][:, w] - changes[ref][:, w]
            item["pairs"][mode+"-"+ref] = dict(
                nll=paired(diff, valid), seeds=diff[:, valid].mean(axis=1).tolist(),
                top1=paired((a[:, :, 1] == y).astype(float) - (b[:, :, 1] == y), valid),
                top8=paired((a[:, :, 2] <= 8).astype(float) - (b[:, :, 2] <= 8), valid),
                span={k: paired(extra[:, j], valid) for j, k in enumerate(LAGS)},
                cut_nll={k: paired(diff + extra[:, j], valid) for j, k in enumerate(LAGS)})
        # Select both directions of added dependence on the older history.
        # The full-prefix predictions can agree even at these extremes.
        j = LAGS.index(32)
        extra = changes["entropy"][:, w, j] - changes["legacy"][:, w, j]
        for helped in (True, False):
            strength = (extra * (1 if helped else -1)).min(axis=0)
            keep = valid & (strength > 0)
            if not keep.any():
                continue
            t = int(np.where(keep, strength, -np.inf).argmax())
            pos = t + START
            ex = dict(larger_history_gain=helped, count=int(keep.sum()), position=int(offsets[w])+pos,
                      earlier=raw[w][pos-64:pos-32], prefix=raw[w][pos-32:pos], target=raw[w][pos],
                      encoded=vocab[stream[pos-64:pos]].tolist())
            for mode in MODES:
                s = scores[mode][:, w, t]
                ex[mode] = dict(top=vocab[s[:, 1].astype(int)].tolist(), prob=np.exp(-s[:, 0]).tolist(),
                                after_cut=np.exp(-s[:, :1]-changes[mode][:, w, :, t]).tolist())
            item["examples"].append(ex)
        report["windows"].append(item)
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")


def check_one(out, seed, mode):
    with (out / mode / f"{seed}_conditional.pkl").open("rb") as f:
        model = pickle.load(f)
    with np.load(out / "check" / "data.npz") as data:
        assert model.encoder.itos == data["vocab"].tolist()
        assert model.total_tokens_trained == np.count_nonzero(data["train"][1:])
        return score(model, data["dev"])[:, START-WARMUP:]


def check_windows(args, pool):
    """Frozen next-step comparison on disjoint windows with no parameter search."""
    with np.load(args.root / "data.npz") as data:
        length = data["dev"].shape[1]
        if any(abs(i-j) < length for i in data["offsets"] for j in args.check_offsets):
            raise ValueError("check window overlaps development data")
        prepare(argparse.Namespace(out=args.out/"check", corpus=args.corpus,
                                   train=len(data["train"]), vocab=len(data["vocab"]),
                                   vocab_from=args.root/"data.npz", offsets=args.check_offsets,
                                   length=length-WARMUP))
    with np.load(args.out / "check" / "data.npz") as data:
        targets, offsets = data["dev"][:, START:], data["offsets"]
    jobs = {m: [pool.submit(check_one, args.out, s, m) for s in args.seeds]
            for m in ("legacy", "legacy_16x", "entropy")}
    values = {m: np.stack([j.result() for j in jobs[m]]) for m in jobs}
    results = []
    for w, y in enumerate(targets):
        valid = y > 0
        row = dict(offset=int(offsets[w]), n=int(valid.sum()))
        for m, a in values.items():
            row[m] = dict(nll=float(a[:, w, valid, 0].mean()),
                          top8=float((a[:, w, valid, 2] <= 8).mean()))
            if m != "entropy":
                row["entropy-"+m] = paired(values["entropy"][:, w, :, 0]-a[:, w, :, 0], valid)
        results.append(row)
    (args.out / "check" / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="symbol_edge_feedback output with data and reference scores")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 23])
    p.add_argument("--step", choices=["train", "measure", "summary", "all", "check"], default="all")
    p.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    p.add_argument("--check-offsets", nargs="+", type=int, default=[248300000, 250700000, 252600000])
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.step == "check":
            return check_windows(args, pool)
        if args.step in ("train", "all"):
            jobs = [pool.submit(train_one, args.root, args.out, mode, seed)
                    for mode in MODES for seed in args.seeds]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
        if args.step in ("measure", "all"):
            jobs = [pool.submit(measure, args.root, args.out, mode, seed)
                    for mode in MODES for seed in args.seeds]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
    if args.step != "train":
        summarize(args.root, args.out, args.seeds)


if __name__ == "__main__":
    main()
