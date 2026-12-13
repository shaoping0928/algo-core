"""Compare partitions on the SAME future observations. Trusted local models only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle

import numpy as np

from core.arch.predictive_stages import PredictiveStages, StageHistory
from probes.symbol_circuit_ablation import paired, prepare, WARMUP
from probes.symbol_stage_conditions import FIT, CHECK, EXAMPLES, START
from core.arch.symbol_world import _softmax
from probes.symbol_history_span import nll


TEST = (247700000, 249700000, 251700000)
FINAL = (243100000, 245600000, 248600000)
OFFSETS = sorted(FIT + CHECK + TEST + EXAMPLES + FINAL)
VARIANTS = ("single", "fast", "levels", "joint")
PARENT_DEPTH = CHILD_DEPTH = 3
SPANS = {"near": (0, 8), "far": (8, 32)}


def ema(x, scale):
    result = np.empty_like(x)
    result[0] = x[0]
    for t in range(1, len(x)):
        result[t] = result[t-1] + (x[t]-result[t-1])/scale
    return result


def encode(model, stream, center):
    x = model._rollout_circuit_batch(stream[None, :-1])[0]
    v = model.vocab_size
    fast = np.tanh(x[:, :5*v] @ model.W1 + model.b1)
    remote = x[:, 5*v:] - center
    single = np.abs(remote).argmax(axis=1)
    slow = np.tanh(remote @ model.W_trace)
    smooth = ema(fast, 4.)
    levels = np.column_stack((smooth, slow))
    joint = np.column_stack((levels, smooth-ema(smooth, 16.), slow-ema(slow, 16.)))
    return dict(fast=fast, levels=levels, joint=joint, single=single)


def targets(stream, embedding):
    # Each anchor is the index of the first not-yet-observed input.
    anchor = np.arange(START, len(stream)-31, 8)
    ids = stream[anchor[:, None]+np.arange(32)]
    return anchor-1, {name: embedding[ids[:, a:b]].mean(axis=1) for name, (a, b) in SPANS.items()}


def paths(readings, key, partition):
    if key == "single":
        ids = readings[key]
        return np.column_stack((ids, ids))
    previous = None
    result = []
    for x in readings[key]:
        path = partition.route(x, previous)
        result.append(path)
        previous = path[1]
    return np.asarray(result)


def summarize_paths(ids, fast):
    history = StageHistory()
    prefix = np.empty((len(ids), 2, fast.shape[1]), dtype="f")
    for t, (path, obs) in enumerate(zip(ids, fast)):
        prefix[t] = history.observe(tuple(path), obs)
    assert sum(p.count for p in history.parents) == len(ids)
    assert sum(p.stop-p.first for p in history.parents) == len(history.leaves)
    return prefix.reshape(len(ids), -1)


def extract(args, seed):
    with (args.models/f"slow_{seed}.pkl").open("rb") as f:
        model = pickle.load(f)
    with np.load(args.out/"data.npz") as data:
        assert data["vocab"].tolist() == model.encoder.itos
        train, dev = data["train"], data["dev"]
        np.testing.assert_array_equal(data["offsets"], OFFSETS)
    assert model.seed == seed and model.trace is not None and model.trace.scale == 8.
    assert model.total_tokens_trained == np.count_nonzero(train[1:])
    center = (model.circuit.R*np.bincount(train, minlength=model.vocab_size)/len(train)).astype("f")
    # The target is the frozen projection of direct inputs, without recurrent
    # state, so copying today's slowly decaying voltage cannot solve the task.
    embedding = model.W1[:model.vocab_size].copy()
    np.save(args.out/f"embedding_{seed}.npy", embedding)
    windows = [encode(model, stream, center) for stream in dev]
    samples = [targets(s, embedding) for s in dev[:len(FIT)]]
    y = {k: np.vstack([a[k] for _, a in samples]) for k in SPANS}
    partitions = {}
    for name in VARIANTS[1:]:
        x = np.vstack([r[name][ix] for r, (ix, _) in zip(windows, samples)])
        partitions[name] = PredictiveStages.fit(
            x, y["near"], y["far"], parent_depth=PARENT_DEPTH, child_depth=CHILD_DEPTH)
    for offset, readings in zip(OFFSETS, windows):
        ids = np.stack([paths(readings, k, partitions.get(k)) for k in VARIANTS])
        summaries = np.stack([summarize_paths(path, readings["fast"]) for path in ids])
        np.savez(args.out/f"{offset}_{seed}.npz", ids=ids, fast=readings["fast"],
                 joint=readings["joint"], summaries=summaries)
        print("extracted", offset, seed, flush=True)


def anchor_data(args, seed, offset, stream, embedding):
    idx, future = targets(stream, embedding)
    with np.load(args.out/f"{offset}_{seed}.npz") as saved:
        ids = saved["ids"]
        rows = {"fast_raw": saved["fast"][idx], "joint_raw": saved["joint"][idx]}
        summaries = saved["summaries"]
        for j, name in enumerate(VARIANTS):
            rows[name] = ids[j, idx, 1]
            if name != "single":
                rows[name+"_parent"] = ids[j, idx, 0]
            rows[name+"_summary"] = summaries[j, idx]
    return dict(**rows, **future, labels=stream[idx[:, None]+np.arange(1, 33)])


def linear_predictions(x, y, other):
    # No discrete routing. Check if the summaries add information to the
    # same continuous inputs, using identical regularization for each fit.
    center = x.mean(axis=0, dtype=float)
    std = np.maximum(x.std(axis=0, dtype=float), 1.e-6)
    z = (x-center)/std
    cov = z.T @ z
    cov.flat[::len(cov)+1] += .1*len(x)
    base = y.mean(axis=0)
    weights = np.linalg.solve(cov, z.T @ (y-base))
    return base + ((other-center)/std) @ weights


def group_predictions(labels, query, y, inputs, marginal):
    """Same shrinkage for every partition, same fallback for unseen states."""
    lookup = {int(k): j for j, k in enumerate(np.unique(labels), 1)}
    index = np.array([lookup[int(k)] for k in labels])
    test = np.array([lookup.get(int(k), 0) for k in query])
    counts = np.zeros((len(lookup)+1, len(marginal)))
    np.add.at(counts, (index[:, None], inputs), 1.)
    counts[:, 0] = 0.
    # Sample starts are eight steps apart. A longer window observes the
    # same actual symbol more than once. Normalize the effective counts.
    counts *= 8/inputs.shape[1]
    counts += 512*marginal
    freq = counts / counts.sum(axis=1, keepdims=True)
    sums = np.zeros((len(counts), y.shape[1]))
    np.add.at(sums, index, y)
    sizes = np.bincount(index, minlength=len(counts))[:, None]
    centers = (sums + 64*y.mean(axis=0))/(sizes+64)
    return centers[test], freq[test]


def residual_table(groups, labels, probabilities, size):
    """Accumulate actual vs predicted mass only where the target is known."""
    totals = np.zeros((2, size, probabilities.shape[1]), dtype=float)
    known = np.flatnonzero(labels > 0)
    if len(known):
        order = known[np.argsort(groups[known])]
        keys, starts = np.unique(groups[order], return_index=True)
        np.add.at(totals[0], (groups[order], labels[order]), 1.)
        totals[1, keys] = np.add.reduceat(probabilities[order], starts, axis=0, dtype=float)
    return totals


def next_step(args, seed, streams):
    """One fixed half-log correction. No fitting on evaluation windows."""
    with (args.models/f"slow_{seed}.pkl").open("rb") as f:
        model = pickle.load(f)
    totals, corrections, results = {}, {}, []
    for offset, stream in zip(OFFSETS, streams):
        with np.load(args.out/f"{offset}_{seed}.npz") as saved:
            ids = saved["ids"][:, START-1:]
        labels = stream[START:]
        groups = {name: a[:, 1] for name, a in zip(VARIANTS, ids)}
        groups["joint_parent"] = ids[-1, :, 0]
        groups["pooled"] = np.zeros_like(labels)
        x = model._rollout_circuit_batch(stream[None, :-1])[0, START-1:]
        logits = np.vstack([model._batch_logits(x[t:t+512]) for t in range(0, len(x), 512)])
        del x
        if offset in FIT:
            probs = _softmax(logits)
            for name, values in groups.items():
                size = model.vocab_size if name == "single" else 1 << (PARENT_DEPTH+CHILD_DEPTH+1)
                table = residual_table(values, labels, probs, size)
                totals[name] = totals.get(name, 0.) + table
            continue
        if not corrections:
            for name, (actual, expected) in totals.items():
                corrections[name] = (.5*np.log((actual+4.)/(expected+4.))).astype("f")
        scores = {"known": labels > 0, "base": nll(logits, labels)}
        for name, values in groups.items():
            scores[name] = nll(logits + corrections[name][values], labels)
        results.append(scores)
    np.savez(args.out/f"next_{seed}.npz", **{k: np.stack([r[k] for r in results]) for k in results[0]})


def evaluate(args, seed):
    embedding = np.load(args.out/f"embedding_{seed}.npy")
    with np.load(args.out/"data.npz") as data:
        streams = data["dev"]
        marginal = np.bincount(data["train"], minlength=len(embedding)).astype(float)
    marginal[0] = 0.
    marginal = marginal/marginal.sum()
    rows = [anchor_data(args, seed, off, stream, embedding)
            for off, stream in zip(OFFSETS, streams)]
    fit, query = [{k: np.concatenate([r[k] for r in part]) for k in rows[0]}
                  for part in (rows[:len(FIT)], rows[len(FIT):])]
    for span, (lo, hi) in SPANS.items():
        inputs = fit["labels"][:, lo:hi]
        observed = query["labels"][:, lo:hi]
        known = observed > 0
        y = fit[span]
        scale = np.square(y-y.mean(axis=0)).sum(axis=1).mean()
        scores = {}
        def record(name, predicted, probs=None):
            scores[name+"_mse"] = np.square(query[span]-predicted).sum(axis=1)/scale
            if probs is not None:
                p = probs[np.arange(len(observed))[:, None], observed]
                scores[name+"_nll"] = -np.log(np.maximum(p, 1.e-12))*known
        record("global", y.mean(axis=0), np.broadcast_to(marginal, (len(observed), len(marginal))))
        fit["pooled"] = np.zeros(len(inputs), int)
        query["pooled"] = np.zeros(len(observed), int)
        for key in ("pooled", "single", "fast_parent", "fast", "levels_parent", "levels", "joint_parent", "joint"):
            record(key, *group_predictions(fit[key], query[key], y, inputs, marginal))
        for label, cols in (("raw_fast", ("fast_raw",)), ("raw_joint", ("joint_raw",)),
                            ("raw_single_summary", ("joint_raw", "single_summary")),
                            ("raw_joint_summary", ("joint_raw", "joint_summary"))):
            x, z = (np.column_stack([source[k] for k in cols]) for source in (fit, query))
            record(label, linear_predictions(x, y, z))
        scores["known"] = known
        np.savez(args.out/f"{span}_{seed}.npz", **{key: a.reshape(
            len(OFFSETS)-len(FIT), -1, *a.shape[1:]) for key, a in scores.items()})
    next_step(args, seed, streams)


def report(values, valid, block, pairs):
    """Bootstrap text blocks, keeping window boundaries and paired seeds."""
    valid = valid.reshape(len(valid), -1)
    pad = (-valid.shape[1]) % block
    mask = np.pad(valid, ((0, 0), (0, pad))).ravel()
    result = dict(count=int(valid.sum()), means={}, windows={}, paired={})
    for key, a in values.items():
        avg = a.mean(axis=0).reshape(valid.shape)
        result["means"][key] = float(avg[valid].mean())
        result["windows"][key] = [float(row[m].mean()) if m.any() else None
                                  for row, m in zip(avg, valid)]
    for a, b in pairs:
        diff = (values[a]-values[b]).reshape(-1, *valid.shape)
        padded = np.pad(diff, ((0, 0), (0, 0), (0, pad))).reshape(len(diff), -1)
        result["paired"][a+"-"+b] = paired(padded, mask, block)
    return result


def score_split(args, offsets):
    idx = [OFFSETS[len(FIT):].index(off) for off in offsets]
    out = {"offsets": offsets}
    dominant = []
    for seed in args.seeds:
        rows = []
        for off in offsets:
            with np.load(args.out/f"{off}_{seed}.npz") as saved:
                rows.append(saved["ids"][0, START-1:, 1])
        dominant.append(np.stack(rows))
    for other in dominant[1:]:
        np.testing.assert_array_equal(dominant[0], other)
    unknown = dominant[0] == 0
    for span in (*SPANS, "next"):
        data = []
        for seed in args.seeds:
            with np.load(args.out/f"{span}_{seed}.npz") as saved:
                data.append({k: saved[k][idx] for k in saved.files})
        known = data[0]["known"]
        for r in data:
            np.testing.assert_array_equal(r["known"], known)
        arrays = {k: np.stack([r[k] for r in data]) for k in data[0] if k != "known"}
        if span == "next":
            pairs = [(k, "base") for k in arrays if k != "base"]
            pairs.extend([("joint", "pooled"), ("joint_parent", "pooled"), ("joint", "single")])
            out[span] = report(arrays, known, 256, pairs)
            continue
        mse = {k[:-4]: a for k, a in arrays.items() if k.endswith("_mse")}
        losses = {k[:-4]: a for k, a in arrays.items() if k.endswith("_nll")}
        pairs = [("joint", k) for k in ("single", "fast", "levels", "joint_parent", "raw_joint")]
        pairs.extend([("raw_joint", "raw_fast"), ("raw_joint_summary", "raw_joint"),
                      ("joint_parent", "levels_parent"), ("joint_parent", "single")])
        anchors = np.ones(known.shape[:2], bool)
        out[span+"_mse"] = report(mse, anchors, 32, pairs)
        unk = unknown[:, :8*anchors.shape[1]:8]
        for name, mask in (("unk", unk), ("other", ~unk)):
            if mask.any():
                out[span+"_"+name] = report(mse, mask, 32, [("joint", "single"), ("joint", "fast")])
        pairs = [("joint", k) for k in ("single", "pooled", "global", "levels")]
        pairs.extend([("joint_parent", "pooled"), ("pooled", "global")])
        out[span+"_nll"] = report(losses, known, 32*known.shape[-1], pairs)
    return out


def boundaries(args, seed):
    lengths, trace = {}, {}
    for offset in (*TEST, 246000000):
        with np.load(args.out/f"{offset}_{seed}.npz") as saved:
            ids = saved["ids"]
        for name, path in zip(VARIANTS, ids):
            for level, seq in enumerate(path.T):
                if name == "single" and level == 0:
                    continue
                key = name if level else name+"_parent"
                cuts = np.flatnonzero(np.diff(seq))+1
                if offset in TEST:
                    lengths.setdefault(key, []).extend(np.diff(cuts[cuts >= START-1]))
                else:
                    rel = cuts - (246003312-offset-1)
                    trace[key] = dict(previous=int(rel[rel <= 0][-1]) if np.any(rel <= 0) else None,
                                      following=int(rel[rel > 0][0]) if np.any(rel > 0) else None,
                                      nearby=rel[np.abs(rel) <= 32].tolist())
    stats = {k: dict(n=len(v), median=float(np.median(v)), singleton=float(np.mean(np.asarray(v)==1)))
             for k, v in lengths.items() if v}
    return dict(test_lengths=stats, trace_246003312=trace)


def summarize(args):
    result = {"fit": FIT, "seeds": args.seeds, "start": START, "spans": SPANS,
              "boundaries": {seed: boundaries(args, seed) for seed in args.seeds}}
    for name, offsets in (("check", CHECK), ("test", TEST), ("final", FINAL)):
        result[name] = score_split(args, offsets)
    path = args.out/"summary.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(path)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("results/symbol_parallel_rc_262k"))
    p.add_argument("--source", type=Path, default=Path("results/symbol_edge_262k"))
    p.add_argument("--out", type=Path, default=Path("results/symbol_predictive_stages"))
    p.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 23])
    p.add_argument("--step", choices=("extract", "evaluate", "summary", "all"), default="all")
    args = p.parse_args()
    if args.step in ("extract", "all"):
        with np.load(args.source/"data.npz") as source:
            prepare(argparse.Namespace(out=args.out, corpus=args.corpus, train=len(source["train"]),
                                       vocab=len(source["vocab"]), vocab_from=args.source/"data.npz",
                                       offsets=OFFSETS, length=source["dev"].shape[1]-WARMUP))
        with ProcessPoolExecutor(len(args.seeds)) as pool:
            list(pool.map(extract, [args]*len(args.seeds), args.seeds))
    if args.step in ("evaluate", "all"):
        with ProcessPoolExecutor(len(args.seeds)) as pool:
            list(pool.map(evaluate, [args]*len(args.seeds), args.seeds))
    if args.step in ("all", "summary"):
        summarize(args)


if __name__ == "__main__":
    main()
