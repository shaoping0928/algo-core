"""Causal read-only tests of past prediction errors as cues to retire old traces.

Load only locally trained, trusted parallel-RC checkpoints. Every intervention
changes a read at one time, never a committed state or the next input.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import pickle

import numpy as np

from probes.symbol_circuit_ablation import paired, prepare, WARMUP
from probes.symbol_history_span import START, nll


AGE = 64
RECENT = 8
CHECK = (241100000, 242500000, 243800000)


def read_losses(model, stream, mean):
    """Rows are indexed by the target position, with the first target at AGE+1."""
    v = model.vocab_size
    states = model._rollout_circuit_batch(stream[None, :-1])[0]
    decay, _ = model.trace.coefficients(model.circuit)
    power = decay ** AGE
    rows = []
    for lo in range(AGE, len(states), 256):
        hi = min(lo+256, len(states))
        x = states[lo:hi]
        labels = stream[lo+1:hi+1]
        # Isolate exactly the contribution from before the shared suffix.
        remote = (states[lo-AGE:hi-AGE, 5*v:] - mean) * power
        index = np.arange(len(x))
        node = np.abs(remote).argmax(axis=1)
        col = 5*v + node
        peak = remote[index, node]
        def loss(z):
            return nll(model._batch_logits(z), labels)
        full = loss(x)
        z = x.copy()
        z[:, 5*v:] -= remote
        removed = loss(z)
        z[:, 5*v:] = x[:, 5*v:] - .5*remote
        reduced = loss(z)
        z[:, 5*v:] = x[:, 5*v:]
        z[index, col] -= peak
        single = loss(z)
        rows.append(np.stack((full, removed, reduced, single, node, peak)))
    return np.concatenate(rows, axis=1)


def measure(args, group, seed):
    with (args.models / f"slow_{seed}.pkl").open("rb") as f:
        model = pickle.load(f)
    assert model.seed == seed and model.trace.scale == 8 and model.propagation == "conditional"
    root = {"dev": args.source, "prior": args.models/"check", "fresh": args.out}[group]
    with np.load(root / "data.npz") as data:
        train, dev = data["train"], data["dev"]
        assert model.encoder.itos == data["vocab"].tolist()
        assert model.total_tokens_trained == np.count_nonzero(train[1:])
    mean = (model.circuit.R * np.bincount(train, minlength=model.vocab_size)/len(train)).astype("f")
    windows = np.stack([read_losses(model, stream, mean) for stream in dev])
    if group != "fresh":
        source = args.models if group == "dev" else root
        with np.load(source / f"slow_{seed}_delta.npz") as saved:
            np.testing.assert_allclose((windows[:, 1]-windows[:, 0])[:, START-AGE-1:],
                                       saved["trace_64"], atol=1e-5)
    np.save(args.out / f"{group}_{seed}.npy", windows)
    return group, seed


def signals(rows, known):
    """At t, score only completed observations in [t-k,t). Never inspect y[t]."""
    full, removed, _, single, node, _ = rows
    def past(values, width, shift=0):
        left = np.pad(values, (width+shift, 0))[:len(values)+width-1]
        return np.lib.stride_tricks.sliding_window_view(left, width)

    def average(values, width, shift=0, same_node=False):
        keep = past(known, width, shift).copy()
        if same_node:
            keep &= past(node, width, shift) == node[:, None]
        n = keep.sum(axis=1)
        return (past(values, width, shift)*keep).sum(axis=1) / np.maximum(n, 1)

    return dict(shock=(average(full, 1)-average(full, AGE, 1))*past(known, 1)[:, 0],
                burst=(average(full, RECENT)-average(full, AGE, RECENT))*past(known, RECENT).any(axis=1),
                credit=average(full-removed, RECENT),
                node=average(full-single, RECENT, same_node=True))


def hold(triggers, steps):
    """Non-overlapping episodes, no extension from triggers inside an episode."""
    active = np.zeros_like(triggers, dtype=bool)
    for fired, row in zip(triggers, active):
        for t in np.flatnonzero(fired):
            if not row[t]:
                row[t:t+steps] = True
    return active


def action_stats(gain, act, known):
    """Gain = full NLL minus intervention NLL. Inactive decisions count as zero."""
    realized = gain * act
    fired = act[:, known]
    used = gain[:, known][fired]
    # Expected gain of a random mask with matched per-seed coverage.
    random = fired.mean(axis=1) * gain[:, known].mean(axis=1)
    return dict(rate=float(fired.mean()), n=int(fired.sum()),
                conditional=float(used.mean()) if used.size else None,
                random=float(random.mean()),
                benefit=float(np.maximum(realized[:, known], 0).mean()),
                cost=float(np.maximum(-realized[:, known], 0).mean()),
                by_seed=realized[:, known].mean(axis=1).tolist(), **paired(realized, known))


def summarize(args):
    report = dict(age=AGE, recent=RECENT, seeds=args.seeds, windows=[])
    thresholds = {}
    for group, root in (("dev", args.source), ("prior", args.models/"check"), ("fresh", args.out)):
        with np.load(root / "data.npz") as data:
            dev, offsets, vocab = data["dev"], data["offsets"], data["vocab"]
        cache = np.stack([np.load(args.out/f"{group}_{s}.npy") for s in args.seeds])
        skip = START-AGE-1
        scores = {}
        for w, stream in enumerate(dev):
            known = stream[AGE+1:] > 0
            per_seed = [signals(row, known) for row in cache[:, w]]
            for key in per_seed[0]:
                scores.setdefault(key, []).append(np.stack([s[key][skip:] for s in per_seed]))
        if group == "dev":
            # Set the same approximate intervention budget per signal and seed.
            # Thresholds use all prefixes, including those with an unknown next input.
            for key, windows in scores.items():
                thresholds[key] = np.quantile(np.concatenate(windows, axis=1), .9, axis=1)
            report["thresholds"] = {k: v.tolist() for k, v in thresholds.items()}
        for w, stream in enumerate(dev):
            known = stream[START:] > 0
            full, removed, reduced, single, nodes, peaks = cache[:, w, :, skip:].transpose(1, 0, 2)
            gain = dict(half=full-reduced, remove=full-removed, single=full-single)
            actions = {k: v[w] > thresholds[k][:, None] for k, v in scores.items()}
            actions["always"] = np.ones_like(full, dtype=bool)
            entry = dict(group=group, offset=int(offsets[w]), n=int(known.sum()), policies={})
            entry["hold"] = {}
            for name, act in actions.items():
                entry["policies"][name] = {k: action_stats(g, act, known) for k, g in gain.items()}
                if name != "always":
                    g = gain["single" if name == "node" else "half"]
                    entry["hold"][name] = {h: action_stats(g, hold(act, h), known) for h in (8, 32, 64)}
            # Evaluate by previously observed input concentration only. Never
            # send these retrospective slices to the controller.
            recent = np.lib.stride_tricks.sliding_window_view(stream[:-1], RECENT)[START-RECENT:]
            dense = np.max((recent[:, :, None] == recent[:, None, :]).sum(axis=2), axis=1) >= RECENT//2
            entry["slices"] = {}
            for kind, subset in (("concentrated", dense), ("ordinary", ~dense)):
                mask = known & subset
                if mask.any():
                    entry["slices"][kind] = dict(n=int(mask.sum()), policies={
                        name: action_stats(gain["single" if name == "node" else "half"], act, mask)
                        for name, act in actions.items()})
            for boundary in args.boundary:
                pivot = int(boundary-offsets[w]-START)
                if not 64 <= pivot <= len(known)-128:
                    continue
                detail = dict(boundary=boundary)
                entry.setdefault("examples", []).append(detail)
                detail["segments"] = []
                for a, b in ((-64, 0), (0, 8), (8, 64), (64, 128)):
                    sl = slice(pivot+a, pivot+b)
                    mask = known[sl]
                    segment = dict(span=[a, b], known=int(mask.sum()), policies={})
                    for name, act in actions.items():
                        g = gain["single" if name == "node" else "half"]
                        segment["policies"][name] = dict(
                            rate=float(act[:, sl].mean()),
                            gain=float((g[:, sl]*act[:, sl])[:, mask].mean()) if mask.any() else None)
                    detail["segments"].append(segment)
                detail["trace"] = []
                for t in range(pivot-3, pivot+12):
                    detail["trace"].append(dict(
                        position=t+boundary-pivot, target=str(vocab[stream[t+START]]),
                        node=str(vocab[int(nodes[0, t])]), remote=float(peaks[0, t]),
                        prob=np.exp(-full[:, t]).tolist() if known[t] else None,
                        single_prob=np.exp(-single[:, t]).tolist() if known[t] else None,
                        prev_loss=full[:, t-1].tolist() if known[t-1] else None,
                        decisions={k: v[:, t].tolist() for k, v in actions.items()},
                        actual={k: g[:, t].tolist() for k, g in gain.items()} if known[t] else None))
            report["windows"].append(entry)
    (args.out/"summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("results/symbol_parallel_rc_262k"))
    p.add_argument("--source", type=Path, default=Path("results/symbol_edge_262k"))
    p.add_argument("--out", type=Path, default=Path("results/symbol_trace_feedback"))
    p.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 23])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--boundary", type=int, nargs="+", default=[],
                   help="optional absolute positions for retrospective replay")
    p.add_argument("--step", choices=("all", "measure", "summary"), default="all")
    args = p.parse_args()
    if args.step != "summary":
        with np.load(args.source/"data.npz") as old, np.load(args.models/"check"/"data.npz") as prior:
            np.testing.assert_array_equal(old["train"], prior["train"])
            length = old["dev"].shape[1]
            if any(abs(i-j) < length for i in CHECK for j in [*old["offsets"], *prior["offsets"]]):
                raise ValueError("overlapping test windows")
            prepare(argparse.Namespace(out=args.out, corpus=args.corpus, train=len(old["train"]),
                                       vocab=len(old["vocab"]), vocab_from=args.source/"data.npz",
                                       offsets=CHECK, length=length-WARMUP))
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(measure, args, group, s) for group in ("dev", "prior", "fresh")
                    for s in args.seeds]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
    if args.step != "measure":
        summarize(args)


if __name__ == "__main__":
    main()
