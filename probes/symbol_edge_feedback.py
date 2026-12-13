"""Compare signed predictive edges with recurrent coupling on matched real prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np

from core.arch import build_symbol_world
from probes.symbol_circuit_ablation import prepare, score, paired, WARMUP

MODES = ("circuit", "off", "edge", "conditional")


class EarlierState:
    """Swap only the edge context, using the same source at least 128 steps back."""

    def __init__(self, model):
        self.model = model
        self._rollout_circuit_window_cpu = model._rollout_circuit_window_cpu
        self.reset()

    def reset(self):
        self.recent = []
        self.last = {}
        self.eligible = []

    def _batch_logits(self, x):
        m = self.model
        h = np.tanh(x @ m.W1 + m.b1)
        logits = h @ m.W2 + m.b2
        swapped = h.copy()
        for i, source in enumerate(x[:, :m.vocab_size].argmax(axis=1)):
            if len(self.recent) == WARMUP:
                old, context = self.recent.pop(0)
                self.last[old] = context
            self.eligible.append(source in self.last and source != 0)
            if source in self.last:
                swapped[i] = self.last[source]
            self.recent.append((source, h[i].copy()))
        m.edge_readout.forward(x, swapped, logits)
        return logits


def run(out, seed, mode, save_model=False):
    with np.load(out / "data.npz") as data:
        vocab, train, dev = data["vocab"].tolist(), data["train"], data["dev"]
    model = build_symbol_world(vocab, hidden_dim=64, batch_size=256, seed=seed, propagation=mode)
    start = perf_counter()
    model.fit_stream(train, epochs=1, stream_chunks=32, window_steps=128,
                     log_every=1000 if save_model else 0)
    elapsed = perf_counter()-start
    assert model.total_tokens_trained == np.count_nonzero(train[1:])
    if save_model:
        path = out / f"{seed}_{mode}.pkl"
        with path.with_suffix(".tmp").open("wb") as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
        path.with_suffix(".tmp").replace(path)
    results = dict(scores=score(model, dev), seconds=elapsed, targets=model.total_tokens_trained)
    head = model.edge_readout
    if head is not None:
        results.update(weights=head.weights.copy(), targets_by_source=head.targets,
                       indices=head.indices)
        if head.context_dim:
            control = EarlierState(model)
            earlier, eligible = [], []
            for stream in dev:
                control.reset()
                earlier.append(score(control, [stream])[0])
                eligible.append(control.eligible[WARMUP-1:])
            results.update(earlier=np.stack(earlier), eligible=np.asarray(eligible))
            head.weights[:, 1:] = 0
            results["bias_only"] = score(model, dev)
        head.weights.fill(0)
        results["muted"] = score(model, dev)
    np.savez(out / f"{seed}_{mode}.npz", **results)
    return seed, mode, elapsed


def summarize(out, seeds):
    with np.load(out / "data.npz") as data:
        labels = data["dev"][:, WARMUP:]
        offsets, vocab, raw = data["offsets"], data["vocab"], data["text"]
        encoded = data["dev"]
    runs = {}
    timing = {}
    eligible = None
    for mode in MODES:
        for seed in seeds:
            with np.load(out / f"{seed}_{mode}.npz") as saved:
                timing.setdefault(mode, []).append(float(saved["seconds"]))
                if "eligible" in saved:
                    if eligible is not None:
                        np.testing.assert_array_equal(eligible, saved["eligible"])
                    eligible = saved["eligible"]
                for name in ("scores", "muted", "bias_only", "earlier"):
                    if name in saved:
                        key = mode if name == "scores" else f"{mode}_{name}"
                        runs.setdefault(key, []).append(saved[name])
    if eligible is None:
        raise ValueError("missing matched context control")
    report = dict(seeds=seeds, seconds=timing, windows=[])
    for i, (offset, y) in enumerate(zip(offsets, labels)):
        valid = y > 0
        scores = {k: np.stack(v)[:, i] for k, v in runs.items()}
        window = dict(offset=int(offset), valid=int(valid.sum()), metrics={}, pairs={}, examples=[])
        match = valid & eligible[i]
        if match.any():
            live, old = scores["conditional"], scores["conditional_earlier"]
            diff = live[:, :, 0] - old[:, :, 0]
            window["same_source"] = dict(n=int(match.sum()), **paired(diff, match))
            window["state_swaps"] = []
            for helped in (True, False):
                keep = match & ((live[:, :, 1] == y) == helped).all(axis=0)
                keep &= ((old[:, :, 1] == y) != helped).all(axis=0)
                if not keep.any():
                    continue
                strength = (diff * (-1 if helped else 1)).min(axis=0)
                j = int(np.where(keep, strength, -np.inf).argmax())
                pos = j + WARMUP
                prev = int(np.flatnonzero(encoded[i, :j] == encoded[i, pos-1])[-1])
                window["state_swaps"].append(dict(
                    helped=helped, count=int(keep.sum()), position=int(offset)+pos,
                    prefix=raw[i][pos-15:pos], other=raw[i][max(0, prev-14):prev+1],
                    distance=pos-1-prev, target=raw[i][pos],
                    top=vocab[live[:, j, 1].astype(int)].tolist(),
                    swapped_top=vocab[old[:, j, 1].astype(int)].tolist(),
                    prob=np.exp(-live[:, j, 0]).tolist(), swapped_prob=np.exp(-old[:, j, 0]).tolist()))
        for name, rows in scores.items():
            window["metrics"][name] = dict(nll=float(rows[:, valid, 0].mean()),
                                           top1=float((rows[:, valid, 1] == y[valid]).mean()),
                                           top8=float((rows[:, valid, 2] <= 8).mean()))
        for name, ref in (("edge", "off"), ("conditional", "circuit"),
                          ("conditional", "off"), ("conditional", "edge"),
                          ("conditional", "conditional_muted"), ("conditional", "conditional_bias_only")):
            diff = scores[name][:, :, 0] - scores[ref][:, :, 0]
            window["pairs"][f"{name}-{ref}"] = dict(per_seed=diff[:, valid].mean(axis=1).tolist(),
                                                     **paired(diff, valid))
        # Same weights, same preceding state. Only the contextual term changes.
        for helped in (True, False):
            live, static = scores["conditional"], scores["conditional_bias_only"]
            pick = valid & ((live[:, :, 1] == y) == helped).all(axis=0)
            pick &= ((static[:, :, 1] == y) != helped).all(axis=0)
            if not pick.any():
                continue
            delta = (static[:, :, 0] - live[:, :, 0]) * (1 if helped else -1)
            j = int(np.where(pick, delta.min(axis=0), -np.inf).argmax())
            pos = j + WARMUP
            window["examples"].append(dict(
                helped=helped, count=int(pick.sum()), position=int(offset)+pos,
                prefix=raw[i][pos-16:pos], encoded=vocab[encoded[i, pos-16:pos]].tolist(),
                target=raw[i][pos], top=vocab[live[:, j, 1].astype(int)].tolist(),
                static_top=vocab[static[:, j, 1].astype(int)].tolist(),
                earlier_top=vocab[scores["conditional_earlier"][:, j, 1].astype(int)].tolist(),
                eligible=bool(match[j]), prob=np.exp(-live[:, j, 0]).tolist(),
                static_prob=np.exp(-static[:, j, 0]).tolist()))
        report["windows"].append(window)
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    parser.add_argument("--train", type=int, default=262144)
    parser.add_argument("--vocab", type=int, default=1024)
    parser.add_argument("--vocab-from", type=Path, help="Reuse vocabulary of an earlier data.npz")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--offsets", nargs="+", type=int, default=[256400000, 257000000, 259000000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 23])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        prepare(args)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run, args.out, seed, mode, args.save_model)
                    for mode in reversed(MODES) for seed in args.seeds]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
    summarize(args.out, args.seeds)


if __name__ == "__main__":
    main()
