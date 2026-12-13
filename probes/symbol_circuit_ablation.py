"""Paired readout and circuit interventions for the native discrete world."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from core.arch.edges import EdgeBank
from core.arch.symbol_world import SymbolEncoder, SymbolWorldModel, _softmax


CHANNELS = ("current", "cap", "int", "diff", "out")
MASKS = {
    "current_only": CHANNELS[1:],
    "current_cap": CHANNELS[2:],
    "current_cap_int": CHANNELS[3:],
    **{"no_" + name: (name,) for name in CHANNELS},
}
VARIANTS = ("full", "no_edges", "shuffled_edges", "uniform_rc", *MASKS)
WARMUP = 128


class ProbeWorld(SymbolWorldModel):
    """Preserve shapes, initial parameters, batch order and optimizer settings."""

    def __init__(self, vocab, seed, variant):
        encoder = SymbolEncoder(vocab)
        super().__init__(encoder, encoder.build_node_bank(), EdgeBank(),
                         seed=seed, hidden_dim=64, batch_size=256)
        self.variant = variant
        if variant == "no_edges":
            self.circuit.coupling_gain = 0.

    def _refresh_edges_from_stream(self, arr):
        if self.variant == "shuffled_edges":
            # Relabel the entire training graph without changing degree or weights.
            ids = np.arange(self.vocab_size)
            np.random.default_rng(802).shuffle(ids[1:])
            arr = ids[arr]
        super()._refresh_edges_from_stream(arr)

    def _adapt_node_time_constants(self, arr):
        super()._adapt_node_time_constants(arr)
        if self.variant == "uniform_rc":
            for a in (self.circuit.R, self.circuit.C):
                a.fill(a[arr].mean())
        if self.variant == "mean_edges":
            # Solve the mean linear recurrence under the training marginal.
            # The stationary contribution to cap and int is identical. Add
            # this offset to uncoupled features, keeping actual token drives.
            p = np.bincount(arr, minlength=self.vocab_size) / len(arr)
            mat = self._get_coupling()
            cap = self.circuit.R * p
            for _ in range(500):
                updated = self.circuit.R * (p + cap @ mat)
                if np.abs(updated-cap).max() < 1e-12:
                    break
                cap = updated
            else:
                raise ValueError("mean coupling failed to converge")
            self.offset = (updated - self.circuit.R * p).astype(np.float32)
            self.circuit.coupling_gain = 0.
            self._coupling_cache = self._coupling_csr_cache = None

    def _rollout_circuit_window_cpu(self, sym_window, state=None):
        x, state = super()._rollout_circuit_window_cpu(sym_window, state)
        # Mask only the input to the readout, never mutate the recurrent state.
        for name in MASKS.get(self.variant, ()):
            x[..., channel(self.vocab_size, name)] = 0.
        if self.variant == "mean_edges":
            cap, integ, diff, out = (x[..., channel(self.vocab_size, n)] for n in CHANNELS[1:])
            cap += self.offset
            integ += self.offset
            cf = self.circuit
            out[:] = np.tanh(cf.w_cap * cap + cf.w_int * integ + cf.w_diff * diff)
        return x, state


def channel(v, name):
    return slice(0, v) if name == "current" else slice(v + CHANNELS.index(name) - 1, None, 4)


def prepare(args):
    offsets = sorted(args.offsets)
    with args.corpus.open(encoding="utf8", errors="replace") as f:
        train = f.read(args.train)
        if len(train) != args.train:
            raise ValueError("training text truncated")
        vocabulary_source = getattr(args, "vocab_from", None)
        if vocabulary_source:
            with np.load(vocabulary_source) as earlier:
                vocab = earlier["vocab"].tolist()
                if len(vocab) != args.vocab or not np.array_equal(
                    SymbolEncoder(vocab).encode_text(train[:len(earlier["train"])]), earlier["train"]
                ):
                    raise ValueError("expected the same vocabulary size and training prefix")
        else:
            vocab = ["<UNK>"] + [c for c, _ in Counter(train).most_common(args.vocab - 1)]
        enc = SymbolEncoder(vocab)
        windows = []
        pos = len(train)
        for start in offsets:
            if start < pos:
                raise ValueError("overlapping windows")
            while pos < start:
                chunk = f.read(min(start - pos, 4_000_000))
                if not chunk:
                    raise ValueError("offset beyond corpus")
                pos += len(chunk)
            text = f.read(WARMUP + args.length)
            if len(text) != WARMUP + args.length:
                raise ValueError("evaluation text truncated")
            pos += len(text)
            windows.append(text)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(args.out / "data.npz", train=enc.encode_text(train), vocab=vocab,
             offsets=offsets, text=windows, dev=[enc.encode_text(t) for t in windows])


def score(model, dev):
    rows = []
    for stream in dev:
        state = None
        parts = []
        for i in range(0, len(stream)-1, 512):
            x, state = model._rollout_circuit_window_cpu(stream[None, i:min(i+512, len(stream)-1)], state)
            y = stream[i+1:i+1+x.shape[1]]
            probs = _softmax(model._batch_logits(x[0]))
            p = probs[np.arange(len(y)), y]
            top = probs.argmax(axis=1)
            rank = 1 + (probs > p[:, None]).sum(axis=1)
            parts.append(np.stack([-np.log(np.maximum(p, 1e-12)), top, rank], axis=1))
        rows.append(np.concatenate(parts)[WARMUP-1:])
    return np.stack(rows)


def train_one(out, seed, variant):
    now = perf_counter()
    with np.load(out / "data.npz") as data:
        train, dev = data["train"], data["dev"]
        model = ProbeWorld(data["vocab"].tolist(), seed, variant)
    model.fit_stream(train, epochs=1, stream_chunks=32, window_steps=128)
    assert model.total_tokens_trained == np.count_nonzero(train[1:])
    result = score(model, dev)
    params = {k: getattr(model, k) for k in ("W1", "b1", "W2", "b2")} if variant == "full" else {}
    np.savez(out / f"{seed}_{variant}.npz", scores=result, **params)
    return seed, variant, round(perf_counter()-now, 2), int(model.total_tokens_trained)


def restored(out, seed, variant):
    with np.load(out / "data.npz") as data, np.load(out / f"{seed}_full.npz") as saved:
        model = ProbeWorld(data["vocab"].tolist(), seed, variant)
        train = data["train"]
        model._refresh_edges_from_stream(train)
        model._adapt_node_time_constants(train)
        for key in ("W1", "b1", "W2", "b2"):
            setattr(model, key, saved[key])
    return model


def frozen_one(out, seed, variant):
    model = restored(out, seed, variant)
    if variant == "fold_diff":
        # v_diff = v_cap - v_int. Keep the nonlinear output unchanged.
        w = model.W1
        diff = w[channel(model.vocab_size, "diff")]
        w[channel(model.vocab_size, "cap")] += diff
        w[channel(model.vocab_size, "int")] -= diff
        diff.fill(0)
    with np.load(out / "data.npz") as data:
        scores = score(model, data["dev"])
    np.savez(out / f"{seed}_frozen_{variant}.npz", scores=scores)
    return seed, variant


def paired(delta, valid, block=256):
    """Resample aligned text blocks, averaging seeds before resampling."""
    delta = delta.mean(axis=0)
    rng = np.random.default_rng(314)
    sums = np.add.reduceat(delta * valid, np.arange(0, len(valid), block))
    counts = np.add.reduceat(valid.astype(int), np.arange(0, len(valid), block))
    draws = rng.integers(len(sums), size=(4000, len(sums)))
    n = counts[draws].sum(axis=1)
    boot = sums[draws].sum(axis=1)[n > 0] / n[n > 0]
    return dict(delta=float(delta[valid].mean()), ci=np.quantile(boot, [.025, .975]).tolist())


def trace_examples(out, seeds, summary):
    """Clamp the same real prefix, turning off propagation for only its last k steps."""
    with np.load(out / "data.npz") as data:
        vocab, dev = data["vocab"], data["dev"]
    models = [restored(out, seed, "full") for seed in seeds]
    off = restored(out, seeds[0], "no_edges")
    for stream, window in zip(dev, summary["windows"]):
        for ex in window["examples"]:
            pos = ex["position"] - window["offset"]
            ex["encoded"] = vocab[stream[pos-len(ex["prefix"]):pos]].tolist()
            start = pos - WARMUP
            state = None
            for i in range(0, start, 512):
                _, state = models[0]._rollout_circuit_window_cpu(stream[None, i:min(i+512, start)], state)
            full, _ = models[0]._rollout_circuit_window_cpu(stream[None, start:pos], state)
            ex["last_steps_off"] = {}
            for k in (0, 1, 2, 4, 8, 16, 32, 64, WARMUP):
                x = full
                if k:
                    before = state if k == WARMUP else tuple(
                        full[:, -k-1, channel(len(vocab), name)] for name in ("cap", "int"))
                    x, _ = off._rollout_circuit_window_cpu(stream[None, pos-k:pos], before)
                probs = np.stack([m.predict_probs(x[0, -1]) for m in models])
                top = vocab[probs.argmax(axis=1)].tolist()
                prob = probs[:, stream[pos]].tolist()
                if not k:
                    np.testing.assert_allclose(prob, ex["scores"]["full"]["prob"], atol=1e-6)
                    assert top == ex["scores"]["full"]["top"]
                ex["last_steps_off"][k] = dict(top=top, prob=prob)


def summarize(out, seeds):
    with np.load(out / "data.npz") as data:
        offsets, labels, raw = data["offsets"], data["dev"][:, WARMUP:], data["text"]
        vocab = data["vocab"]
        counts = np.bincount(data["train"], minlength=len(vocab))
    names = [*VARIANTS, *["frozen_" + v for v in (*VARIANTS, "fold_diff", "mean_edges")]]
    results = {}
    for name in names:
        rows = []
        for seed in seeds:
            with np.load(out / f"{seed}_{name}.npz") as saved:
                rows.append(saved["scores"])
        results[name] = np.stack(rows)
    base = results["full"]
    np.testing.assert_array_equal(base, results["frozen_full"])
    summary = dict(seeds=seeds, windows=[])
    for i, (offset, y) in enumerate(zip(offsets, labels)):
        valid = y > 0
        scores = {}
        for name, rows in results.items():
            x = rows[:, i]
            delta = x[:, :, 0] - base[:, i, :, 0]
            scores[name] = dict(nll=float(x[:, valid, 0].mean()),
                                top1=float((x[:, valid, 1] == y[valid]).mean()),
                                top8=float((x[:, valid, 2] <= 8).mean()),
                                per_seed=delta[:, valid].mean(axis=1).tolist(),
                                **paired(delta, valid))
        frequent = np.isin(y, np.argsort(-counts[1:])[:16]+1)
        groups = {}
        for key, mask in (("frequent", frequent), ("rest", valid & ~frequent)):
            if not mask.any():
                continue
            groups[key] = dict(count=int(mask.sum()), **{
                name: paired(results[name][:, i, :, 0] - base[:, i, :, 0], mask)
                for name in ("no_edges", "frozen_no_edges", "frozen_mean_edges")})
        examples = []
        # Illustrate both directions. Require the flip to survive retraining
        # for every seed, and select by the smaller paired effect.
        for sign in (1, -1):
            keep = valid.copy()
            strength = np.full(len(y), np.inf)
            for name in ("frozen_no_edges", "no_edges"):
                ref, off = base[:, i], results[name][:, i]
                flip = ((ref[:, :, 1] == y) == (sign == 1)) & ((off[:, :, 1] == y) == (sign == -1))
                keep &= flip.all(axis=0)
                strength = np.minimum(strength, (sign * (off[:, :, 0]-ref[:, :, 0])).min(axis=0))
            if keep.any():
                j = int(np.argmax(np.where(keep, strength, -np.inf)))
                pos = j + WARMUP
                examples.append(dict(position=int(offset)+pos, count=int(keep.sum()),
                                     prefix=raw[i][pos-18:pos], target=raw[i][pos],
                                     scores={name: dict(top=vocab[results[name][:, i, j, 1].astype(int)].tolist(),
                                                       prob=np.exp(-results[name][:, i, j, 0]).tolist())
                                             for name in ("full", "frozen_no_edges", "no_edges", "frozen_mean_edges")}))
        summary["windows"].append(dict(offset=int(offset), targets=int(valid.sum()),
                                       length=len(y), scores=scores, groups=groups, examples=examples))
    trace_examples(out, seeds, summary)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    parser.add_argument("--train", type=int, default=262144)
    parser.add_argument("--vocab", type=int, default=1024)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--offsets", nargs="+", type=int, default=[257000000, 259000000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 23])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--frozen-only", action="store_true")
    args = parser.parse_args()
    if not args.frozen_only:
        prepare(args)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if not args.frozen_only:
            jobs = [pool.submit(train_one, args.out, seed, variant)
                    for variant in VARIANTS for seed in args.seeds]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
        jobs = [pool.submit(frozen_one, args.out, seed, variant)
                for variant in (*VARIANTS, "fold_diff", "mean_edges") for seed in args.seeds]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    summarize(args.out, args.seeds)


if __name__ == "__main__":
    main()
