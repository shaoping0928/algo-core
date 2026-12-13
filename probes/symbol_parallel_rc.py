"""Matched models with a gated parallel node trace. Load only trusted local checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np

from core.arch import build_symbol_world
from core.arch.symbol_world import _softmax
from probes.symbol_circuit_ablation import paired, prepare, score, WARMUP
from probes.symbol_edge_rollouts import generate_rows, prompts
from probes.symbol_history_span import START, nll, replace_state, state, transfers


SCALES = {"base": None, "fast": 1., "slow": 8.}
LAGS = (8, 16, 32, 64, 128)


def train(root, out, name, seed):
    with np.load(root / "data.npz") as data:
        train_ids, vocab, dev = data["train"], data["vocab"].tolist(), data["dev"]
    model = build_symbol_world(vocab, hidden_dim=64, batch_size=256, seed=seed,
                               propagation="conditional", trace_scale=SCALES[name])
    start = perf_counter()
    model.fit_stream(train_ids, epochs=1, stream_chunks=32, window_steps=128)
    assert model.total_tokens_trained == np.count_nonzero(train_ids[1:])
    scores = score(model, dev)
    if name == "base":
        with np.load(root / f"{seed}_conditional.npz") as original:
            np.testing.assert_allclose(scores, original["scores"], atol=1e-5, rtol=1e-6)
    with (out / f"{name}_{seed}.pkl").open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    np.savez(out / f"{name}_{seed}.npz", scores=scores)
    return name, seed, round(perf_counter()-start, 1)


def interventions(model, stream, donor, mean, fixed_gate, saved):
    v = model.vocab_size
    full = model._rollout_circuit_window_cpu(stream[None, :-1])[0][0]
    table = transfers(model, max(LAGS))
    results = {}
    if model.trace is not None:
        decay, _ = model.trace.coefficients(model.circuit)
        other = model._rollout_circuit_window_cpu(donor[None, :-1])[0][0, :, 5*v:].copy()
        if model.trace.scale == 1.:
            np.testing.assert_array_equal(full[:, 5*v:], full[:, v:5*v:4])
    for lo in range(START-1, len(full), 256):
        hi = min(lo+256, len(full))
        x, y = full[lo:hi], stream[lo+1:hi+1]
        h, tape = model._hidden(x)
        def loss(hidden):
            logits = hidden @ model.W2 + model.b2
            model.edge_readout.forward(x, hidden, logits)
            return nll(logits, y)
        ref = loss(h)
        np.testing.assert_allclose(ref, saved[lo+1-START:hi+1-START, 0], atol=1e-5)
        block = {}
        if tape is not None:
            fast, trace, projection, gate = tape
            block["mute"] = loss(np.tanh(fast)) - ref
            block["fixed_gate"] = loss(np.tanh(fast + fixed_gate * projection)) - ref
            block["gate"] = gate.mean(axis=1)
            block["gate_variation"] = np.abs(gate - fixed_gate).mean(axis=1)
        for k in LAGS:
            # Change only the past before the common suffix. For the two
            # capacitor interventions keep the entire primary path fixed.
            before = full[lo-k:hi-k]
            primary = replace_state(model, x[:, :5*v], state(before[:, :5*v], v),
                                    (mean, mean), table[k])
            if tape is not None:
                power = decay ** k
                earlier = before[:, 5*v:]
                altered = trace + (mean - earlier) * power
                mismatch = trace + (other[lo-k:hi-k] - earlier) * power
                for label, changed in (("trace", altered), ("swap", mismatch)):
                    block[f"{label}_{k}"] = loss(np.tanh(fast + gate * (changed @ model.W_trace))) - ref
                primary = np.concatenate((primary, altered), axis=1)
            block[f"all_{k}"] = loss(model._hidden(primary)[0]) - ref
            if lo == START-1:
                init = (mean[None],) * (2 if tape is None else 3)
                suffix = stream[None, lo-k+1:lo+1]
                actual = model._rollout_circuit_window_cpu(suffix, init)[0][0, -1]
                np.testing.assert_allclose(primary[0], actual, atol=3e-6)
                if tape is not None:
                    init = (mean[None], mean[None], other[lo-k:lo-k+1])
                    swapped = model._rollout_circuit_window_cpu(suffix, init)[0][0, -1]
                    np.testing.assert_allclose(mismatch[0], swapped[5*v:], atol=3e-6)
        for key, values in block.items():
            results.setdefault(key, []).append(values)
    return {key: np.concatenate(parts) for key, parts in results.items()}


def measure(root, out, name, seed, checkpoints=None):
    with ((checkpoints or out) / f"{name}_{seed}.pkl").open("rb") as f:
        model = pickle.load(f)
    with np.load(root / "data.npz") as data:
        train_ids, dev, items = data["train"], data["dev"], prompts(data)
        assert data["vocab"].tolist() == model.encoder.itos
        assert model.total_tokens_trained == np.count_nonzero(train_ids[1:])
    if checkpoints:
        np.savez(out / f"{name}_{seed}.npz", scores=score(model, dev))
    with np.load(out / f"{name}_{seed}.npz") as saved:
        scores = saved["scores"][:, START-WARMUP:]
    mean = (model.circuit.R * np.bincount(train_ids, minlength=model.vocab_size) / len(train_ids)).astype("f")
    donors = train_ids[:dev.size].reshape(dev.shape)
    fixed_gate = None
    if model.trace is not None:
        # Fix each hidden coordinate at its mean gate on a training prefix.
        carry, gates = None, []
        for i in range(0, 8192, 512):
            x, carry = model._rollout_circuit_window_cpu(train_ids[None, i:i+512], carry)
            gates.append(model._hidden(x[0])[1][-1])
        fixed_gate = np.concatenate(gates)[START:].mean(axis=0)
    windows = [interventions(model, s, d, mean, fixed_gate, saved)
               for s, d, saved in zip(dev, donors, scores)]
    np.savez(out / f"{name}_{seed}_delta.npz",
             **{key: np.stack([w[key] for w in windows]) for key in windows[0]})
    if checkpoints:
        items = [item for item in items if item["kind"] == "corpus"]
    rows = generate_rows(model, items)
    (out / f"{name}_{seed}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    return name, seed


def trace_node(root, out, checkpoints, seeds, start, boundary):
    """Remove the strongest parallel potential at a chosen boundary, read only."""
    with np.load(root / "data.npz") as data:
        offsets, dev, vocab = data["offsets"], data["dev"], data["vocab"]
    match = np.flatnonzero((offsets < start) & (offsets + dev.shape[1] >= boundary+128))
    if len(match) != 1 or start >= boundary:
        raise ValueError("need an ordered pair of positions with 128 subsequent targets")
    w = match[0]
    stream = dev[w]
    first, stop = int(start-offsets[w]), int(boundary-offsets[w])
    report = []
    for seed in seeds:
        with (checkpoints / f"slow_{seed}.pkl").open("rb") as f:
            m = pickle.load(f)
        v = m.vocab_size
        x = m._rollout_circuit_batch(stream[None, :stop+127])[0, first-1:]
        y = stream[first:stop+128]
        pivot = stop-first
        node = int(x[pivot, 5*v:].argmax())
        orig = _softmax(m._batch_logits(x))
        row = dict(seed=seed, node=int(node), symbol=str(vocab[node]), target=str(vocab[y[pivot]]),
                   fast=float(x[pivot, v+4*node]), slow=float(x[pivot, 5*v+node]),
                   gate=float(m._hidden(x[pivot:pivot+1])[1][-1].mean()), segments=[])
        # The underlying trajectory is unchanged. At each read, suppress
        # this single coordinate, including when it would be helpful.
        cut = x.copy()
        cut[:, 5*v+node] = 0
        muted = _softmax(m._batch_logits(cut))
        for label, p in (("full", orig), ("muted", muted)):
            row[label] = dict(target=float(p[pivot, y[pivot]]), node=float(p[pivot, node]),
                              top=str(vocab[p[pivot].argmax()]))
        for lo, hi in ((0, pivot), (pivot, pivot+64), (pivot+64, pivot+128)):
            ix = np.flatnonzero(y[lo:hi] > 0) + lo
            gain = np.log(orig[ix, y[ix]] / muted[ix, y[ix]])
            row["segments"].append(dict(start=start+lo, end=start+hi, n=len(ix),
                                        gain=float(gain.mean()) if len(ix) else None))
        report.append(row)
    (out / "node.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


def summarize(args):
    out = args.out
    with np.load(args.root / "data.npz") as data:
        dev, offsets, items = data["dev"], data["offsets"], prompts(data)
        text, vocab = data["text"], data["vocab"]
    if args.check:
        items = [item for item in items if item["kind"] == "corpus"]
    report = dict(seeds=args.seeds, scales=SCALES, start=START, windows=[], prompts=items, rollouts={})
    scores, deltas, counts = {}, {}, {}
    for mode in SCALES:
        values, delta, samples = [], {}, []
        for seed in args.seeds:
            with np.load(out / f"{mode}_{seed}.npz") as saved:
                values.append(saved["scores"][:, START-WARMUP:])
            with np.load(out / f"{mode}_{seed}_delta.npz") as saved:
                for key in saved.files:
                    delta.setdefault(key, []).append(saved[key])
            samples.extend(json.loads((out / f"{mode}_{seed}.json").read_text(encoding="utf8")))
        scores[mode] = np.stack(values)
        deltas[mode] = {k: np.stack(v) for k, v in delta.items()}
        counts[mode] = np.array([np.mean([r["repeats"] for r in samples if r["prompt"] == j])
                                 for j in range(len(items))])
        diff = counts[mode]-counts["base"]
        draws = np.random.default_rng(91).choice(diff, (4000, len(items))).mean(axis=1)
        report["rollouts"][mode] = dict(n=len(samples), repeats=float(counts[mode].mean()),
                                        long_runs=sum(r["long_run"] for r in samples),
                                        delta=float(diff.mean()), ci=np.quantile(draws, [.025, .975]).tolist())
    for w, stream in enumerate(dev):
        y = stream[START:]
        valid = y > 0
        row = dict(offset=int(offsets[w]), n=int(valid.sum()), pairs={}, examples=[])
        for mode in SCALES:
            a = scores[mode][:, w]
            row[mode] = dict(nll=float(a[:, valid, 0].mean()),
                             top1=float((a[:, valid, 1] == y[valid]).mean()),
                             top8=float((a[:, valid, 2] <= 8).mean()),
                             interventions={k: paired(v[:, w], valid) for k, v in deltas[mode].items()})
        for mode, ref in (("slow", "base"), ("slow", "fast"), ("fast", "base")):
            a, b = scores[mode][:, w], scores[ref][:, w]
            diff = a[:, :, 0]-b[:, :, 0]
            extra = {k: deltas[mode][f"all_{k}"][:, w]-deltas[ref][f"all_{k}"][:, w] for k in LAGS}
            row["pairs"][mode+"-"+ref] = dict(
                nll=paired(diff, valid), seeds=diff[:, valid].mean(axis=1).tolist(),
                top1=paired((a[:, :, 1] == y).astype(float)-(b[:, :, 1] == y), valid),
                top8=paired((a[:, :, 2] <= 8).astype(float)-(b[:, :, 2] <= 8), valid),
                older={k: paired(v, valid) for k, v in extra.items()},
                truncated={k: paired(diff+v, valid) for k, v in extra.items()})
        # Strongest two-seed effects of replacing just the remote trace.
        for sign in (1, -1):
            effect = (sign*deltas["slow"]["trace_64"][:, w]).min(axis=0)
            ix = int(np.where(valid, effect, -np.inf).argmax())
            pos = START + ix
            loss = scores["slow"][:, w, ix, 0]
            ex = dict(position=int(offsets[w])+pos, prefix=text[w][pos-64:pos], target=text[w][pos],
                      earlier=text[w][pos-128:pos-64], top=vocab[scores["slow"][:, w, ix, 1].astype(int)].tolist(),
                      full=np.exp(-loss).tolist())
            for key in ("trace_64", "swap_64", "fixed_gate", "mute"):
                ex[key] = np.exp(-loss-deltas["slow"][key][:, w, ix]).tolist()
            row["examples"].append(ex)
        report["windows"].append(row)
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="data and reference scores from symbol_edge_feedback")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 23])
    p.add_argument("--step", choices=("all", "train", "measure", "summary"), default="all")
    p.add_argument("--check", action="store_true", help="evaluate frozen models on separate windows")
    p.add_argument("--trace", type=int, nargs=2, metavar=("START", "BOUNDARY"),
                   help="replay an existing evaluation at two absolute target positions")
    p.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.trace:
        out = args.out / "check" if args.check else args.out
        return trace_node(out if args.check else args.root, out, args.out, args.seeds, *args.trace)
    checkpoints = None
    if args.check:
        if args.step == "train":
            p.error("--check requires frozen models")
        checkpoints = args.out
        args.out = checkpoints / "check"
        if args.step != "summary":
            args.step = "measure"
            offsets = [245100000, 246000000, 247100000]
            with np.load(args.root / "data.npz") as data:
                length = data["dev"].shape[1]
                if any(abs(i-j) < length for i in offsets for j in data["offsets"]):
                    raise ValueError("overlap between development and check windows")
                prepare(argparse.Namespace(out=args.out, corpus=args.corpus, train=len(data["train"]),
                                           vocab=len(data["vocab"]), vocab_from=args.root/"data.npz",
                                           offsets=offsets, length=length-WARMUP))
        args.root = args.out
    with ProcessPoolExecutor(args.workers) as pool:
        for stage in ("train", "measure"):
            if args.step not in ("all", stage):
                continue
            fn = train if stage == "train" else measure
            opts = dict(checkpoints=checkpoints) if checkpoints else {}
            jobs = [pool.submit(fn, args.root, args.out, name, s, **opts)
                    for name in SCALES for s in args.seeds]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
    if args.step != "train":
        summarize(args)


if __name__ == "__main__":
    main()
