"""Replay fixed suffixes with different histories in uncoupled discrete RC models.

Only load trusted local checkpoints. All interventions are read-only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import pickle

import numpy as np

from core.arch.symbol_world import _softmax
from probes.symbol_circuit_ablation import WARMUP, paired


LAGS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
START = WARMUP + max(LAGS)


def transfers(model, limit):
    """Powers of the linear difference dynamics, avoiding division at equal poles."""
    if model.propagation != "conditional" or len(model._get_coupling_csr()[2]):
        raise ValueError("requires uncoupled state dynamics and a conditional edge readout")
    cf = model.circuit
    decay = np.maximum(1. - np.float32(cf.dt) / (cf.C.astype('f') * cf.R.astype('f')), 0.)
    a, b, c = np.ones_like(decay), np.zeros_like(decay), 1.
    table = [(a, b, c)]
    for _ in range(limit):
        a = decay * a
        b = (1 - cf.alpha_int) * b + cf.alpha_int * a
        c *= 1 - cf.alpha_int
        table.append((a, b, c))
    return table


def replace_state(model, full, before, replacement, transfer):
    """Alter only the boundary state. Both paths see identical subsequent inputs."""
    cf = model.circuit
    v = model.vocab_size
    a, b, c = transfer
    dx = replacement[0] - before[0]
    di = replacement[1] - before[1]
    x = full.copy()
    cap, integ, diff, out = (x[:, v+j::4] for j in range(4))
    cap += a * dx
    integ += b * dx + c * di
    diff[:] = cap - integ
    out[:] = np.tanh(cf.w_cap * cap + cf.w_int * integ + cf.w_diff * diff)
    return x


def state(x, v):
    return x[:, v::4], x[:, v+1::4]


def heads(model, x):
    h = np.tanh(x @ model.W1 + model.b1)
    base = h @ model.W2 + model.b2
    edge = np.zeros_like(base)
    model.edge_readout.forward(x, h, edge)
    return base, edge, h


def nll(logits, y):
    p = _softmax(logits)
    return -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).astype(float)


def window(model, train, stream, donor, saved):
    v = model.vocab_size
    transfer = transfers(model, max(LAGS))
    # At stationarity E[cap] = E[int] = R * E[input] for these checkpoints.
    mean = (model.circuit.R * np.bincount(train, minlength=v) / len(train)).astype('f')
    full, _ = model._rollout_circuit_window_cpu(stream[None, :-1])
    full = full[0]
    other, _ = model._rollout_circuit_window_cpu(donor[None, :-1])
    other = other[0]
    n = len(stream)-START
    fields = ("cold", "mean", "swap", "base", "edge", "flip", "kl", "cap", "int", "hidden",
              "top", "prob")
    outputs = {k: np.empty((len(LAGS), n)) for k in fields}
    for begin in range(0, n, 256):
        end = min(n, begin + 256)
        sl = slice(begin, end)
        # Target t follows the snapshot at t-1. The boundary is t-k-1.
        lo, hi = begin+START-1, end+START-1
        x = full[lo:hi]
        y = stream[lo+1:hi+1]
        base, edge, hidden = heads(model, x)
        ref = _softmax(base + edge)
        top = ref.argmax(axis=1)
        loss = nll(base+edge, y)
        original = saved[START-WARMUP+begin:START-WARMUP+end]
        np.testing.assert_allclose(loss, original[:, 0], atol=1e-5, rtol=1e-6)
        np.testing.assert_array_equal(top, original[:, 1])
        for idx, k in enumerate(LAGS):
            before = state(full[lo-k:hi-k], v)
            first = full[lo-k+1:hi-k+1]
            for kind in ("mean", "swap", "cold"):
                if kind == "cold":
                    # A cold first step initializes both channels to the one-hot input.
                    alt = replace_state(model, x, state(first, v), (first[:, :v],)*2, transfer[k-1])
                else:
                    init = (mean, mean) if kind == "mean" else state(other[lo-k:hi-k], v)
                    alt = replace_state(model, x, before, init, transfer[k])
                b, e, h = heads(model, alt)
                delta = nll(b+e, y) - loss
                outputs[kind][idx, sl] = delta
                if kind != "mean":
                    continue
                # Average the two orders of replacing the main and edge terms.
                alone_b, alone_e = nll(b+edge, y)-loss, nll(base+e, y)-loss
                outputs["base"][idx, sl] = (delta + alone_b - alone_e) / 2
                outputs["edge"][idx, sl] = (delta + alone_e - alone_b) / 2
                p = _softmax(b+e)
                outputs["flip"][idx, sl] = p.argmax(axis=1) != top
                outputs["top"][idx, sl] = p.argmax(axis=1)
                outputs["prob"][idx, sl] = p[np.arange(len(y)), y]
                outputs["kl"][idx, sl] = (ref * np.log(ref.astype(float)/p)).sum(axis=1)
                for name, orig, changed in zip(("cap", "int", "hidden"),
                                               (*state(x, v), hidden), (*state(alt, v), h)):
                    outputs[name][idx, sl] = np.linalg.norm(orig - changed, axis=1)
                if begin == 0:
                    # Check the shortcut against the actual sequential implementation.
                    suffix = stream[lo-k+1:lo+1][None]
                    initial = (mean[None], mean[None])
                    direct, _ = model._rollout_circuit_window_cpu(suffix, initial)
                    np.testing.assert_allclose(direct[0, -1], alt[0], atol=3e-6)
    return outputs


def run(root, out, tag, seed):
    model = load_model(root, seed)
    with np.load(root / "data.npz") as data, np.load(root / f"{seed}_conditional.npz") as scores:
        train, dev, saved = data["train"], data["dev"], scores["scores"]
        assert data["vocab"].tolist() == model.encoder.itos
        assert model.total_tokens_trained == np.count_nonzero(train[1:])
    if dev.size > len(train):
        raise ValueError("need disjoint real donor streams in training data")
    donors = train[:dev.size].reshape(dev.shape)
    results = [window(model, train, s, d, ref) for s, d, ref in zip(dev, donors, saved)]
    np.savez(out / f"{tag}_{seed}.npz", **{k: np.stack([r[k] for r in results]) for k in results[0]})
    return tag, seed


def load_model(root, seed):
    checkpoint = root / "rollout_models" if (root / "rollout_models").is_dir() else root
    with (checkpoint / f"{seed}_conditional.pkl").open("rb") as f:
        return pickle.load(f)


def inspect_decay(args):
    """Hold the relative frequencies fixed and change only the size normalizer."""
    report = {}
    for tag, root in (("small", args.small), ("large", args.large)):
        model = load_model(root, args.seeds[0])
        with np.load(root / "data.npz") as data:
            counts = np.bincount(data["train"], minlength=model.vocab_size)
        cf = model.circuit
        observed = np.flatnonzero(counts[1:]) + 1
        freq = counts[observed] / counts.sum()
        report[tag] = {}
        for name, n in (("actual", counts.sum()), ("same_frequency_16x", counts.sum()*16)):
            rarity = np.clip(-np.log(freq) / np.log(n), 0., 1.)
            r = cf.r_min + (cf.r_max - cf.r_min)*rarity
            c = cf.c_min + (cf.c_max - cf.c_min)*rarity
            if name == "actual":
                np.testing.assert_allclose(r, cf.R[observed])
                np.testing.assert_allclose(c, cf.C[observed])
            half = np.log(.5) / np.log(1. - cf.dt / (r*c))
            report[tag][name] = dict(median=float(np.median(half)), p95=float(np.quantile(half, .95)))
    return report


def trace_inputs(args, report, dev, text, vocab):
    """Remove one past drive at a time, with no change to clock or later inputs."""
    models = [load_model(args.large, seed) for seed in args.seeds]
    m = models[0]
    table = transfers(m, 64)
    for other in models[1:]:
        np.testing.assert_array_equal(m.circuit.C, other.circuit.C)
        np.testing.assert_array_equal(m.circuit.R, other.circuit.R)
    for w, stream, raw in zip(report["windows"], dev, text):
        for ex in w["large"][16]["examples"]:
            pos = ex["position"] - w["offset"]
            # The 16 most recent symbols stay fixed. The first removed symbol
            # is 17 positions before the target and has 16 updates left.
            gaps = np.arange(17, 65)
            last = None
            for i in range(0, pos, 512):
                chunk, last = m._rollout_circuit_window_cpu(stream[None, i:min(pos, i+512)], last)
            full = np.repeat(chunk[0, -1:], len(gaps), axis=0)
            pulse = np.zeros((len(gaps), len(vocab)), np.float32)
            ids = stream[pos-gaps]
            pulse[np.arange(len(gaps)), ids] = m.circuit.dt / m.circuit.C[ids]
            powers = [table[k-1] for k in gaps]
            a, b, c = (np.stack(axis) for axis in zip(*powers))
            without = replace_state(m, full, (pulse, pulse*m.circuit.alpha_int),
                                    (0., 0.), (a, b, c[:, None]))
            probs = np.stack([_softmax(model._batch_logits(without)) for model in models])
            p = probs[:, :, stream[pos]]
            effect = np.log(np.asarray(ex["full_prob"])[:, None]) - np.log(p)
            j = int(np.abs(effect.mean(axis=0)).argmax())
            # Independently replay the winning intervention, including one
            # ordinary clock step without an input at the selected position.
            cut = pos - int(gaps[j])
            state0 = None
            for begin in range(0, cut, 512):
                _, state0 = m._rollout_circuit_window_cpu(
                    stream[None, begin:min(cut, begin+512)], state0)
            cap = state0[0] * (1. - m.circuit.dt / (m.circuit.R*m.circuit.C))
            integ = (1. - m.circuit.alpha_int)*state0[1] + m.circuit.alpha_int*cap
            check, _ = m._rollout_circuit_window_cpu(stream[None, cut+1:pos], (cap, integ))
            np.testing.assert_allclose(without[j], check[0, -1], atol=3e-6)
            ex["largest_single_removal"] = dict(distance=int(gaps[j]), symbol=raw[pos-gaps[j]],
                                               encoded=vocab[ids[j]], prob=p[:, j].tolist(),
                                               top=vocab[probs[:, j].argmax(axis=1)].tolist())


def summarize(args):
    with np.load(args.large / "data.npz") as data:
        dev, offsets, vocab, text = (data[k] for k in ("dev", "offsets", "vocab", "text"))
    report = dict(seeds=args.seeds, start=START, lags=LAGS, windows=[])
    arrays = {}
    for tag, root in (("small", args.small), ("large", args.large)):
        for seed in args.seeds:
            with np.load(args.out / f"{tag}_{seed}.npz") as measured:
                arrays[tag, seed] = {k: measured[k] for k in measured.files}
            with np.load(root / f"{seed}_conditional.npz") as saved:
                arrays[tag, seed]["ref"] = saved["scores"][:, START-WARMUP:]
    for i, stream in enumerate(dev):
        y = stream[START:]
        valid = y > 0
        item = dict(offset=int(offsets[i]), targets=int(valid.sum()))
        for tag in ("small", "large"):
            a = {key: np.stack([arrays[tag, s][key][i] for s in args.seeds])
                 for key in arrays[tag, args.seeds[0]]}
            np.testing.assert_allclose(a["base"] + a["edge"], a["mean"], atol=1e-9)
            item[tag] = {}
            ref = a["ref"][:, :, 0]
            for j, k in enumerate(LAGS):
                stats = {key: paired(a[key][:, j], valid) for key in ("mean", "swap", "cold", "base", "edge")}
                for key in ("cap", "int", "hidden", "kl", "flip"):
                    stats[key] = float(a[key][:, j, valid].mean())
                stats["nll_full"] = float(ref[:, valid].mean())
                stats["per_seed"] = a["mean"][:, j, valid].mean(axis=1).tolist()
                if j:
                    stats["band"] = paired(a["mean"][:, j-1] - a["mean"][:, j], valid)
                if tag == "large" and k in (4, 16, 32, 64):
                    stats["examples"] = []
                    for helped in (True, False):
                        pick = valid & ((a["ref"][:, :, 1] == y) == helped).all(axis=0)
                        pick &= ((a["top"][:, j] == y) != helped).all(axis=0)
                        if not pick.any():
                            continue
                        effect = (a["mean"][:, j] * (1 if helped else -1)).min(axis=0)
                        ix = int(np.where(pick, effect, -np.inf).argmax())
                        pos = START + ix
                        stats["examples"].append(dict(
                            helped=helped, count=int(pick.sum()), position=int(offsets[i])+pos,
                            earlier=text[i][pos-k-24:pos-k], suffix=text[i][pos-k:pos],
                            encoded=vocab[stream[pos-k-24:pos]].tolist(), target=text[i][pos],
                            full=vocab[a["ref"][:, ix, 1].astype(int)].tolist(),
                            short=vocab[a["top"][:, j, ix].astype(int)].tolist(),
                            full_prob=np.exp(-ref[:, ix]).tolist(),
                            curve={lag: a["prob"][:, q, ix].tolist() for q, lag in enumerate(LAGS)}))
                item[tag][k] = stats
        report["windows"].append(item)
    report["decay"] = inspect_decay(args)
    trace_inputs(args, report, dev, text, vocab)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path)
    parser.add_argument("large", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 23])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.small / "data.npz") as a, np.load(args.large / "data.npz") as b:
        for key in ("offsets", "dev", "vocab"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a["train"], b["train"][:len(a["train"])])
    if not args.summary_only:
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(run, root, args.out, tag, seed)
                    for tag, root in (("small", args.small), ("large", args.large)) for seed in args.seeds]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
    summarize(args)


if __name__ == "__main__":
    main()
