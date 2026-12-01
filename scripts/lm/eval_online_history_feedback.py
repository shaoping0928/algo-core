"""Pair ordinary and hierarchical history training on [160M, 176M)."""

import argparse
import gzip
import json
import pickle
from time import perf_counter

from eval_future_observation_training import (
    CHECKPOINT, ROOT, StructuralSubstrateBundle, encode, frozen_features, np, readout_states,
)
from online_compression_tree import HierarchicalObservationForecast


BASE = ROOT / "results/ssm_training_check"
SOURCE = BASE / "v4096_scale_160m/ssm_covered_160m.pkl.gz"
TRAIN = 160_000_000
DEV = (257_200_000, 258_300_000)
BLOCKS, BLOCK, WARMUP = 32, 1024, 640


def load_source():
    with gzip.open(SOURCE, "rb") as stream:
        return pickle.load(stream)


def evaluate(model, tokens, chunks, *, wrong_history=False):
    rows = []
    for start in range(0, len(tokens), 8):
        ids = tokens[start:start + 8]
        aligned = chunks[start:start + 8]
        override = None
        if wrong_history:
            forecast = model.history_forecast
            alternate = ids.copy()
            # Keep two complete local spans and the entire actual input to the SSM.
            cut = WARMUP - 2 * forecast.span
            alternate[:, :cut] = np.roll(ids[:, :cut], 1, axis=0)
            direction = forecast.block_directions(ids)
            direction[:, WARMUP // forecast.span:] = forecast.block_directions(alternate)[:, WARMUP // forecast.span:]
            override = direction[:, np.arange(BLOCK) // forecast.span]
        states = readout_states(model, ids, aligned, history=override)[:, WARMUP:-1]
        for state, targets in zip(states, ids[:, WARMUP + 1:]):
            known = targets > 0
            chosen = targets[known]
            logits = state[known] @ model.W_out_ + model.b_out_
            logits[:, 0] = -np.inf
            logits -= logits.max(axis=1, keepdims=True)
            loss = np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(chosen)), chosen]
            top8 = np.argpartition(-logits, 7, axis=1)[:, :8]
            rows.append([len(chosen), float(loss.sum(dtype=np.float64)),
                         int(np.any(top8 == chosen[:, None], axis=1).sum())])
    return np.asarray(rows)


def describe(rows):
    n, loss, hits = rows.sum(axis=0)
    return dict(n=int(n), nll=float(loss / n), ppl=float(np.exp(loss / n)), top8=float(hits / n))


def paired(base, trial):
    np.testing.assert_array_equal(base[:, 0], trial[:, 0])
    draws = np.random.default_rng(723).integers(len(base), size=(5000, len(base)))
    diff = trial - base
    return {
        label: {
            "delta": float(diff[:, col].sum() / base[:, 0].sum()),
            "interval": np.quantile(diff[draws, col].sum(axis=1) / base[draws, 0].sum(axis=1),
                                    [0.025, 0.975]).tolist(),
        }
        for col, label in ((1, "nll"), (2, "top8"))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = BASE / args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        parser.error("this report already exists")

    follow = 262_144 if args.smoke else 16_000_000
    fit_size = 128_000 if args.smoke else 4_000_000
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    corpus = ROOT.parent / "data/wiki_zhihu/corpus.txt"
    fit_stream_len = 1024 if args.smoke else 4000
    calibrate = encode(corpus, bundle, TRAIN - fit_size, fit_size).reshape(-1, fit_stream_len)
    block_count = 8 if args.smoke else BLOCKS
    tokens = encode(corpus, bundle, TRAIN, follow)
    chunks = bundle.chunk_memory.match_stream_chunks(tokens)
    dev = {}
    for offset in DEV:
        ids = encode(corpus, bundle, offset, block_count * BLOCK).reshape(-1, BLOCK)
        dev[offset] = (ids, np.stack([bundle.chunk_memory.match_stream_chunks(row) for row in ids]))
    del bundle

    base = load_source()
    forecast = HierarchicalObservationForecast(frozen_features(base.E_, width=24))
    forecast.fit(calibrate)
    del calibrate
    report = {"source": str(SOURCE), "train": [TRAIN, TRAIN + follow], "span": forecast.span,
              "forecast_mse": {off: forecast.forecast_errors(ids) for off, (ids, _) in dev.items()},
              "models": {}, "comparison": {}}
    print("FORECAST", report["forecast_mse"], flush=True)
    all_rows = {}
    for label, model in (("base", base), ("history", load_source())):
        model.lr, model.min_lr_ratio = 0.0003, 2 / 3
        model._adam_t = 0  # Checkpoints omit Adam moments.
        if label == "history":
            model.configure_history_forecast(forecast)
        if not model._ensure_gpu_trainer(model.batch_streams, model.bptt_len):
            raise RuntimeError("This paired run requires OpenCL")
        model._gpu.wide_sgemm = True
        before = model.total_tokens_trained
        begin = perf_counter()
        model.ingest_chunk(tokens, chunk_ids=chunks, log_every=50)
        elapsed = perf_counter() - begin
        model.close_gpu()
        positions = model.total_tokens_trained - before
        if not model.train_backend.startswith("opencl:") or positions <= 0:
            raise RuntimeError("Training did not run on OpenCL")
        info = dict(positions=positions, updates=model._adam_t, seconds=elapsed,
                    ktok_s=positions / elapsed / 1000, last_train_nll=model.last_loss_)
        if label == "history":
            info["projection_norm"] = float(np.linalg.norm(model.W_history_))
        report["models"][label] = info
        print("TRAIN", label, info, flush=True)
        if not args.smoke:
            with gzip.open(out / f"{label}.pkl.gz", "wb", compresslevel=1) as stream:
                pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
        all_rows[label] = {off: evaluate(model, ids, aligned) for off, (ids, aligned) in dev.items()}
        if label == "history":
            all_rows["wrong_history"] = {
                off: evaluate(model, ids, aligned, wrong_history=True) for off, (ids, aligned) in dev.items()
            }
    assert report["models"]["base"]["positions"] == report["models"]["history"]["positions"]
    for offset in DEV:
        baseline, history, wrong = (all_rows[name][offset] for name in ("base", "history", "wrong_history"))
        report["comparison"][offset] = {
            "base": describe(baseline), "history": describe(history), "wrong_history": describe(wrong),
            "history_minus_base": paired(baseline, history), "wrong_minus_history": paired(history, wrong),
        }
        print("DEV", offset, report["comparison"][offset], flush=True)
    pending = out / "summary.part"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(out / "summary.json")


if __name__ == "__main__":
    main()
