"""Compare a frozen-gradient probe with shared-state future observation training."""

import argparse
import gzip
import json
import pickle
from pathlib import Path
from time import perf_counter

from eval_s3_phrase_association import ROOT, StructuralSubstrateBundle, emit, np
from eval_s3_frozen_readout import read_slice

HORIZONS = (2, 4)
TRAIN_OFFSET = 60_000_000
DEV_OFFSETS = (258_300_000, 259_180_000)
BLOCK = 512
CHECKPOINT = ROOT / "checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz"
SOURCE = ROOT / "results/ssm_training_check/s1_pilot/four_heads_two_slow.pkl.gz"
OUT = ROOT / "results/ssm_training_check/future_observation_lm"


def encode(corpus, bundle, offset, length):
    raw = read_slice(corpus, offset, length)
    return np.fromiter((bundle.vocab.get(ch, 0) for ch in raw), dtype=np.int32, count=length)


def frozen_features(embeddings, width=32):
    """Fixed representation of a native observation, estimated on the training vocabulary."""
    rng = np.random.default_rng(111)
    projection = rng.standard_normal((embeddings.shape[1], width), dtype=np.float32)
    x = embeddings @ projection
    x -= x[1:].mean(axis=0)
    x /= x[1:].std(axis=0).clip(1e-4)
    x[0] = 0.0
    return np.asarray(x, dtype=np.float32)


def run_fit(source, tokens, chunks, features, update_state, smoke, weight, *, horizons=HORIZONS,
            span_starts=None, target_normalization=None, state_scope="all"):
    with gzip.open(source, "rb") as file:
        model = pickle.load(file)
    model.close_gpu()
    model._adam_t = 0
    model.bptt_len, model.batch_streams = (32, 16) if smoke else (96, 256)
    model.lr, model.min_lr_ratio = 0.0004, 0.25
    model.configure_future_observation_loss(
        features, horizons=horizons, span_starts=span_starts, target_normalization=target_normalization,
        weight=weight, update_state=update_state, state_scope=state_scope,
    )
    before = model.total_tokens_trained
    start = perf_counter()
    if not model._ensure_gpu_trainer(model.batch_streams, model.bptt_len):
        raise RuntimeError("The matched language trial requires its OpenCL training backend")
    model.ingest_chunk(tokens, chunk_ids=chunks, log_every=50)
    report = {
        "steps": model._adam_t, "positions": model.total_tokens_trained - before,
        "last_next_loss": model.last_loss_, "backend": model.train_backend,
        "seconds": round(perf_counter() - start, 2), "head_norm": float(np.linalg.norm(model.W_future_)),
    }
    model.close_gpu()
    model.reset_state()
    return model, report


def readout_states(model, blocks, aligned_chunks, *, history=None):
    """Use the training recurrence on independent, time-major blocks."""
    chunk_ids = aligned_chunks.T
    tokens = blocks.T
    x = model.E_[tokens].copy()
    x[tokens == 0] = 0
    if model.chunk_vocab_size:
        aligned = np.where(chunk_ids < model.chunk_vocab_size, chunk_ids, 0)
        x += model.E_chunk_[aligned]
    if model.W_history_ is not None:
        forecast = model.history_forecast
        if history is None:
            direction = forecast.block_directions(blocks)
            history = direction[:, np.arange(tokens.shape[0]) // forecast.span]
        x += history.transpose(1, 0, 2) @ model.W_history_
    zeros = np.zeros((len(blocks), model.hidden_dim), dtype=np.float32)
    layer = model._cpu_gru_layer_fwd
    s1, _, c1 = layer(x, model.W_x_, model.b_x_, model.U_s_, model.b_s_, zeros)
    if model.num_layers != 2:
        raise ValueError("The language pilot expects a two-layer checkpoint")
    s2, _, _ = layer(s1, model.W_x2_, model.b_x2_, model.U_s2_, model.b_s2_, zeros)
    states = s1 + s2
    if model.fw_dim:
        fz = np.zeros((len(blocks), *model._fw_matrix_shape), dtype=np.float32)
        fw, _, _ = model._cpu_fast_weight_fwd(c1[0], s1, model.W_k_, model.b_k_,
                                            model.W_qvg_, model.b_qvg_, model.W_fw_out_, fz)
        states += fw
    if model.ffn_dim:
        states = model._ffn_forward(states)[0]
    return states.transpose(1, 0, 2)


def observation_metrics(model, states, blocks, origins, features, *, capture_blocks=False):
    states = states.reshape(-1, model.hidden_dim)
    next_ids = blocks[:, origins + 1].reshape(-1)
    valid = next_ids > 0
    losses, hits = [], []
    for i in range(0, len(states), 256):
        mat = states[i:i + 256] @ model.W_out_ + model.b_out_
        mat[:, 0] = -np.inf
        target = next_ids[i:i + len(mat)]
        row = np.arange(len(mat))
        shifted = mat - mat.max(axis=1, keepdims=True)
        losses.extend((np.log(np.exp(shifted).sum(axis=1)) - shifted[row, target]).tolist())
        hits.extend((mat.argmax(axis=1) == target).tolist())
    result = {
        "n": int(valid.sum()), "next_nll": float(np.mean(np.asarray(losses)[valid])),
        "top1": float(np.mean(np.asarray(hits)[valid])),
    }
    if capture_blocks:
        valid_grid = valid.reshape(len(blocks), -1)
        loss_grid = np.where(valid, losses, 0.0).reshape(valid_grid.shape)
        result["blocks"] = [
            {"n": int(n), "next_nll_sum": float(loss)}
            for n, loss in zip(valid_grid.sum(axis=1), loss_grid.sum(axis=1))
        ]
    if model.W_future_ is not None:
        out = (states @ model.W_future_).reshape(len(states), len(HORIZONS), features.shape[1])
        for j, horizon in enumerate(HORIZONS):
            ids = blocks[:, origins + horizon].reshape(-1)
            result[f"mse_h{horizon}"] = float(np.mean((out[ids > 0, j] - features[ids[ids > 0]]) ** 2))
            if capture_blocks:
                valid_h = (ids > 0).reshape(len(blocks), -1)
                err_h = ((out[:, j] - features[ids]) ** 2).mean(axis=1).reshape(valid_h.shape)
                for block, n, err in zip(result["blocks"], valid_h.sum(axis=1), (err_h * valid_h).sum(axis=1)):
                    block[f"n_h{horizon}"] = int(n)
                    block[f"mse_h{horizon}_sum"] = float(err)
    return result


def evaluate(model, bundle, blocks, features, history_curve):
    chunks = np.stack([bundle.chunk_memory.match_stream_chunks(block) for block in blocks])
    states = readout_states(model, blocks, chunks)
    origins = np.arange(96, blocks.shape[1] - max(HORIZONS))
    result = {"full_stream": observation_metrics(model, states[:, origins], blocks, origins, features,
                                                 capture_blocks=True)}
    if history_curve:
        origins = np.array([127, 255, 383, 479])
        result["same_origins"] = {"full": observation_metrics(model, states[:, origins], blocks, origins, features)}
        for length in (32, 96):
            slices = [slice(p - length + 1, p + 1) for p in origins]
            segments = np.stack([blocks[:, span] for span in slices], axis=1)
            aligned = np.stack([chunks[:, span] for span in slices], axis=1)
            reset = readout_states(model, segments.reshape(-1, length), aligned.reshape(-1, length))[:, -1]
            result["same_origins"][str(length)] = observation_metrics(model, reset, blocks, origins, features)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--weight", type=float, default=0.2)
    parser.add_argument("--train-chars", type=int, default=4_000_000)
    args = parser.parse_args()
    if not np.isfinite(args.weight) or args.weight <= 0:
        parser.error("--weight must be finite and positive")
    if not args.evaluate_only and not args.smoke and args.train_chars <= max(HORIZONS):
        parser.error("--train-chars must exceed the longest forecast horizon")
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    length = 4096 if args.smoke else args.train_chars
    args.output.mkdir(parents=True, exist_ok=True)
    models = {}
    if args.evaluate_only:
        results = json.loads((args.output / "summary.json").read_text(encoding="utf-8"))
        for name in ("probe", "state"):
            with gzip.open(args.output / f"{name}.pkl.gz", "rb") as file:
                models[name] = pickle.load(file)
        features = models["probe"]._future_features
    else:
        train = encode(args.corpus, bundle, TRAIN_OFFSET, length)
        chunks = bundle.chunk_memory.match_stream_chunks(train)
        with gzip.open(args.source, "rb") as file:
            features = frozen_features(pickle.load(file).E_)
        results = {"source": str(args.source), "train_offset": TRAIN_OFFSET, "train_length": length,
                   "weight": args.weight, "arms": {}}
        for name, update_state in (("probe", False), ("state", True)):
            model, elapsed = run_fit(args.source, train, chunks, features, update_state, args.smoke, args.weight)
            models[name] = model
            results["arms"][name] = {"train": elapsed, "dev": {}}
            emit("FIT", {"arm": name, **elapsed})
            with gzip.open(args.output / f"{name}.pkl.gz", "wb", compresslevel=1) as file:
                pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
    for offset in DEV_OFFSETS[:1 if args.smoke else None]:
        blocks = encode(args.corpus, bundle, offset, BLOCK * (2 if args.smoke else 24)).reshape(-1, BLOCK)
        for name, model in models.items():
            metrics = evaluate(model, bundle, blocks, features, history_curve=True)
            results["arms"][name]["dev"][offset] = metrics
            compact = {k: v for k, v in metrics["full_stream"].items() if k != "blocks"}
            emit("DEV", {"arm": name, "offset": offset, "full_stream": compact, "same_origins": metrics["same_origins"]})
    (args.output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
