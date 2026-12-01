"""Extend a frozen-symbol V=4096 checkpoint on fresh corpus and track dev loss."""

import argparse
import gzip
import json
import math
import pickle
from pathlib import Path
from time import perf_counter

from eval_future_observation_training import CHECKPOINT, encode, readout_states
from eval_s3_phrase_association import ROOT, StructuralSubstrateBundle, emit, np

START = 64_000_000
SLAB = 4_000_000
SLABS = 4
DEV_OFFSETS = (257_200_000, 258_300_000)
DEV_BLOCKS = 24
BLOCK = 768
WARMUP = 384
PEAK_LR = 0.0008
LR_FLOOR_RATIO = 0.25
OUT = ROOT / "results/ssm_training_check/v4096_scale_80m"


def prepare_dev(corpus, bundle, offsets):
    cm = bundle.chunk_memory
    dev = {}
    for offset in offsets:
        tokens = encode(corpus, bundle, offset, DEV_BLOCKS * BLOCK).reshape(-1, BLOCK)
        chunks = np.stack([cm.match_stream_chunks(block) for block in tokens])
        dev[offset] = (tokens, chunks)
    return dev


def evaluate(model, tokens, chunks):
    """Teacher force the same blocks after a fixed warm-up, excluding unknown targets."""
    counts, losses, hits1, hits8 = [], [], [], []
    for start in range(0, len(tokens), 8):
        ids = tokens[start:start + 8]
        aligned = chunks[start:start + 8]
        states = readout_states(model, ids, aligned)[:, WARMUP - 1:-1]
        targets = ids[:, WARMUP:]
        for block_states, block_targets in zip(states, targets):
            valid = block_targets > 0
            y = block_targets[valid]
            logits = block_states[valid] @ model.W_out_ + model.b_out_
            logits[:, 0] = -np.inf
            shifted = logits - logits.max(axis=1, keepdims=True)
            nll = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]
            counts.append(len(y))
            losses.append(float(nll.sum(dtype=np.float64)))
            hits1.append(int(np.count_nonzero(logits.argmax(axis=1) == y)))
            hits8.append(int(np.count_nonzero(np.any(np.argpartition(-logits, 7, axis=1)[:, :8] == y[:, None], axis=1))))
    n = sum(counts)
    ce = sum(losses) / n
    return {"n": n, "ce": ce, "ppl": math.exp(ce), "top1": sum(hits1) / n, "top8": sum(hits8) / n,
            "block_n": counts, "block_nll_sum": losses}


def paired_delta(current, baseline):
    n = np.asarray(current["block_n"])
    if not np.array_equal(n, baseline["block_n"]):
        raise RuntimeError("Development targets changed between checkpoints")
    d = np.asarray(current["block_nll_sum"]) - baseline["block_nll_sum"]
    indices = np.random.default_rng(602).integers(len(n), size=(5000, len(n)))
    samples = d[indices].sum(axis=1) / n[indices].sum(axis=1)
    return {"delta_ce": float(d.sum() / n.sum()), "paired_block_bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist()}


def write_json(path, results):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def checkpoint_model(model, path):
    pending = path.with_suffix(".part")
    with gzip.open(pending, "wb", compresslevel=1) as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUT)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume-summary", type=Path, help="Load the last SSM snapshot from an earlier run")
    source.add_argument("--initial-model", type=Path, help="Load a standalone 64M SSM with the same symbol bundle")
    source.add_argument("--replay-summary", type=Path, help="Start at corpus offset zero from a finished 256M run")
    parser.add_argument("--extend-m", type=int, default=SLAB * SLABS // 1_000_000)
    parser.add_argument("--eval-every-m", type=int, default=SLAB // 1_000_000)
    parser.add_argument("--dev-offsets", nargs="+", type=int, default=DEV_OFFSETS)
    parser.add_argument("--peak-lr", type=float, default=PEAK_LR)
    parser.add_argument("--floor-lr", type=float, default=PEAK_LR * LR_FLOOR_RATIO)
    parser.add_argument("--wide-sgemm", action="store_true", help="enable the large FP32 GEMM tile")
    args = parser.parse_args()
    extension = args.extend_m * 1_000_000
    eval_every = args.eval_every_m * 1_000_000
    if extension <= 0 or eval_every <= 0 or extension % SLAB or eval_every % SLAB:
        parser.error("Extension and evaluation cadence must be positive multiples of 4M")
    if not 0 < args.floor_lr <= args.peak_lr < 1:
        parser.error("Require 0 < floor LR <= peak LR < 1")
    slab_count = extension // SLAB
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.json"
    if summary_path.exists():
        parser.error("The output already contains a convergence run. Choose a fresh --output path.")
    bundle = StructuralSubstrateBundle.load(str(args.checkpoint))
    model = bundle.stateful_policy
    cm = bundle.chunk_memory
    if model.vocab_size != 4096 or bundle.metadata.get("train_tokens") != START or not model._fitted:
        raise ValueError("Expected a fitted 64M V=4096 bundle")
    start_offset = START
    resume_model = None
    replay_coverage = None
    if args.replay_summary is not None:
        prior = json.loads(args.replay_summary.read_text(encoding="utf-8"))
        prior_cfg, record = prior["config"], prior["checkpoints"][-1]
        replay_coverage = prior_cfg["base_coverage"] + record["added"]
        if replay_coverage != 256_000_000 or extension != replay_coverage or record["added"] != prior_cfg["extension"]:
            raise ValueError("Replay requires the final 256M snapshot and exactly one full corpus pass")
        if Path(prior_cfg["checkpoint"]).resolve() != args.checkpoint.resolve():
            raise ValueError("Replay snapshot was trained with a different symbol bundle")
        resume_model = args.replay_summary.parent / "ssm_covered_256m.pkl.gz"
        with gzip.open(resume_model, "rb") as stream:
            model = pickle.load(stream)
        previous_positions = prior_cfg["base_bptt_positions"] + record["train"]["added_bptt_positions"]
        if not model._fitted or model.total_tokens_trained != previous_positions or model.ffn_dim != prior_cfg.get("ffn_dim", 0):
            raise ValueError("Replay snapshot and summary disagree on architecture or training progress")
        start_offset = 0
    elif args.initial_model is not None:
        with gzip.open(args.initial_model, "rb") as stream:
            model = pickle.load(stream)
        positions = ((START // model.batch_streams - 1) // model.bptt_len) * model.batch_streams * model.bptt_len
        if not model._fitted or model.vocab_size != len(bundle.vocab) or model.total_tokens_trained != positions:
            raise ValueError("Initial model must be a fitted single-pass 64M checkpoint with this vocabulary")
    elif args.resume_summary is not None:
        prior = json.loads(args.resume_summary.read_text(encoding="utf-8"))
        prior_cfg = prior["config"]
        replay_coverage = prior_cfg.get("replay_source_coverage")
        record = prior["checkpoints"][-1]
        start_offset = prior_cfg["base_coverage"] + record["added"]
        if not record["added"] or start_offset % SLAB:
            raise ValueError("Resume requires an evaluated training snapshot on a slab boundary")
        if Path(prior_cfg["checkpoint"]).resolve() != args.checkpoint.resolve():
            raise ValueError("Resume snapshot was trained with a different symbol bundle")
        resume_model = args.resume_summary.parent / f"ssm_covered_{start_offset // 1_000_000}m.pkl.gz"
        expected = (model.vocab_size, model.chunk_vocab_size, model.hidden_dim, model.num_layers, model.fw_heads)
        with gzip.open(resume_model, "rb") as stream:
            model = pickle.load(stream)
        actual = (model.vocab_size, model.chunk_vocab_size, model.hidden_dim, model.num_layers, model.fw_heads)
        if not model._fitted or actual != expected:
            raise ValueError("Resume snapshot does not match the original model architecture")
        if prior_cfg.get("ffn_dim", 0) != model.ffn_dim:
            raise ValueError("Resume snapshot and summary disagree on the residual feedforward width")
        if model.total_tokens_trained != prior_cfg["base_bptt_positions"] + record["train"]["added_bptt_positions"]:
            raise ValueError("Resume snapshot and summary have different training progress")
        if replay_coverage is not None and start_offset + extension > replay_coverage:
            parser.error("The resumed replay must end within its original corpus coverage")
    if min(args.dev_offsets) < start_offset + extension or max(args.dev_offsets) + DEV_BLOCKS * BLOCK > 260_000_000:
        parser.error("Development windows must be after training and below the reserved @260M slice")
    if model.chunk_vocab_size != cm.n_multi_chunks + 1 or model.W_future_ is not None:
        raise ValueError("Expected the original dual-stream checkpoint and next-token objective")
    if model.fw_dim and model.W_qvg_.shape[1] != model._fw_qvg_dim:
        raise ValueError("Checkpoint fast-weight projection shape does not match this trainer")

    # Checkpoint persistence omits Adam moments. Start them once for this extension.
    model.close_gpu()
    model._adam_m.clear()
    model._adam_v.clear()
    model._adam_t = 0
    model.lr = args.peak_lr
    model.min_lr_ratio = args.floor_lr / args.peak_lr
    model.use_gpu = True
    b, t = model.batch_streams, model.bptt_len
    steps_per_slab = (SLAB // b - 1) // t
    total_steps = steps_per_slab * slab_count
    original_positions = model.total_tokens_trained
    cfg = {
        "checkpoint": str(args.checkpoint), "vocab": model.vocab_size, "chunk_vocab": model.chunk_vocab_size,
        "hidden_dim": model.hidden_dim, "layers": model.num_layers, "fw_heads": model.fw_heads,
        "ffn_dim": model.ffn_dim, "initial_model": str(args.initial_model) if args.initial_model else None,
        "base_coverage": start_offset, "base_bptt_positions": original_positions, "slab": SLAB,
        "batch_streams": b, "bptt": t, "global_steps": total_steps, "peak_lr": args.peak_lr,
        "floor_lr": args.floor_lr, "dev_offsets": args.dev_offsets,
        "resume_model": str(resume_model) if resume_model else None, "adam_reset_at_start": True,
        "resume_summary": str(args.resume_summary) if args.resume_summary else None,
        "replay_source_coverage": replay_coverage,
        "extension": extension, "eval_every": eval_every,
        "wide_sgemm": args.wide_sgemm,
    }
    emit("SETUP", cfg)
    dev = prepare_dev(args.corpus, bundle, args.dev_offsets)
    results = {"config": cfg, "checkpoints": []}
    baseline = {}

    def report(transitions, train=None):
        metrics = {}
        for offset, (ids, aligned) in dev.items():
            score = evaluate(model, ids, aligned)
            if transitions:
                score["against_base"] = paired_delta(score, baseline[offset])
            else:
                baseline[offset] = score
            metrics[offset] = score
            compact = {k: v for k, v in score.items() if not k.startswith("block_")}
            emit("DEV", {"added": transitions, "offset": offset, **compact})
        results["checkpoints"].append({"added": transitions, "train": train, "dev": metrics})
        write_json(summary_path, results)

    report(0)
    if not model._ensure_gpu_trainer(b, t):
        raise RuntimeError("Convergence run requires the same OpenCL trainer as the baseline")
    if args.wide_sgemm and not model._gpu._k_sgemm_wide:
        raise RuntimeError("wide SGEMM could not be created")
    model._gpu.wide_sgemm = args.wide_sgemm
    buffers = model._gpu_bufs
    phase_start = perf_counter()
    try:
        with args.corpus.open(encoding="utf-8", errors="replace") as stream:
            text = ""
            for _ in range(start_offset // SLAB):
                text = stream.read(SLAB)
                if len(text) != SLAB:
                    raise EOFError("Corpus ended before the training start")
            tail_len = cm.max_chunk_len - 1
            tail = np.fromiter((bundle.vocab.get(c, 0) for c in text[-tail_len:]), dtype=np.int32) if tail_len else np.empty(0, dtype=np.int32)
            for slab in range(slab_count):
                text = stream.read(SLAB)
                if len(text) != SLAB:
                    raise EOFError(f"Corpus ended in extension slab {slab + 1}")
                ids = np.fromiter((bundle.vocab.get(c, 0) for c in text), dtype=np.int32, count=SLAB)
                del text
                aligned = cm.match_stream_chunks(np.concatenate((tail, ids), dtype=np.int32))[len(tail):]
                tail = ids[-tail_len:].copy() if tail_len else ids[:0]
                if not 0 <= aligned.min() <= aligned.max() < model.chunk_vocab_size:
                    raise RuntimeError("A chunk ID is out of range for the frozen vocabulary")
                emit("TRAIN_BEGIN", {"start": start_offset + slab * SLAB, "added": (slab + 1) * SLAB})
                start = perf_counter()
                model.ingest_chunk(ids, chunk_ids=aligned, total_steps_hint=total_steps, log_every=50)
                adam_steps = (slab + 1) * steps_per_slab
                new_positions = adam_steps * b * t
                if (model._gpu_bufs is not buffers or not model.train_backend.startswith("opencl:")
                        or model._adam_t != adam_steps or model.total_tokens_trained != original_positions + new_positions):
                    raise RuntimeError("Training changed backend, optimizer buffers or the planned update count")
                stats = {
                    "added_bptt_positions": new_positions, "adam_steps": adam_steps, "backend": model.train_backend,
                    "end_lr": model._lr_for_step(adam_steps, total_steps), "sampled_train_ce": model.last_loss_,
                    "unk_rate": float(np.mean(ids == 0)), "chunk_rate": float(np.mean(aligned > 0)),
                    "seconds": round(perf_counter() - start, 2),
                }
                if not math.isfinite(model.last_loss_) or not all(
                    np.isfinite(getattr(model, f"{name}_")).all() for name in model._param_names
                ):
                    raise FloatingPointError(f"Non-finite training state at slab {slab + 1}")
                added = (slab + 1) * SLAB
                emit("TRAIN_END", {"added": added, **stats})
                if added == extension or added % eval_every == 0:
                    checkpoint_model(model, args.output / f"ssm_covered_{(start_offset + added) // 1_000_000}m.pkl.gz")
                    report(added, stats)
    finally:
        model.close_gpu()
    emit("DONE", {"seconds_after_baseline": round(perf_counter() - phase_start, 2), "summary": str(summary_path)})


if __name__ == "__main__":
    main()
