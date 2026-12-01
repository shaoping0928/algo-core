"""Matched 32M SSM continuation with sparse structural-proposal distillation."""

import copy
import gzip
import json
import pickle
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / "core").rglob("*"):
    if directory.is_dir() and "__pycache__" not in str(directory):
        sys.path.insert(0, str(directory))
sys.path.insert(0, str(ROOT / "scripts/lm"))

from eval_future_observation_training import CHECKPOINT, StructuralSubstrateBundle, encode
from check_v4096_scale_convergence import evaluate, paired_delta, prepare_dev


CORPUS = ROOT.parent / "data/wiki_zhihu/corpus.txt"
TRAIN_START = 64_000_000
TRAIN_TOKENS = 32_000_000
SLAB = 4_000_000
DEV_OFFSETS = (257_200_000, 258_300_000)
DEV_BLOCKS = 24
DEV_BLOCK = 768
PROPOSAL_ALPHA = 0.05
PROPOSAL_TOP_K = 32
PROPOSAL_TOP_CLASSES = 12
PROPOSAL_LOCAL_WEIGHT = 0.5
PROPOSAL_SEMANTIC_GAMMA = 1.5
PEAK_LR = 0.0008
FLOOR_LR = 0.0002
OUT = ROOT / "results/ssm_training_check/structural_distill_32m"


def write_json(path: Path, value) -> None:
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def save_model(model, path: Path) -> None:
    model.close_gpu()
    pending = path.with_suffix(path.suffix + ".part")
    with gzip.open(pending, "wb", compresslevel=1) as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    pending.replace(path)


def sample_proposal_targets(tokens, model, policy, *, alpha: float, seed: int):
    """Monte-Carlo soft targets with expectation (1-a)*truth + a*proposal."""
    arr = np.asarray(tokens, dtype=np.int32).reshape(-1)
    t_steps = min(model.bptt_len, max(len(arr) // 16, 4))
    streams = min(model.batch_streams, max(len(arr) // (t_steps * 4), 1))
    stream_len = len(arr) // streams
    trimmed = arr[:streams * stream_len].reshape(streams, stream_len)
    targets = trimmed.copy()
    rng = np.random.default_rng(seed)
    sampled = 0
    slow0 = np.zeros_like(policy.feature_map.embeddings_[0], dtype=np.float32)

    for stream_id, row in enumerate(trimmed):
        slow = slow0.copy()
        for pos in range(stream_len - 1):
            current = int(row[pos])
            slow = policy.update_slow_state(slow, current)
            truth = int(row[pos + 1])
            if truth <= 0 or rng.random() >= alpha:
                continue
            context = row[max(0, pos - policy.class_ctx_len + 1):pos + 1]
            actions, probs = policy.propose_next_symbols(
                context,
                slow_state=slow,
                k=PROPOSAL_TOP_K,
                top_c=PROPOSAL_TOP_CLASSES,
                local_weight=PROPOSAL_LOCAL_WEIGHT,
                semantic_gamma=PROPOSAL_SEMANTIC_GAMMA,
            )
            probs = np.asarray(probs, dtype=np.float64)
            total = float(probs.sum())
            if actions and total > 0.0 and np.isfinite(probs).all():
                targets[stream_id, pos + 1] = int(rng.choice(actions, p=probs / total))
                sampled += 1
    # Keep the tail ignored by ingest_chunk identical to its true target stream.
    result = arr.copy()
    result[:streams * stream_len] = targets.reshape(-1)
    return result, {"sampled_proposal_targets": sampled, "streams": streams, "stream_len": stream_len}


def reset_optimizer(model) -> None:
    model.close_gpu()
    model._adam_m.clear()
    model._adam_v.clear()
    model._adam_t = 0
    model.lr = PEAK_LR
    model.min_lr_ratio = FLOOR_LR / PEAK_LR
    model.use_gpu = True


def read_training_slab(corpus: Path, bundle, offset: int):
    ids = encode(corpus, bundle, offset, SLAB)
    tail_len = bundle.chunk_memory.max_chunk_len - 1
    prefix = encode(corpus, bundle, offset - tail_len, tail_len) if tail_len else np.empty(0, np.int32)
    joined = np.concatenate((prefix, ids)) if tail_len else ids
    chunks = bundle.chunk_memory.match_stream_chunks(joined)[tail_len:]
    return ids, chunks


def train_arm(seed_model, bundle, corpus, *, proposal_distill: bool, total_steps: int):
    model = copy.deepcopy(seed_model)
    reset_optimizer(model)
    policy = bundle.class_policy
    steps_per_slab = None
    slabs = []
    for slab_index, offset in enumerate(range(TRAIN_START, TRAIN_START + TRAIN_TOKENS, SLAB)):
        ids, chunks = read_training_slab(corpus, bundle, offset)
        t_steps = min(model.bptt_len, max(len(ids) // 16, 4))
        streams = min(model.batch_streams, max(len(ids) // (t_steps * 4), 1))
        this_steps = (len(ids) // streams - 1) // t_steps
        if steps_per_slab is None:
            steps_per_slab = this_steps
        elif this_steps != steps_per_slab:
            raise RuntimeError("Training slabs produced inconsistent BPTT step counts")

        targets = None
        target_info = {"sampled_proposal_targets": 0}
        if proposal_distill:
            target_start = perf_counter()
            targets, target_info = sample_proposal_targets(
                ids, model, policy, alpha=PROPOSAL_ALPHA, seed=7103 + slab_index,
            )
            target_info["target_generation_seconds"] = round(perf_counter() - target_start, 2)

        start = perf_counter()
        model.ingest_chunk(
            ids,
            target_tokens=targets,
            chunk_ids=chunks,
            total_steps_hint=total_steps,
            log_every=100,
        )
        if model._adam_t != (slab_index + 1) * this_steps:
            raise RuntimeError("Unexpected optimizer step count after a training slab")
        record = {
            "offset": offset,
            "adam_steps": model._adam_t,
            "tokens_seen": model.total_tokens_trained - seed_model.total_tokens_trained,
            "sampled_train_loss": float(model.last_loss_),
            "backend": model.train_backend,
            "training_seconds": round(perf_counter() - start, 2),
            **target_info,
        }
        slabs.append(record)
        print(json.dumps({"arm": "proposal_distill" if proposal_distill else "baseline", **record}), flush=True)
        del ids, chunks, targets
    model.close_gpu()
    return model, slabs, (steps_per_slab or 0) * 8


def evaluate_arm(model, dev):
    reports = {}
    for offset, (tokens, chunks) in dev.items():
        reports[str(offset)] = evaluate(model, tokens, chunks)
        print(json.dumps({"dev_offset": offset, **{k: v for k, v in reports[str(offset)].items()
                                                   if not k.startswith("block_")}}), flush=True)
    return reports


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / "summary.json"
    if summary_path.exists() and any(OUT.glob("*.pkl.gz")):
        raise SystemExit(f"Refusing to overwrite existing run: {summary_path}")

    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    seed_model = bundle.stateful_policy
    if (seed_model.vocab_size != 4096 or not seed_model._fitted
            or bundle.metadata.get("train_tokens") != TRAIN_START):
        raise ValueError("Expected the fitted 64M V=4096 checkpoint as matched initialization")

    # Preload matched validation windows once; all are below the reserved @260M seal.
    dev = prepare_dev(CORPUS, bundle, DEV_OFFSETS)
    t_steps = min(seed_model.bptt_len, max(SLAB // 16, 4))
    streams = min(seed_model.batch_streams, max(SLAB // (t_steps * 4), 1))
    steps_per_slab = (SLAB // streams - 1) // t_steps
    total_steps = steps_per_slab * (TRAIN_TOKENS // SLAB)
    setup = {
        "initial_checkpoint": str(CHECKPOINT),
        "train_interval": [TRAIN_START, TRAIN_START + TRAIN_TOKENS],
        "matched_initialization": True,
        "vocab": seed_model.vocab_size,
        "hidden_dim": seed_model.hidden_dim,
        "layers": seed_model.num_layers,
        "fw_dim": seed_model.fw_dim,
        "batch_streams": streams,
        "bptt_len": t_steps,
        "steps_per_slab": steps_per_slab,
        "planned_steps": total_steps,
        "peak_lr": PEAK_LR,
        "floor_lr": FLOOR_LR,
        "proposal_distill": {
            "alpha": PROPOSAL_ALPHA,
            "sampling_estimator": "sample from (1-alpha)*true_next + alpha*structural_proposal",
            "proposal_source": "64M frozen self-discovered class-transition policy",
            "top_k": PROPOSAL_TOP_K,
            "top_classes": PROPOSAL_TOP_CLASSES,
            "local_weight": PROPOSAL_LOCAL_WEIGHT,
            "semantic_gamma": PROPOSAL_SEMANTIC_GAMMA,
        },
        "dev_offsets": list(DEV_OFFSETS),
    }
    write_json(summary_path, {"setup": setup, "status": "training"})
    dev_initial = evaluate_arm(copy.deepcopy(seed_model), dev)

    results = {"setup": setup, "initial": dev_initial, "arms": {}}
    for name, enabled in (("baseline", False), ("proposal_distill", True)):
        model, slabs, actual_steps = train_arm(
            seed_model, bundle, CORPUS, proposal_distill=enabled, total_steps=total_steps,
        )
        if actual_steps != total_steps:
            raise RuntimeError(f"Training step plan mismatch: {actual_steps} != {total_steps}")
        model_path = OUT / f"{name}_32m.pkl.gz"
        save_model(model, model_path)
        metrics = evaluate_arm(model, dev)
        results["arms"][name] = {"checkpoint": str(model_path), "slabs": slabs, "dev": metrics}
        write_json(summary_path, results)
        del model

    for offset in DEV_OFFSETS:
        before = results["arms"]["baseline"]["dev"][str(offset)]
        after = results["arms"]["proposal_distill"]["dev"][str(offset)]
        results["arms"]["proposal_distill"]["dev"][str(offset)]["paired_nll_delta_vs_baseline"] = paired_delta(
            after, before,
        )
    results["status"] = "complete"
    write_json(summary_path, results)
    print(json.dumps({"status": "complete", "summary": str(summary_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
