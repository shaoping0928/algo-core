"""Replay a paired policy adoption gate on matched language checkpoints."""

import argparse
import gzip
import json
import math
import pickle
from pathlib import Path
from time import perf_counter

from diagnose_rollout_context import decode, sample
from eval_future_observation_training import CHECKPOINT, ROOT, StructuralSubstrateBundle, encode, np
from eval_online_history_feedback import BASE, BLOCK, WARMUP, describe, evaluate, paired
from policy_adoption import PolicyAdoptionGate


CALIBRATION = (257_200_000, 258_300_000)
CONFIRMATION = (255_400_000, 258_800_000)
THRESHOLDS = (0.15, 0.65)
MIN_TRIALS = 16
TRAIN_START, TRAIN_LENGTH = 176_000_000, 4_000_000


def score_windows(bundle, corpus, models, offsets, count):
    results = {}
    for offset in offsets:
        ids = encode(corpus, bundle, offset, count * BLOCK).reshape(count, BLOCK)
        chunks = np.stack([bundle.chunk_memory.match_stream_chunks(row) for row in ids])
        incumbent, proposal = (evaluate(model, ids, chunks) for model in models)
        if len(incumbent) != count or not np.array_equal(incumbent[:, 0], proposal[:, 0]):
            raise ValueError("Paired policies must score the same target positions")
        if not np.isfinite(incumbent).all() or not np.isfinite(proposal).all() or (incumbent[:, 0] <= 0).any():
            raise ValueError("Every block must have finite scores and at least one known target")
        results[offset] = incumbent, proposal
        print("SCORED", offset, count, flush=True)
    return results


def replay(windows, gates):
    trace = []
    selected = {threshold: [] for threshold in gates}
    for offset, (base, history) in windows.items():
        for index, (incumbent, proposal) in enumerate(zip(base, history)):
            active = {}
            evidence = {}
            for threshold, gate in gates.items():
                active[threshold] = "history" if gate.adopted else "base"
                selected[threshold].append(proposal if gate.adopted else incumbent)
                gate.observe(-incumbent[1] / incumbent[0], -proposal[1] / proposal[0])
                evidence[threshold] = {
                    "win_lcb": gate.lcb,
                    "mean_gain": gate.mean_gain,
                    "mean_gain_lcb": gate.mean_gain_lcb if math.isfinite(gate.mean_gain_lcb) else None,
                    "finalized": gate.finalized_after is not None,
                }
            trace.append({
                "offset": offset + BLOCK * index,
                "base": incumbent.tolist(),
                "history": proposal.tolist(),
                "active_before_feedback": active,
                "lcb_after_feedback": evidence,
            })
    baseline = np.concatenate([base for base, _ in windows.values()])
    decisions = {}
    for threshold, gate in gates.items():
        decisions[threshold] = {
            "after_blocks": gate.adopted_after,
            "first_adopted_after_offset": (
                trace[gate.adopted_after - 1]["offset"] if gate.adopted else None
            ),
            "wins": gate.wins,
            "trials": gate.trials,
            "final_lcb": gate.lcb,
            "mean_utility_gain": gate.mean_gain,
            "mean_utility_gain_lcb": gate.mean_gain_lcb,
            "finalized_after": gate.finalized_after,
            "peak_lcb_after_warmup": max(
                row["lcb_after_feedback"][threshold]["win_lcb"]
                for row in trace[gate.min_trials - 1:]
            ),
            "selected": "history" if gate.adopted else "base",
            "blocks_using_history": sum(
                row["active_before_feedback"][threshold] == "history" for row in trace
            ),
            "replay_minus_base": paired(baseline, np.asarray(selected[threshold])),
        }
    return trace, decisions


def summarize(windows, choices):
    return {
        offset: {
            "base": describe(base),
            "history": describe(history),
            "history_minus_base": paired(base, history),
            "history_wins": int(np.count_nonzero(history[:, 1] < base[:, 1])),
            "frozen_thresholds": {
                threshold: {
                    "selected": choice["selected"],
                    "minus_base": paired(base, history if choice["selected"] == "history" else base),
                }
                for threshold, choice in choices.items()
            },
            "blocks": {"base": base.tolist(), "history": history.tolist()},
        }
        for offset, (base, history) in windows.items()
    }


def rollout(bundle, model, prompt, draws):
    model.reset_state()
    history = []

    def commit(symbol):
        history.append(symbol)
        model.observe(symbol, chunk_id=bundle.chunk_memory.committed_chunk_id(history[-6:]))

    for symbol in prompt:
        commit(symbol)
    suffix = []
    for draw in draws:
        probabilities = sorted(model.predict_symbol_map(k=8).items(), key=lambda item: (-item[1], item[0]))
        acts, probs = zip(*probabilities)
        symbol, _ = sample(acts, probs, draw)
        suffix.append(symbol)
        commit(symbol)
    trigrams = list(zip(suffix, suffix[1:], suffix[2:]))
    return {
        "text": decode(bundle, suffix),
        "repeat_trigrams": len(trigrams) - len(set(trigrams)),
    }


def continue_pair(bundle, corpus, models, decisions, count):
    tokens = encode(corpus, bundle, TRAIN_START, TRAIN_LENGTH)
    chunks = bundle.chunk_memory.match_stream_chunks(tokens)
    training = {}
    for label, model in zip(("base", "history"), models):
        model.close_gpu()
        model._adam_m.clear()
        model._adam_v.clear()
        model._adam_t = 0
        model.lr, model.min_lr_ratio = 0.0003, 2 / 3
        model.use_gpu = True
        if not model._ensure_gpu_trainer(model.batch_streams, model.bptt_len):
            raise RuntimeError("The continuation comparison requires OpenCL")
        model._gpu.wide_sgemm = True
        before = model.total_tokens_trained
        start = perf_counter()
        model.ingest_chunk(tokens, chunk_ids=chunks, log_every=50)
        seconds = perf_counter() - start
        model.close_gpu()
        positions = model.total_tokens_trained - before
        if positions <= 0 or not model.train_backend.startswith("opencl:"):
            raise RuntimeError("Training must run on OpenCL and update the checkpoint")
        training[label] = dict(positions=positions, updates=model._adam_t,
                               seconds=seconds, last_loss=model.last_loss_,
                               backend=model.train_backend)
        print("TRAIN", label, training[label], flush=True)
    for key in ("positions", "updates"):
        if training["base"][key] != training["history"][key]:
            raise RuntimeError(f"Unequal training budget for {key}")
    confirmation = score_windows(bundle, corpus, models, CONFIRMATION, count)
    samples = []
    for offset in CONFIRMATION:
        for index in (i * count // 4 for i in range(4)):
            start = offset + index * BLOCK
            length = 48
            sample_ids = encode(corpus, bundle, start, WARMUP + 1 + length).tolist()
            prompt, reference = sample_ids[:-length], sample_ids[-length:]
            draws = np.random.default_rng(start).random(length)
            samples.append({
                "offset": start,
                "prompt_tail": decode(bundle, prompt[-96:]),
                "reference": decode(bundle, reference),
                **{label: rollout(bundle, model, prompt, draws)
                   for label, model in zip(("base", "history"), models)},
            })
    return {
        "training_interval": [TRAIN_START, TRAIN_START + TRAIN_LENGTH],
        "train": training,
        "confirmation": summarize(confirmation, decisions),
        "rollouts": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=BASE / "online_history_16m")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--continue-from", type=Path, help="Run the 4M continuation of frozen decisions")
    args = parser.parse_args()
    offsets = sorted((*CALIBRATION, *CONFIRMATION, 260_000_000))
    if not MIN_TRIALS <= args.blocks <= min(np.diff(offsets)) // BLOCK:
        parser.error(f"Use at least {MIN_TRIALS} blocks per window and keep windows disjoint below 260M")
    if args.out.exists():
        parser.error("Choose a fresh report path")
    models = []
    for label in ("base", "history"):
        with gzip.open(args.models / f"{label}.pkl.gz", "rb") as stream:
            models.append(pickle.load(stream))
    base, history = models
    if base.total_tokens_trained != history.total_tokens_trained or (
        base.history_forecast is not None or history.history_forecast is None
    ):
        raise ValueError("Expected a matched baseline and history checkpoint pair")

    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if any(m.vocab_size != len(bundle.itos) or m.chunk_vocab_size != bundle.chunk_memory.n_multi_chunks + 1
           for m in models):
        raise ValueError("Checkpoints must use the original symbol and chunk dictionaries")
    corpus = ROOT.parent / "data/wiki_zhihu/corpus.txt"
    report = {
        "models": str(args.models),
        "unit": "one block, strict paired mean NLL improvement",
        "block_width": BLOCK,
        "blocks_per_window": args.blocks,
        "minimum_trials": MIN_TRIALS,
        "wilson_z": 1.0,
        "utility_effect_lcb_z": 1.96,
        "minimum_mean_utility_gain": 0.0,
    }
    if args.continue_from:
        prior = json.loads(args.continue_from.read_text(encoding="utf-8"))
        if Path(prior["models"]).resolve() != args.models.resolve() or args.blocks != prior["blocks_per_window"]:
            parser.error("Use the same checkpoints and evaluation budget as the frozen report")
        decisions = prior["decisions"]
        if {choice["selected"] for choice in decisions.values()} != {"base", "history"}:
            parser.error("Continuation requires distinct frozen decisions")
        report.update(decisions=decisions, decision_report=str(args.continue_from),
                      **continue_pair(bundle, corpus, models, decisions, args.blocks))
    else:
        gates = {
            threshold: PolicyAdoptionGate(meta_lcb=threshold, min_trials=MIN_TRIALS)
            for threshold in THRESHOLDS
        }
        report["minimum_trials"] = MIN_TRIALS
        calibration = score_windows(bundle, corpus, models, CALIBRATION, args.blocks)
        trace, decisions = replay(calibration, gates)
        print("FROZEN", json.dumps(decisions), flush=True)
        confirmation = score_windows(bundle, corpus, models, CONFIRMATION, args.blocks)
        report.update(decisions=decisions, calibration_trace=trace,
                      calibration=summarize(calibration, decisions),
                      confirmation=summarize(confirmation, decisions))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".part")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.out)


if __name__ == "__main__":
    main()
