"""Evaluate a learned class-transition proposal behind the generic adoption gate."""

import argparse
import gzip
import json
import pickle
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / "core").rglob("*"):
    if directory.is_dir() and "__pycache__" not in str(directory):
        sys.path.insert(0, str(directory))

from eval_future_observation_training import CHECKPOINT, StructuralSubstrateBundle, encode, readout_states
from eval_online_history_feedback import BASE, BLOCK, WARMUP
from policy_adoption import PolicyAdoptionGate


MODEL_DIR = BASE / "online_history_16m"
CALIBRATION = (257_200_000, 258_300_000)
CONFIRMATION = (255_400_000, 258_800_000)
BLOCKS = 32
META_LCB = 0.15
MIX_WEIGHT = 0.10
PROPOSAL_K = 32


def read_windows(bundle, model, corpus, offsets, blocks_per_window):
    results = {}
    for offset in offsets:
        ids = encode(corpus, bundle, offset, blocks_per_window * BLOCK).reshape(-1, BLOCK)
        chunks = np.stack([bundle.chunk_memory.match_stream_chunks(row) for row in ids])
        rows = []
        for start in range(0, len(ids), 8):
            batch_ids = ids[start:start + 8]
            batch_chunks = chunks[start:start + 8]
            states = readout_states(model, batch_ids, batch_chunks)
            for row, row_states in zip(batch_ids, states):
                # One row stores token count, base loss/hits, proposal loss/hits,
                # and whether the structural proposal contains the true token.
                totals = np.zeros(6, dtype=np.float64)
                slow = np.zeros_like(bundle.class_policy.feature_map.embeddings_[0], dtype=np.float32)
                policy = bundle.class_policy
                for pos in range(BLOCK - 1):
                    current = int(row[pos])
                    slow = policy.update_slow_state(slow, current)
                    if pos < WARMUP:
                        continue
                    target = int(row[pos + 1])
                    if target <= 0 or target >= model.vocab_size:
                        continue

                    logits = row_states[pos] @ model.W_out_ + model.b_out_
                    logits[0] = -np.inf
                    logits -= np.max(logits)
                    base_probs = np.exp(logits)
                    base_probs /= base_probs.sum()
                    base_loss = -float(np.log(max(float(base_probs[target]), 1e-30)))
                    base_hit = int(target in np.argpartition(-base_probs, 7)[:8])

                    context = row[max(0, pos - policy.class_ctx_len + 1):pos + 1]
                    acts, probs = policy.propose_next_symbols(
                        context,
                        slow_state=slow,
                        k=PROPOSAL_K,
                        top_c=12,
                    )
                    proposal = {int(sym): float(prob) for sym, prob in zip(acts, probs)}
                    mixed_target = (1.0 - MIX_WEIGHT) * float(base_probs[target])
                    mixed_target += MIX_WEIGHT * proposal.get(target, 0.0)
                    mixed_loss = -float(np.log(max(mixed_target, 1e-30)))
                    mixed_top = base_probs * (1.0 - MIX_WEIGHT)
                    for sym, prob in proposal.items():
                        mixed_top[sym] += MIX_WEIGHT * prob
                    mixed_hit = int(target in np.argpartition(-mixed_top, 7)[:8])

                    totals[0] += 1.0
                    totals[1] += base_loss
                    totals[2] += base_hit
                    totals[3] += mixed_loss
                    totals[4] += mixed_hit
                    totals[5] += int(target in proposal)
                rows.append(totals)
        results[offset] = np.asarray(rows, dtype=np.float64)
        print("SCORED", offset, len(rows), flush=True)
    return results


def summarize(rows):
    data = np.asarray(rows, dtype=np.float64)
    n = float(data[:, 0].sum())
    rng = np.random.default_rng(8217)
    draws = rng.integers(len(data), size=(10_000, len(data)))
    sampled = data[draws]
    nll_delta = (sampled[:, :, 3].sum(axis=1) - sampled[:, :, 1].sum(axis=1)) / sampled[:, :, 0].sum(axis=1)
    top8_delta = (sampled[:, :, 4].sum(axis=1) - sampled[:, :, 2].sum(axis=1)) / sampled[:, :, 0].sum(axis=1)
    return {
        "tokens": int(n),
        "base_nll": float(data[:, 1].sum() / n),
        "proposal_nll": float(data[:, 3].sum() / n),
        "nll_delta": float((data[:, 3].sum() - data[:, 1].sum()) / n),
        "nll_delta_block_bootstrap_95": np.quantile(nll_delta, [0.025, 0.975]).tolist(),
        "base_top8": float(data[:, 2].sum() / n),
        "proposal_top8": float(data[:, 4].sum() / n),
        "top8_delta": float((data[:, 4].sum() - data[:, 2].sum()) / n),
        "top8_delta_block_bootstrap_95": np.quantile(top8_delta, [0.025, 0.975]).tolist(),
        "structural_proposal_coverage": float(data[:, 5].sum() / n),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    args = parser.parse_args()
    if args.blocks < 16:
        parser.error("Need at least 16 blocks for the fixed adoption decision")
    if args.out.exists():
        parser.error("Choose a fresh report path")

    bundle = StructuralSubstrateBundle.load(str(args.checkpoint))
    with gzip.open(args.models / "base.pkl.gz", "rb") as stream:
        model = pickle.load(stream)
    if model.history_forecast is not None:
        parser.error("Expected the ordinary SSM baseline checkpoint")
    if model.vocab_size != bundle.vocab_size:
        parser.error("Model and structural proposal vocabularies do not match")

    scores = read_windows(bundle, model, args.corpus, (*CALIBRATION, *CONFIRMATION), args.blocks)
    gate = PolicyAdoptionGate(meta_lcb=META_LCB, min_trials=16)
    calibration_first = scores[CALIBRATION[0]]
    # Each row carries the paired base and mixed policy statistics.
    for block in calibration_first[:16]:
        gate.observe(-block[1] / block[0], -block[3] / block[0])
    decision = {
        "selected": "class_transition_mix" if gate.adopted else "ssm_base",
        "decision_after_blocks": gate.finalized_after,
        "wins": gate.wins,
        "trials": gate.trials,
        "win_probability_lcb": gate.lcb,
        "mean_utility_gain": gate.mean_gain,
        "mean_utility_gain_lcb": gate.mean_gain_lcb,
    }

    calibration_replay = []
    for offset in CALIBRATION:
        branch = scores[offset].copy()
        if decision["selected"] == "ssm_base":
            branch[:, 3:5] = branch[:, 1:3]
        calibration_replay.append(branch)
    report = {
        "proposal": "self-discovered distributional symbol classes and class transitions",
        "proposal_parameters": {
            "top_candidates": PROPOSAL_K,
            "top_classes": 12,
            "mixture_weight": MIX_WEIGHT,
            "local_weight": 0.5,
            "semantic_gamma": 1.5,
        },
        "evaluation": "paired teacher-forced next-token scoring on identical prefixes",
        "gate": {
            "meta_lcb": META_LCB,
            "wilson_z": 1.0,
            "utility_lcb_z": 1.96,
            "min_trials": 16,
            "decision_window": [CALIBRATION[0], CALIBRATION[0] + 16 * BLOCK],
            **decision,
        },
        "calibration_replay": summarize(np.concatenate(calibration_replay)),
        "calibration_windows": {str(offset): summarize(value) for offset, value in scores.items()
                                if offset in CALIBRATION},
        "confirmation_windows": {str(offset): summarize(value) for offset, value in scores.items()
                                 if offset in CONFIRMATION},
        "block_scores": {str(offset): value.tolist() for offset, value in scores.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".part")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.out)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
