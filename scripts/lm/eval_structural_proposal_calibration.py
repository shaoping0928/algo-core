"""Cross-calibrate a learned structural proposal, then gate it on fresh blocks."""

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
WEIGHTS = (0.0, 0.025, 0.05, 0.10, 0.20)
TOP_CANDIDATES = 32
TOP_CLASSES = 12
CALIBRATION_OFFSET = 256_000_000
GATE_OFFSET = 256_500_000
CONFIRMATION_OFFSET = 259_400_000
MIN_TRIALS = 32
META_LCB = 0.15


def collect_window(bundle, model, corpus, offset, block_count, weights):
    ids = encode(corpus, bundle, offset, block_count * BLOCK).reshape(-1, BLOCK)
    chunks = np.stack([bundle.chunk_memory.match_stream_chunks(row) for row in ids])
    rows = []
    policy = bundle.class_policy
    for start in range(0, len(ids), 8):
        batch_ids = ids[start:start + 8]
        batch_chunks = chunks[start:start + 8]
        states = readout_states(model, batch_ids, batch_chunks)
        for row, row_states in zip(batch_ids, states):
            totals = np.zeros(3 + 2 * len(weights) + 1, dtype=np.float64)
            slow = np.zeros_like(policy.feature_map.embeddings_[0], dtype=np.float32)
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
                context = row[max(0, pos - policy.class_ctx_len + 1):pos + 1]
                actions, proposal_probs = policy.propose_next_symbols(
                    context,
                    slow_state=slow,
                    k=TOP_CANDIDATES,
                    top_c=TOP_CLASSES,
                )
                proposal = {int(sym): float(prob) for sym, prob in zip(actions, proposal_probs)}
                totals[0] += 1.0
                totals[1] += -np.log(max(float(base_probs[target]), 1e-30))
                totals[2] += int(target in np.argpartition(-base_probs, 7)[:8])

                for index, weight in enumerate(weights):
                    mixed = base_probs * (1.0 - weight)
                    for sym, probability in proposal.items():
                        mixed[sym] += weight * probability
                    mixed_target = float(mixed[target])
                    col = 3 + 2 * index
                    totals[col] += -np.log(max(mixed_target, 1e-30))
                    totals[col + 1] += int(target in np.argpartition(-mixed, 7)[:8])
                totals[-1] += int(target in proposal)
            rows.append(totals)
    print("SCORED", offset, len(rows), flush=True)
    return np.asarray(rows, dtype=np.float64)


def _metrics(rows, weight_index, weights):
    data = np.asarray(rows, dtype=np.float64)
    n = float(data[:, 0].sum())
    col = 3 + 2 * weight_index
    return {
        "weight": float(weights[weight_index]),
        "tokens": int(n),
        "base_nll": float(data[:, 1].sum() / n),
        "proposal_nll": float(data[:, col].sum() / n),
        "nll_improvement": float((data[:, 1].sum() - data[:, col].sum()) / n),
        "base_top8": float(data[:, 2].sum() / n),
        "proposal_top8": float(data[:, col + 1].sum() / n),
        "top8_improvement": float((data[:, col + 1].sum() - data[:, 2].sum()) / n),
        "true_symbol_coverage": float(data[:, -1].sum() / n),
    }


def bootstrap_interval(rows, weight_index, weights, draws=10_000, seed=8217):
    data = np.asarray(rows, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sample = data[rng.integers(len(data), size=(draws, len(data)))]
    col = 3 + 2 * weight_index
    denom = sample[:, :, 0].sum(axis=1)
    nll = (sample[:, :, 1].sum(axis=1) - sample[:, :, col].sum(axis=1)) / denom
    top8 = (sample[:, :, col + 1].sum(axis=1) - sample[:, :, 2].sum(axis=1)) / denom
    return {
        "weight": float(weights[weight_index]),
        "nll_improvement_95": np.quantile(nll, [0.025, 0.975]).tolist(),
        "top8_improvement_95": np.quantile(top8, [0.025, 0.975]).tolist(),
    }


def cross_validate_weight(rows, weights):
    data = np.asarray(rows, dtype=np.float64)
    n_blocks = len(data)
    fold_selected = []
    heldout_loss_sums = np.zeros(len(weights), dtype=np.float64)
    heldout_counts = np.zeros(len(weights), dtype=np.float64)
    folds = np.array_split(np.arange(n_blocks), 4)
    for heldout in folds:
        keep = np.ones(n_blocks, dtype=bool)
        keep[heldout] = False
        train = data[keep]
        validation = data[heldout]
        train_n = train[:, 0].sum()
        train_losses = [train[:, 3 + 2 * i].sum() / train_n for i in range(len(weights))]
        chosen = min(range(len(weights)), key=lambda i: (train_losses[i], weights[i]))
        fold_selected.append(chosen)
        for index in range(len(weights)):
            col = 3 + 2 * index
            heldout_loss_sums[index] += validation[:, col].sum()
            heldout_counts[index] += validation[:, 0].sum()
    cv_losses = heldout_loss_sums / np.maximum(heldout_counts, 1.0)
    final = min(range(len(weights)), key=lambda i: (cv_losses[i], weights[i]))
    counts = {str(weights[i]): int(fold_selected.count(i)) for i in range(len(weights))}
    return {
        "selected_weight": float(weights[final]),
        "four_fold_contiguous_cv_nll_by_weight": {
            str(weight): float(loss) for weight, loss in zip(weights, cv_losses)
        },
        "selected_cv_nll": float(cv_losses[final]),
        "fold_weight_counts": counts,
        "folds": [fold.tolist() for fold in folds],
    }, final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=MIN_TRIALS)
    args = parser.parse_args()
    if args.blocks < MIN_TRIALS or args.out.exists():
        parser.error(f"Use at least {MIN_TRIALS} blocks and a fresh output path")

    bundle = StructuralSubstrateBundle.load(str(args.checkpoint))
    with gzip.open(args.models / "base.pkl.gz", "rb") as stream:
        model = pickle.load(stream)
    if model.history_forecast is not None or model.vocab_size != bundle.vocab_size:
        parser.error("Expected a matched ordinary SSM and structural vocabulary")

    calibration = collect_window(bundle, model, args.corpus, CALIBRATION_OFFSET, args.blocks, WEIGHTS)
    cv, chosen_index = cross_validate_weight(calibration, WEIGHTS)
    chosen_weight = WEIGHTS[chosen_index]

    gate_rows = collect_window(bundle, model, args.corpus, GATE_OFFSET, args.blocks, WEIGHTS)
    gate = PolicyAdoptionGate(meta_lcb=META_LCB, min_trials=MIN_TRIALS)
    for block in gate_rows:
        col = 3 + 2 * chosen_index
        gate.observe(-block[1] / block[0], -block[col] / block[0])
    decision = {
        "selected": "class_transition_mix" if gate.adopted else "ssm_base",
        "after_blocks": gate.finalized_after,
        "wins": gate.wins,
        "trials": gate.trials,
        "win_probability_lcb": gate.lcb,
        "mean_utility_gain": gate.mean_gain,
        "mean_utility_gain_lcb": gate.mean_gain_lcb,
    }

    confirmation = collect_window(bundle, model, args.corpus, CONFIRMATION_OFFSET, args.blocks, WEIGHTS)
    report = {
        "proposal": "self-discovered symbol classes and class transitions",
        "proposal_parameters": {
            "weights_tested": list(WEIGHTS),
            "selected_weight": float(chosen_weight),
            "top_candidates": TOP_CANDIDATES,
            "top_classes": TOP_CLASSES,
            "local_weight": 0.5,
            "semantic_gamma": 1.5,
        },
        "protocol": {
            "calibration_window": [CALIBRATION_OFFSET, CALIBRATION_OFFSET + args.blocks * BLOCK],
            "gate_window": [GATE_OFFSET, GATE_OFFSET + args.blocks * BLOCK],
            "confirmation_window": [CONFIRMATION_OFFSET, CONFIRMATION_OFFSET + args.blocks * BLOCK],
            "block_width": BLOCK,
            "minimum_gate_blocks": MIN_TRIALS,
            "gate_meta_lcb": META_LCB,
            "gate_utility_lcb_z": 1.96,
        },
        "calibration_cv": cv,
        "gate_decision": decision,
        "calibration_metrics": [_metrics(calibration, i, WEIGHTS) for i in range(len(WEIGHTS))],
        "calibration_intervals": [bootstrap_interval(calibration, i, WEIGHTS) for i in range(len(WEIGHTS))],
        "gate_selected_weight_metrics": _metrics(gate_rows, chosen_index, WEIGHTS),
        "gate_selected_weight_interval": bootstrap_interval(gate_rows, chosen_index, WEIGHTS),
        "confirmation_selected_weight_metrics": _metrics(confirmation, chosen_index, WEIGHTS),
        "confirmation_selected_weight_interval": bootstrap_interval(confirmation, chosen_index, WEIGHTS),
        "block_scores": {
            str(CALIBRATION_OFFSET): calibration.tolist(),
            str(GATE_OFFSET): gate_rows.tolist(),
            str(CONFIRMATION_OFFSET): confirmation.tolist(),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".part")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.out)
    print(json.dumps({k: v for k, v in report.items() if k != "block_scores"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
