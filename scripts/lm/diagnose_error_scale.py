"""Scale the ungated correction by leave-one-block error.

A positive held-out error drop keeps more of the correction. A negative drop
moves it back toward the summary prior. Missing block comparisons do not shrink
it. All-origin paired NLL versus the ungated correction is the summary.
"""

import gzip
import json

from diagnose_action_correction import correct, first_exit, kernel_raw, nll
from diagnose_block_error import BLOCK, MIN_COUNT, cross_error
from diagnose_reliability_shrink import interval
from diagnose_transition_stability import collect as collect_blocks
from diagnose_transition_stability import fit_kernel
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
KERNEL = BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz"
HORIZONS = (16, 32, 64)
WINDOW = 254_500_000
GRID = 64 // 8


def magnitude(benefit):
    if benefit is None:
        return 1.0
    return float(1.0 / (1.0 + np.exp(-benefit)))


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = __import__("pickle").load(stream)
    with gzip.open(KERNEL, "rb") as stream:
        exact = __import__("pickle").load(stream)["leaf"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    fields, strength = settings["leaf"]
    readout = readouts["leaf"]
    train = encode(bundle, read_slice(CORPUS, 0, 16_000_000))
    train = train[:len(train) // WIDTH * WIDTH]
    kernels = []
    for offset in range(0, 16_000_000, BLOCK):
        leaves, actions, *_ = collect_blocks(train[offset:offset + BLOCK], embeddings, summarizer)
        kernels.append(fit_kernel(leaves, actions, exact.n_states, exact.n_actions))
        print("FIT", offset, flush=True)
    ids = encode(bundle, read_slice(CORPUS, WINDOW, EVAL_CHARS))
    rows = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    cache, labels = {}, {}
    gains = {name: [] for name in ("scaled", "full", "gate128")}
    weights = {"helpful": [], "harmful": [], "missing": []}
    for start in range(0, len(rows), 128):
        chunk = rows[start:start + 128]
        summary = summarizer.summarize(embeddings[chunk])
        if summary.leaf.shape[1] <= GRID:
            continue
        origin = int(np.searchsorted(summary.ends, 127, side="right") - 1)
        if origin < 0 or origin + GRID >= summary.leaf.shape[1]:
            continue
        end = int(summary.ends[origin])
        if end + 1 >= WIDTH:
            continue
        key = np.asarray(summary.keys(summarizer.n_leaves, summarizer.n_older)[:, origin])
        if key.ndim == 1:
            key = key[None]
        for row in range(len(chunk)):
            leaf = int(summary.leaf[row, origin])
            action = int(chunk[row, end + 1])
            target = first_exit(summary.leaf[row], origin, 16)
            if target is None:
                continue
            destination, duration, event = target
            observed = int(readout.outcome(
                np.asarray([destination]), np.asarray([duration]), np.asarray([event]), 16)[0])
            prior = readout.probabilities(key[row:row + 1], 16, fields=fields, strength=strength)[0]
            label_key = (leaf, action)
            if label_key not in labels:
                labels[label_key] = cross_error(kernels, readout, leaf, action, 16, cache)
            benefit = labels[label_key]
            estimate = exact.predict(leaf, (action,), 16)
            marginal_estimate = exact.predict(leaf, (), 16)
            conditional = kernel_raw(estimate, readout)
            marginal = kernel_raw(marginal_estimate, readout)
            support = int(estimate.episodes)
            full_gain = 0.0
            corrected = prior
            if support and conditional is not None and marginal is not None:
                corrected, _ = correct(
                    prior, conditional, marginal, support, int(marginal_estimate.episodes), strength)
                full_gain = nll(prior, observed) - nll(corrected, observed) or 0.0
            weight = magnitude(benefit)
            mixed = weight * np.asarray(corrected) + (1.0 - weight) * prior
            scaled_gain = nll(prior, observed) - nll(mixed, observed) or 0.0
            group = "missing" if benefit is None else ("helpful" if benefit > 0.0 else "harmful")
            weights[group].append(weight)
            gains["scaled"].append(scaled_gain)
            gains["full"].append(full_gain)
            gains["gate128"].append(full_gain if support >= 128 else 0.0)
        print("CHUNK", start, flush=True)
    scaled = np.asarray(gains["scaled"])
    full = np.asarray(gains["full"])
    gated = np.asarray(gains["gate128"])
    report = {
        "offset": WINDOW,
        "horizon": 16,
        "scaled": interval(scaled),
        "full": interval(full),
        "gate128": interval(gated),
        "scaled_minus_full": interval(scaled - full),
        "scaled_minus_gate128": interval(scaled - gated),
        "weights": {name: {"n": len(values), "mean": None if not values else float(np.mean(values))}
                    for name, values in weights.items()},
    }
    path = OUT / "error_scale.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("RESULT", json.dumps(report), flush=True)
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
