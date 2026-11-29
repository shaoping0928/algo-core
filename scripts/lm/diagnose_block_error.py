"""Use leave-one-block error to separate helpful and harmful action corrections.

Each training block is predicted by the other blocks. The action distribution
must beat that block's own leaf marginal before the correction is applied to
text. All-origin paired NLL is the summary. The fixed gate remains a control.
"""

import gzip
import json
import pickle

from diagnose_action_correction import correct, first_exit, kernel_raw, nll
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
BLOCK = 4_000_000
CONFIRM = 256_800_000
GRID = 64 // 8
MIN_COUNT = 8


def cross_error(kernels, readout, leaf, action, horizon, cache):
    """Return the mean held-out NLL drop from using the action, or None."""
    folds = []
    packed = []
    for kernel in kernels:
        key = (id(kernel), leaf, action, horizon)
        if key not in cache:
            estimate = kernel.predict(leaf, (action,), horizon)
            marginal_estimate = kernel.predict(leaf, (), horizon)
            cache[key] = (
                kernel_raw(estimate, readout), int(estimate.episodes),
                kernel_raw(marginal_estimate, readout), int(marginal_estimate.episodes),
            )
        packed.append(cache[key])
    for index, (empirical, count, _, _) in enumerate(packed):
        if empirical is None or count < MIN_COUNT:
            continue
        actions, marginals = [], []
        for other, (action_dist, action_count, marginal_dist, marginal_count) in enumerate(packed):
            if other == index:
                continue
            if action_dist is not None and action_count >= MIN_COUNT:
                actions.append(action_dist)
            if marginal_dist is not None and marginal_count >= MIN_COUNT:
                marginals.append(marginal_dist)
        if not actions or not marginals:
            continue
        predicted_action = np.mean(actions, axis=0)
        predicted_marginal = np.mean(marginals, axis=0)
        predicted_action /= predicted_action.sum()
        predicted_marginal /= predicted_marginal.sum()
        marginal_nll = -np.sum(empirical * np.log(np.maximum(predicted_marginal, 1e-8)))
        action_nll = -np.sum(empirical * np.log(np.maximum(predicted_action, 1e-8)))
        folds.append(float(marginal_nll - action_nll))
    if not folds:
        return None
    return float(np.mean(folds))


def main(offset=CONFIRM, destination=None):
    print("LOAD", offset, flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    with gzip.open(KERNEL, "rb") as stream:
        exact = pickle.load(stream)["leaf"]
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
    ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
    rows = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    cache, labels = {}, {}
    grouped = {name: {str(horizon): [] for horizon in HORIZONS} for name in ("selected", "full", "gate128")}
    split = {str(horizon): {"helpful": [], "harmful": []} for horizon in HORIZONS}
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
            for horizon in HORIZONS:
                target = first_exit(summary.leaf[row], origin, horizon)
                if target is None:
                    continue
                destination, duration, event = target
                observed = int(readout.outcome(
                    np.asarray([destination]), np.asarray([duration]), np.asarray([event]), horizon)[0])
                prior = readout.probabilities(key[row:row + 1], horizon, fields=fields, strength=strength)[0]
                label_key = (leaf, action, horizon)
                if label_key not in labels:
                    labels[label_key] = cross_error(kernels, readout, leaf, action, horizon, cache)
                benefit = labels[label_key]
                estimate = exact.predict(leaf, (action,), horizon)
                marginal_estimate = exact.predict(leaf, (), horizon)
                conditional = kernel_raw(estimate, readout)
                marginal = kernel_raw(marginal_estimate, readout)
                support = int(estimate.episodes)
                full_gain = 0.0
                if support and conditional is not None and marginal is not None:
                    corrected, _ = correct(
                        prior, conditional, marginal, support, int(marginal_estimate.episodes), strength)
                    full_gain = nll(prior, observed) - nll(corrected, observed) or 0.0
                gate_gain = full_gain if support >= 128 else 0.0
                selected_gain = full_gain if benefit is not None and benefit > 0.0 else 0.0
                name = "helpful" if benefit is not None and benefit > 0.0 else "harmful"
                split[str(horizon)][name].append(full_gain)
                grouped["selected"][str(horizon)].append(selected_gain)
                grouped["full"][str(horizon)].append(full_gain)
                grouped["gate128"][str(horizon)].append(gate_gain)
        print("CHUNK", start, flush=True)
    report = {"offset": offset, "horizons": {}}
    for horizon in HORIZONS:
        selected = np.asarray(grouped["selected"][str(horizon)])
        full = np.asarray(grouped["full"][str(horizon)])
        gated = np.asarray(grouped["gate128"][str(horizon)])
        report["horizons"][str(horizon)] = {
            "selected": interval(selected),
            "full": interval(full),
            "gate128": interval(gated),
            "selected_minus_full": interval(selected - full),
            "selected_minus_gate128": interval(selected - gated),
            "helpful_full_gain": interval(split[str(horizon)]["helpful"]) if split[str(horizon)]["helpful"] else None,
            "harmful_full_gain": interval(split[str(horizon)]["harmful"]) if split[str(horizon)]["harmful"] else None,
            "helpful_rate": float(len(split[str(horizon)]["helpful"]) / max(len(selected), 1)),
        }
        print("H", horizon, json.dumps(report["horizons"][str(horizon)]), flush=True)
    from pathlib import Path
    path = OUT / "block_error.json" if not isinstance(destination, str) else Path(destination)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    import sys
    chosen = int(sys.argv[1]) if len(sys.argv) > 1 else CONFIRM
    target = None if len(sys.argv) < 3 else sys.argv[2]
    main(chosen, target)
