"""Does a richer leaf (not a wider readout) let the tree summary recover more of the long-history gain?

Same frozen 176M SSM, 32-step leaves, 64-step exclusion, windows and rank-96 readout as the width check.
Every arm uses a 96-wide leaf vector so only the leaf content varies:
  mean96     : projected state mean at rank 96 (baseline from the width check)
  mean_exit  : rank-48 mean + rank-48 leaf-exit state
  mean_peak  : rank-48 mean + rank-48 state at the leaf's most surprising observation
  mean_std   : rank-48 mean + rank-48 within-leaf standard deviation
Surprise is the frozen model's own next-symbol loss; no symbol- or task-specific rule is used.
"""

import argparse
import gzip
import pickle
from time import perf_counter

from diagnose_tree_routing_and_weighting import next_surprises
from diagnose_tree_summary_information import (
    BOUNDARIES, CHECKPOINT, OLDER, ROOT, SOURCE, SPAN, WIDTH, StructuralSubstrateBundle,
    chunk_rows, dump, encode, np, readout_states, recurrent_rows,
)
from diagnose_tree_teacher_delta import PENALTY, evaluate, fit_delta
from diagnose_tree_width_capacity import older_features
from eval_online_history_feedback import BASE


OUT = BASE / "tree_leaf_content"
SPLITS = {"fit": (249_800_000, 1536), "dev_a": (251_600_000, 384), "dev_b": (256_450_000, 384)}
RANK, HALF = 96, 48
ARMS = ("mean96", "mean_exit", "mean_peak", "mean_std")
PAIRS = tuple((arm, "mean96") for arm in ARMS[1:])


def leaf_vectors(model, leaves, chunks, basis):
    low_basis = basis[:, -HALF:]
    out = {arm: [] for arm in ARMS}
    for low in range(0, len(leaves), 256):
        region = slice(low, low + 256)
        tokens = leaves[region]
        states = readout_states(model, tokens, chunks[region])
        half = states @ low_basis
        mean = half.mean(axis=1)
        surprise = next_surprises(model, states, tokens)
        surprise[tokens <= 0] = -1.0
        surprise[:, 0] = -1.0
        peak = np.where(surprise.max(axis=1) > 0, surprise.argmax(axis=1), tokens.shape[1] - 1)
        out["mean96"].append(states.mean(axis=1) @ basis)
        out["mean_exit"].append(np.concatenate((mean, half[:, -1]), axis=1))
        out["mean_peak"].append(np.concatenate((mean, half[np.arange(len(tokens)), peak]), axis=1))
        out["mean_std"].append(np.concatenate((mean, half.std(axis=1)), axis=1))
    return {arm: np.concatenate(parts) for arm, parts in out.items()}


def prepare(model, memory, ids, basis):
    n = len(ids)
    stop = int(BOUNDARIES[-1])
    prefix = np.ascontiguousarray(ids[:, :stop])
    full = recurrent_rows(model, prefix, chunk_rows(memory, prefix), BOUNDARIES - 1)
    suffix = ids[:, BOUNDARIES[:, None] - np.arange(64, 0, -1)].reshape(-1, 64)
    recent = recurrent_rows(model, suffix, chunk_rows(memory, suffix), [-1])[:, 0].reshape(full.shape)
    older = np.ascontiguousarray(ids[:, :OLDER[-1] * SPAN]).reshape(-1, SPAN)
    leaves = leaf_vectors(model, older, chunk_rows(memory, older), basis)
    target = ids[:, BOUNDARIES].ravel()
    valid = target > 0
    split = {"targets": target[valid], "groups": np.repeat(np.arange(n), len(OLDER))[valid],
             "full": full.reshape(-1, model.hidden_dim)[valid],
             "recent64": recent.reshape(-1, model.hidden_dim)[valid],
             "features": {}, "shuffled": {}}
    for arm, vectors in leaves.items():
        summary = older_features(vectors.reshape(n, -1, RANK))
        split["features"][arm] = summary.reshape(-1, 3 * RANK)[valid]
        split["shuffled"][arm] = np.roll(summary, n // 2, axis=0).reshape(-1, 3 * RANK)[valid]
    return split


def delta_r2(split, arm, basis, fit):
    center, scale, bias, weights = fit
    truth = (split["full"] - split["recent64"]) @ basis
    guess = ((split["features"][arm] - center) / scale) @ weights + bias
    return float(1.0 - np.mean((truth - guess) ** 2) / np.mean((truth - bias) ** 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = OUT.with_name(f"{OUT.name}_smoke") if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "summary.json"
    if destination.exists():
        parser.error("this report already exists")

    with gzip.open(SOURCE, "rb") as stream:
        model = pickle.load(stream)
    if model.W_history_ is not None or model.vocab_size != 4096:
        raise ValueError("Expected the frozen 176M V4096 control")
    known = model.W_out_[:, 1:]
    _, vectors = np.linalg.eigh(known @ known.T)
    basis = vectors[:, -RANK:].copy()
    readout = np.ascontiguousarray(basis.T @ model.W_out_)
    corpus = ROOT.parent / "data/wiki_zhihu/corpus.txt"
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    report = {"source": str(SOURCE), "leaf": SPAN, "rank": RANK, "half": HALF, "recent": 64, "penalty": PENALTY,
              "arms": list(ARMS), "splits": {}, "dev": {}}
    fits, train = {}, None
    for name, (offset, count) in SPLITS.items():
        count = min(count, 12) if args.smoke else count
        start = perf_counter()
        ids = encode(corpus, bundle, offset, count * WIDTH).reshape(-1, WIDTH)
        split = prepare(model, bundle.chunk_memory, ids, basis)
        report["splits"][name] = {"offset": offset, "blocks": count, "n": len(split["targets"])}
        print("PREPARE", name, report["splits"][name], f"{perf_counter() - start:.1f}s", flush=True)
        if name == "fit":
            train = split
            difference = (split["full"] - split["recent64"]) @ basis
            fits = {arm: fit_delta(split["features"][arm], difference) for arm in ARMS}
            bias = difference.mean(axis=0)
            continue
        result = evaluate(model, split, "recent64", basis, readout, fits, bias, comparisons=PAIRS)
        total = result["full_minus_recent"]["nll"]["delta"]
        oracle = result["arms"]["known_rank24_difference"]["native_minus_recent"]["nll"]["delta"]
        result["recovered_share"] = {"known_difference": oracle / total}
        for arm in ARMS:
            gain = result["arms"][arm]["native_minus_recent"]["nll"]["delta"]
            result["recovered_share"][arm] = gain / total
            result["arms"][arm]["projected_delta_r2_fit"] = delta_r2(train, arm, basis, fits[arm])
            result["arms"][arm]["projected_delta_r2_dev"] = delta_r2(split, arm, basis, fits[arm])
        report["dev"][name] = result
        print("DEV", name, result["recovered_share"], flush=True)
    dump(destination, report)


if __name__ == "__main__":
    main()
