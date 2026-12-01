"""Can the older tree summary fill a wider frozen readout?

Same frozen 176M SSM, 32-step leaves and fixed-mean summaries as the routing check. Only the rank of the
readout basis changes (24 / 48 / 96). Each rank is compared with the known-state-difference reference at
that rank, so the recovered share of the long-history gain is measured against the same capacity.
"""

import argparse
import gzip
import pickle
from time import perf_counter

from diagnose_tree_summary_information import (
    BOUNDARIES, CHECKPOINT, OLDER, ROOT, SOURCE, SPAN, WIDTH, StructuralSubstrateBundle,
    chunk_rows, dump, encode, native_logits, np, readout_states, recurrent_rows, rows,
)
from diagnose_tree_teacher_delta import PENALTY, evaluate, fit_delta
from eval_online_history_feedback import BASE
from online_compression_tree import OnlineCompressionTree


OUT = BASE / "tree_width_capacity"
SPLITS = {"fit": (249_800_000, 1536), "dev_a": (251_600_000, 384), "dev_b": (256_450_000, 384)}
RANKS = (24, 48, 96)
ARM = "prediction_mean"


def older_features(leaves):
    """Tree summary (total, latest leaf, latest pair) at each boundary, for any feature width."""
    width = leaves.shape[2]
    rows_ = np.empty((len(leaves), len(OLDER), width * 3), dtype=np.float32)
    for i, segments in enumerate(leaves):
        tree = OnlineCompressionTree(width, span=1, detail_levels=1)
        for n, feature in enumerate(segments[:OLDER[-1]], 1):
            tree.observe(feature)
            if n >= OLDER[0]:
                rows_[i, n - OLDER[0]] = tree.summary()
    return rows_


def leaf_means(model, leaves, chunks, basis):
    parts = []
    for low in range(0, len(leaves), 256):
        region = slice(low, low + 256)
        parts.append(readout_states(model, leaves[region], chunks[region]).mean(axis=1) @ basis)
    return np.concatenate(parts)


def prepare(model, memory, ids, basis_full):
    n = len(ids)
    stop = int(BOUNDARIES[-1])
    prefix = np.ascontiguousarray(ids[:, :stop])
    full = recurrent_rows(model, prefix, chunk_rows(memory, prefix), BOUNDARIES - 1)
    suffix = ids[:, BOUNDARIES[:, None] - np.arange(64, 0, -1)].reshape(-1, 64)
    recent = recurrent_rows(model, suffix, chunk_rows(memory, suffix), [-1])[:, 0].reshape(full.shape)
    older = np.ascontiguousarray(ids[:, :OLDER[-1] * SPAN]).reshape(-1, SPAN)
    means = leaf_means(model, older, chunk_rows(memory, older), basis_full).reshape(n, -1, basis_full.shape[1])
    target = ids[:, BOUNDARIES].ravel()
    valid = target > 0
    split = {"targets": target[valid], "groups": np.repeat(np.arange(n), len(OLDER))[valid],
             "full": full.reshape(-1, model.hidden_dim)[valid],
             "recent64": recent.reshape(-1, model.hidden_dim)[valid],
             "features": {}, "shuffled": {}}
    # The top-r eigenvectors are the last r columns, so each rank is a column slice of the widest projection.
    for rank in RANKS:
        summary = older_features(np.ascontiguousarray(means[:, :, -rank:]))
        split["features"][rank] = summary.reshape(-1, 3 * rank)[valid]
        split["shuffled"][rank] = np.roll(summary, n // 2, axis=0).reshape(-1, 3 * rank)[valid]
    return split


def view(split, rank):
    return {**split, "features": {ARM: split["features"][rank]}, "shuffled": {ARM: split["shuffled"][rank]}}


def delta_r2(split, rank, basis, fit):
    center, scale, bias, weights = fit
    truth = (split["full"] - split["recent64"]) @ basis
    guess = ((split["features"][rank] - center) / scale) @ weights + bias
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
    widest = max(RANKS)
    basis_full = vectors[:, -widest:].copy()
    bases = {r: vectors[:, -r:].copy() for r in RANKS}
    readouts = {r: np.ascontiguousarray(bases[r].T @ model.W_out_) for r in RANKS}
    corpus = ROOT.parent / "data/wiki_zhihu/corpus.txt"
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    report = {"source": str(SOURCE), "leaf": SPAN, "ranks": list(RANKS), "recent": 64, "penalty": PENALTY,
              "arm": ARM, "parameters": {str(r): 3 * r * r + r for r in RANKS}, "splits": {}, "dev": {}}
    fits, train = {}, None
    for name, (offset, count) in SPLITS.items():
        count = min(count, 12) if args.smoke else count
        start = perf_counter()
        ids = encode(corpus, bundle, offset, count * WIDTH).reshape(-1, WIDTH)
        split = prepare(model, bundle.chunk_memory, ids, basis_full)
        report["splits"][name] = {"offset": offset, "blocks": count, "n": len(split["targets"])}
        print("PREPARE", name, report["splits"][name], f"{perf_counter() - start:.1f}s", flush=True)
        if name == "fit":
            train = split
            for r in RANKS:
                difference = (split["full"] - split["recent64"]) @ bases[r]
                fits[r] = fit_delta(split["features"][r], difference)
            continue
        report["dev"][name] = {}
        for r in RANKS:
            fit = fits[r]
            result = evaluate(model, view(split, r), "recent64", bases[r], readouts[r], {ARM: fit}, fit[2])
            total = result["full_minus_recent"]["nll"]["delta"]
            oracle = result["arms"]["known_rank24_difference"]["native_minus_recent"]["nll"]["delta"]
            tree = result["arms"][ARM]["native_minus_recent"]["nll"]["delta"]
            result["rank"] = r
            result["recovered_share"] = {"known_difference": oracle / total, "tree_summary": tree / total,
                                         "tree_over_known": tree / oracle if oracle else None}
            result["projected_delta_r2_fit"] = delta_r2(train, r, bases[r], fit)
            result["projected_delta_r2_dev"] = delta_r2(split, r, bases[r], fit)
            report["dev"][name][str(r)] = result
            print("DEV", name, r, {"share": result["recovered_share"],
                                   "r2_fit/dev": (result["projected_delta_r2_fit"], result["projected_delta_r2_dev"]),
                                   "kl": result["arms"][ARM]["teacher_kl"]["minus_recent"]["delta"]}, flush=True)
    dump(destination, report)


if __name__ == "__main__":
    main()
