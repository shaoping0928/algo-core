"""Fit generic multiscale stage transitions on a bounded text corpus and audit them."""

import argparse
import gzip
import json
import pickle

from eval_hierarchical_stage_guidance import BASE, CHECKPOINT, CORPUS, StructuralSubstrateBundle, encode, np, read_slice
from multiscale_stage_model import (
    StageEncoder, duration_counts, pool_stage_successors, score_stage_successors,
    stage_descriptors, transition_counts,
)

WIDTH = 256
STRIDE = 8
HORIZONS = (16, 32, 64)
OFFSETS = tuple(h // STRIDE for h in HORIZONS)
STATES = 24
CHUNK_BLOCKS = 1024
CALIBRATION = 257_600_000
DEVELOPMENT = (258_500_000, 259_100_000)
EVAL_CHARS = 262_144


def summaries(ids, embeddings):
    return stage_descriptors(embeddings[ids.reshape(-1, WIDTH)], stride=STRIDE)


def label_stream(ids, embeddings, short, full):
    short_ids, full_ids = [], []
    for start in range(0, len(ids), CHUNK_BLOCKS * WIDTH):
        _, recent, descriptors = summaries(ids[start:start + CHUNK_BLOCKS * WIDTH], embeddings)
        short_ids.append(short.encode(recent))
        full_ids.append(full.encode(descriptors))
    return np.concatenate(short_ids), np.concatenate(full_ids)


def metrics(train, short_train, held_out, short_held_out, mapping):
    report = score_stage_successors(train, held_out, mapping)
    short_fit_log = np.log((short_train + 0.5) / (short_train + 0.5).sum(axis=-1, keepdims=True))
    report["fine_from_recent_only"] = (
        -(short_held_out * short_fit_log).sum(axis=(1, 2)) / short_held_out.sum(axis=(1, 2))
    ).tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-m", type=int, choices=(16, 32), default=16)
    args = parser.parse_args()
    out = BASE / f"multiscale_stage_{args.train_m}m"
    out.mkdir(parents=True, exist_ok=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    # The existing symbol projection was fitted on the first 400k training characters.
    embeddings = bundle.stage_model.feature_map.embeddings_
    train_chars = args.train_m * 1_000_000
    train_ids = encode(bundle, read_slice(CORPUS, 0, train_chars))
    # Discover states on uniformly spaced blocks, then count edges on every block.
    _, recent, full_desc = summaries(train_ids.reshape(-1, WIDTH)[::64].ravel(), embeddings)
    short = StageEncoder().fit(recent.reshape(-1, recent.shape[-1]), STATES)
    full = StageEncoder().fit(full_desc.reshape(-1, full_desc.shape[-1]), STATES)
    short_ids, full_ids = label_stream(train_ids, embeddings, short, full)
    train = transition_counts(full_ids, STATES, OFFSETS)
    short_train = transition_counts(short_ids, STATES, OFFSETS, destinations=full_ids)
    print("FIT", len(train_ids), "successor_pairs", train.sum(axis=(1, 2)).tolist(), flush=True)

    def split(offset):
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        return label_stream(ids, embeddings, short, full)

    _, cal_ids = split(CALIBRATION)
    mapping, merges = pool_stage_successors(train, transition_counts(cal_ids, STATES, OFFSETS))
    memberships = np.bincount(mapping)
    parents = {
        "count": len(memberships), "multi_child_count": int((memberships > 1).sum()),
        "leaf_to_parent": mapping.tolist(), "merges": merges,
    }
    print("HIERARCHY", json.dumps(parents), flush=True)
    report = {"train_chars": train_chars, "horizons": HORIZONS, "stride": STRIDE,
              "parent_selection_offset": CALIBRATION, "hierarchy": parents, "development": {}}
    for offset in DEVELOPMENT:
        short_dev, dev = split(offset)
        held_out = transition_counts(dev, STATES, OFFSETS)
        short_held_out = transition_counts(short_dev, STATES, OFFSETS, destinations=dev)
        result = metrics(train, short_train, held_out, short_held_out, mapping)
        result["multi_child_parent_coverage"] = float((memberships[mapping[dev]] > 1).mean())
        report["development"][offset] = result
        print("DEVELOPMENT", offset, json.dumps(result), flush=True)
    report["stage_gate"] = bool(
        parents["multi_child_count"] > 0 and all(
            np.all(np.asarray(row["fine_from_parent"]) - row["fine_from_leaf"] <= 0.01)
            and row["fine_from_leaf"][1] < row["fine_from_recent_only"][1]
            and row["parent_from_parent"][1] < row["parent_unconditional"][1]
            for row in report["development"].values()
        )
    )
    with gzip.open(out / "stage_model.pkl.gz", "wb") as stream:
        pickle.dump({"encoder": full, "parent": mapping, "counts": train,
                     "fine_duration": duration_counts(full_ids, STATES, STRIDE),
                     "parent_duration": duration_counts(mapping[full_ids], len(memberships), STRIDE)},
                    stream, protocol=pickle.HIGHEST_PROTOCOL)
    (out / "stage_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("STAGE_GATE", report["stage_gate"], flush=True)


if __name__ == "__main__":
    main()
