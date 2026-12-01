"""Compare point and interval future observation targets at matched horizons."""

import argparse
import gzip
import json
import pickle

from eval_future_observation_training import (
    CHECKPOINT, OUT, ROOT, SOURCE, TRAIN_OFFSET, StructuralSubstrateBundle,
    emit, encode, frozen_features, np, run_fit,
)
from learnable_ssm_policy import future_observation_targets


DESTINATION = OUT.with_name("future_observation_targets_4m")
LOWER_DESTINATION = OUT.with_name("future_observation_target_weights_4m")
LENGTH = 4_000_000
WEIGHT = 2.0
HORIZONS = (16, 32)
ARMS = {"probe": ((16, 32), False), "point": ((16, 32), True), "window": ((1, 17), True)}


def normalization(tokens, features, spans):
    """Use only training blocks to put the different targets on comparable scales."""
    blocks = tokens.reshape(-1, 256)
    sample = blocks[np.linspace(0, len(blocks) - 1, 128, dtype=int)]
    targets = future_observation_targets(features, sample, 0, sample.shape[1] - max(HORIZONS), spans)
    return targets.mean(axis=0), targets.std(axis=0).clip(1e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lower-weights", action="store_true", help="compare weights 0.5, 1 and 2 on interval targets")
    args = parser.parse_args()
    destination = LOWER_DESTINATION if args.lower_weights else DESTINATION
    report = {"source": str(SOURCE), "train_offset": TRAIN_OFFSET, "train_length": LENGTH,
              "weight": WEIGHT, "arms": {}}
    arms = [(name, starts, update_state, WEIGHT) for name, (starts, update_state) in ARMS.items()]
    if args.lower_weights:
        original = json.loads((DESTINATION / "summary.json").read_text(encoding="utf-8"))
        if any(original[key] != report[key] for key in ("source", "train_offset", "train_length", "weight")):
            raise RuntimeError("previous trial used a different source, data or weight")
        for name in ("probe", "window"):
            source_checkpoint = DESTINATION / f"{name}.pkl.gz"
            if not source_checkpoint.is_file():
                raise FileNotFoundError(source_checkpoint)
            report["arms"][name] = {**original["arms"][name], "checkpoint": str(source_checkpoint)}
        starts, update_state = ARMS["window"]
        arms = [("window_w1", starts, update_state, 1.0), ("window_w05", starts, update_state, 0.5)]

    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    train = encode(ROOT.parent / "data/wiki_zhihu/corpus.txt", bundle, TRAIN_OFFSET, LENGTH)
    chunks = bundle.chunk_memory.match_stream_chunks(train)
    with gzip.open(SOURCE, "rb") as file:
        features = frozen_features(pickle.load(file).E_)
    destination.mkdir(parents=True, exist_ok=True)
    for name, starts, update_state, weight in arms:
        spans = tuple(zip(starts, HORIZONS))
        center, scale = normalization(train, features, spans)
        model, fit = run_fit(SOURCE, train, chunks, features, update_state, False, weight,
                             horizons=HORIZONS, span_starts=starts, target_normalization=(center, scale))
        with gzip.open(destination / f"{name}.pkl.gz", "wb", compresslevel=1) as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        report["arms"][name] = {"train": fit, "spans": spans, "update_state": update_state, "weight": weight,
                                "target_scale_mean": scale.reshape(len(HORIZONS), -1).mean(axis=1).tolist()}
        emit("FIT", {"arm": name, **report["arms"][name]})
    (destination / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
