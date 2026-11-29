"""Diagnose which sibling definition lets a long-range value change short-range choice.

Training and retention stay inside the first 16M characters. The two development
windows are reported after the field is frozen and are not used to choose a variant.
"""

import argparse
import gzip
import json
import pickle
from pathlib import Path

from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, STRIDE, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice, summaries,
)
from sibling_value import SiblingValueField

STAGE = BASE / "multiscale_stage_16m"
OUT = STAGE / "sibling_value"
READOUT = 1_000_000
TRAIN = (1_000_000, 6_000_000)
HELD = (6_000_000, 11_000_000)
DECIDE = (11_000_000, 16_000_000)
HORIZONS = (1, 4)
LIMIT = 48


class _Bin:
    def __init__(self, dim, limit, rng):
        self.features = np.empty((limit, dim), dtype=np.float32)
        self.outcomes = np.empty(limit, dtype=np.float32)
        self.seen = self.kept = 0
        self.limit = limit
        self.rng = rng

    def add(self, feature, outcome):
        self.seen += 1
        if self.kept < self.limit:
            slot = self.kept
            self.kept += 1
        else:
            slot = int(self.rng.integers(self.seen))
            if slot >= self.limit:
                return
        self.features[slot] = feature
        self.outcomes[slot] = outcome


def readout_tables(ids, vocab):
    flat = ids[:-1].astype(np.int64) * vocab + ids[1:]
    counts = np.bincount(flat, minlength=vocab * vocab).reshape(vocab, vocab)
    marginal = (counts.sum(axis=0) + 1.0) / (len(flat) + vocab)
    return counts, counts.sum(axis=1), marginal


def _block_windows(blocks, embeddings, tables):
    """Descriptors and per-window local reward for a contiguous row of blocks."""
    pair, totals, marginal = tables
    ends, _, descriptors = summaries(blocks.ravel(), embeddings)
    prev, nxt = blocks[:, :-1], blocks[:, 1:]
    feedback = np.log((pair[prev, nxt] + 16.0 * marginal[nxt]) / (totals[prev] + 16.0))
    cumulative = np.pad(np.cumsum(feedback, axis=1), ((0, 0), (1, 0)))
    start = np.maximum(ends - 31, 0)
    reward = (cumulative[:, ends] - cumulative[:, start]) / np.maximum(ends - start, 1)
    return ends, descriptors, reward, cumulative


def collect(ids, embeddings, encoder, tables, horizon, rng, outcome="mean", *, window="overlap"):
    """Reservoir of arrivals. Outcome is the later reward, as a mean or a bottleneck."""
    ids = ids[:len(ids) // WIDTH * WIDTH]
    blocks = ids.reshape(-1, WIDTH)
    dim = encoder.centers.shape[1]
    bins = {}
    leaf_sum = np.zeros((encoder.centers.shape[0], dim), dtype=np.float64)
    leaf_count = np.zeros(encoder.centers.shape[0], dtype=np.int64)
    hops = horizon
    for start in range(0, len(blocks), 512):
        ends, descriptors, reward, cumulative = _block_windows(blocks[start:start + 512], embeddings, tables)
        leaves = encoder.encode(descriptors)
        last = max(leaves.shape[1] - 2 * hops, 0)
        later = None
        if window == "post_endpoint":
            if outcome != "mean":
                raise ValueError("the post-endpoint audit measures mean log probability")
            arrivals = ends[hops:hops + last]
            stops = ends[2 * hops:2 * hops + last]
            later = (cumulative[:, stops] - cumulative[:, arrivals]) / (stops - arrivals)
        for block in range(leaves.shape[0]):
            leaf = leaves[block]
            feat = descriptors[block]
            for index, state in enumerate(leaf):
                leaf_sum[state] += feat[index]
                leaf_count[state] += 1
            for index in range(last):
                key = (int(leaf[index]), int(leaf[index + hops]))
                slot = bins.get(key)
                if slot is None:
                    slot = bins[key] = _Bin(dim, LIMIT, rng)
                if later is None:
                    future = reward[block, index + hops:index + 2 * hops]
                    value = future.min() if outcome == "min" else future.mean()
                else:
                    value = later[block, index]
                slot.add(feat[index + hops], value)
    centroid = leaf_sum / np.maximum(leaf_count[:, None], 1)
    return bins, centroid, leaf_count


def records(bins, centroid, min_count, delta):
    grouped = {}
    for (source, dest), slot in bins.items():
        if slot.seen < min_count:
            continue
        features = slot.features[:slot.kept].astype(float)
        if delta:
            features = features - centroid[source]
        grouped.setdefault(source, []).append({
            "parent": source, "child": dest, "features": features,
            "outcomes": slot.outcomes[:slot.kept].astype(float), "count": slot.seen,
        })
    return grouped


def decisions_from(reference, outcomes, min_count):
    """One choice per source: local score is visit count, outcome is the other slice."""
    rows = []
    for source, children in reference.items():
        usable = [row for row in children if row["child"] in outcomes.get(source, {})]
        if len(usable) < 2:
            continue
        rows.append({
            "parent": source,
            "features": np.vstack([row["features"].mean(axis=0) for row in usable]),
            "local": np.log([row["count"] for row in usable]),
            "outcomes": np.asarray([
                outcomes[source][row["child"]]["outcomes"].mean() for row in usable
            ], dtype=float),
        })
    return rows


def index_children(grouped):
    return {source: {row["child"]: row for row in rows} for source, rows in grouped.items()}


def precheck(train, held, min_count):
    separated = signed = nonzero = 0
    multi = 0
    for source, rows in held.items():
        if len(rows) < 2 or source not in train:
            continue
        multi += 1
        means = [row["outcomes"].mean() for row in rows]
        order = np.argsort(means)
        low, high = order[:len(order) // 2], order[len(order) // 2:]
        if not len(low) or not len(high):
            continue
        low_y = np.concatenate([rows[i]["outcomes"] for i in low])
        high_y = np.concatenate([rows[i]["outcomes"] for i in high])
        gap = float(high_y.mean() - low_y.mean())
        var = (low_y.var(ddof=1) * (len(low_y) - 1) + high_y.var(ddof=1) * (len(high_y) - 1))
        var /= max(len(low_y) + len(high_y) - 2, 1)
        error = np.sqrt(max(var, 0.0) * (1 / len(low_y) + 1 / len(high_y)))
        if gap > error:
            separated += 1
        train_rows = {row["child"]: row for row in train[source]}
        if any(row["child"] not in train_rows for row in (rows[i] for i in list(low) + list(high))):
            continue
        train_gap = np.mean([train_rows[rows[i]["child"]]["outcomes"].mean() for i in high])
        train_gap -= np.mean([train_rows[rows[i]["child"]]["outcomes"].mean() for i in low])
        if train_gap > 0:
            signed += 1
        direction = np.vstack([train_rows[rows[i]["child"]]["features"].mean(axis=0) for i in high]).mean(axis=0)
        direction -= np.vstack([train_rows[rows[i]["child"]]["features"].mean(axis=0) for i in low]).mean(axis=0)
        if np.linalg.norm(direction) > 1e-6:
            nonzero += 1
    return {"sources_with_two_children": multi, "separated": separated,
            "train_sign_agrees": signed, "nonzero_direction": nonzero}


def audit(field, reference, outcomes):
    changed = total = 0
    deltas = []
    for decision in decisions_from(reference, outcomes, 0):
        if not field.allows(decision["parent"]):
            continue
        total += 1
        _, info = field.apply(decision["parent"], decision["local"], decision["features"])
        if info["active"]:
            changed += 1
            deltas.append(float(decision["outcomes"][info["rewritten_choice"]]
                                - decision["outcomes"][info["local_choice"]]))
    return {"eligible_sources": total, "ranking_changes": changed,
            "mean_outcome_delta": float(np.mean(deltas)) if deltas else 0.0,
            "positive_changes": int(sum(delta > 0 for delta in deltas))}


def fit_window(raw, embeddings, encoder, tables, window, *, min_count=32):
    groups = []
    for first, last in (TRAIN, HELD, DECIDE):
        bins, centroid, _ = collect(raw[first:last], embeddings, encoder, tables, 4,
                                    np.random.default_rng(first), window=window)
        groups.append(records(bins, centroid, min_count, False))
    train, held, decide = groups
    field = SiblingValueField(min_count=min_count).fit(
        [row for rows in train.values() for row in rows],
        [row for rows in held.values() for row in rows],
        decisions_from(train, index_children(decide), min_count),
    )
    return field, train, held, decide


def compare_windows(raw, embeddings, encoder, tables, dev_ids):
    result = {}
    for window in ("overlap", "post_endpoint"):
        field, train, held, decide = fit_window(raw, embeddings, encoder, tables, window)
        development = {}
        for offset, ids in dev_ids.items():
            bins, centroid, _ = collect(ids, embeddings, encoder, tables, 4, np.random.default_rng(offset),
                                        window=window)
            development[str(offset)] = audit(field, train, index_children(records(bins, centroid, 32, False)))
        result[window] = {"retained_sources": len(field._parents), "precheck": precheck(train, held, 32),
                          "retention": audit(field, train, index_children(decide)), "development": development}
        print("WINDOW", window, json.dumps(result[window]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-post-endpoint", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    embeddings = bundle.stage_model.feature_map.embeddings_
    with gzip.open(STAGE / "stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    encoder = stage["encoder"]
    print("ENCODE", flush=True)
    raw = encode(bundle, read_slice(CORPUS, 0, DECIDE[1]))
    raw = raw[:len(raw) // WIDTH * WIDTH]
    tables = readout_tables(raw[:READOUT], bundle.vocab_size)
    rng = np.random.default_rng(0)
    report = {"horizons": {}}
    dev_ids = {offset: encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS)) for offset in DEVELOPMENT}
    dev_ids = {key: value[:len(value) // WIDTH * WIDTH] for key, value in dev_ids.items()}
    if args.compare_post_endpoint:
        comparison = compare_windows(raw, embeddings, encoder, tables, dev_ids)
        path = OUT / "post_endpoint_report.json"
        path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print("WROTE", path, flush=True)
        return
    for horizon in HORIZONS:
        print("COLLECT", horizon, flush=True)
        train_bins, centroid, _ = collect(raw[TRAIN[0]:TRAIN[1]], embeddings, encoder, tables, horizon, rng)
        held_bins, _, _ = collect(raw[HELD[0]:HELD[1]], embeddings, encoder, tables, horizon, rng)
        decide_bins, _, _ = collect(raw[DECIDE[0]:DECIDE[1]], embeddings, encoder, tables, horizon, rng)
        dev_bins = {
            offset: collect(ids, embeddings, encoder, tables, horizon, rng)[0]
            for offset, ids in dev_ids.items()
        }
        horizon_report = {}
        for delta in (False, True):
            for min_count in (8, 32):
                name = f"{'delta' if delta else 'arrival'}_min{min_count}"
                train = records(train_bins, centroid, min_count, delta)
                held = records(held_bins, centroid, min_count, delta)
                decide = records(decide_bins, centroid, min_count, delta)
                diagnosis = precheck(train, held, min_count)
                field = SiblingValueField(min_count=min_count).fit(
                    [row for rows in train.values() for row in rows],
                    [row for rows in held.values() for row in rows],
                    decisions_from(train, index_children(decide), min_count),
                )
                frozen = {
                    "retained_parents": len(field._parents),
                    "precheck": diagnosis,
                    "retention_slice": audit(field, train, index_children(decide)),
                    "development": {
                        str(offset): audit(field, train, index_children(records(bins, centroid, min_count, delta)))
                        for offset, bins in dev_bins.items()
                    },
                }
                horizon_report[name] = frozen
                print("VARIANT", horizon, name, json.dumps(frozen), flush=True)
        report["horizons"][str(horizon * 8)] = horizon_report
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", OUT / "report.json", flush=True)


if __name__ == "__main__":
    main()
