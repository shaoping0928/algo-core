"""Shadow how much state each readout gives the same controller candidates.

Rewards start after the candidate prefix and always cover the next 32
characters. A missing suffix is recorded separately. Scores stay in nats.
One candidate replaces another only when their return difference exceeds the
uncertainty of that difference. Development text supervises only the path that
was actually observed. No continuation is sampled.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import start_episode
from diagnose_sibling_value import readout_tables
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CHUNK_BLOCKS, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_sibling_first_action import suffix_feedback
from multiscale_stage_model import stage_descriptors

OUT = BASE / "multiscale_stage_16m/sibling_value"
TRAIN = 16_000_000
SUFFIX = 32
ORIGINS = 32
MIN_COUNT = 8


class _Stat:
    __slots__ = ("n", "sum", "sq")

    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sq = 0.0

    def add(self, value):
        self.n += 1
        self.sum += float(value)
        self.sq += float(value) * float(value)

    def read(self):
        if self.n < MIN_COUNT:
            return None
        mean = self.sum / self.n
        variance = max(0.0, self.sq / self.n - mean * mean)
        return mean, variance ** 0.5, self.n


def _bigram(tokens, start, tables):
    pair, totals, marginal = tables
    stop = start + SUFFIX
    if stop >= len(tokens):
        return None
    prev, nxt = tokens[start - 1:stop - 1], tokens[start:stop]
    valid = nxt > 0
    if int(valid.sum()) != SUFFIX:
        return None
    score = np.log((pair[prev, nxt] + 16.0 * marginal[nxt]) / (totals[prev] + 16.0))
    return float(score.mean())


def fit_tables(ids, embeddings, encoder, tables):
    leaf_action, leaf_only, arrived = {}, {}, {}
    observed = {1: 0, 2: 0, 3: 0}
    missing = {1: 0, 2: 0, 3: 0}
    blocks = ids.reshape(-1, WIDTH)
    pair, totals, marginal = tables
    for start in range(0, len(blocks), 128):
        chunk = blocks[start:start + 128]
        ends, _, features = stage_descriptors(embeddings[chunk], stride=8)
        leaves = encoder.encode(features)
        for length in (1, 2, 3):
            room = np.flatnonzero(ends + 1 + length + SUFFIX < WIDTH)
            if not len(room):
                continue
            origin = ends[room]
            begin = origin + 1 + length
            prev = chunk[:, begin[:, None] - 1 + np.arange(SUFFIX)]
            nxt = chunk[:, begin[:, None] + np.arange(SUFFIX)]
            reward = np.log((pair[prev, nxt] + 16.0 * marginal[nxt]) / (totals[prev] + 16.0)).mean(axis=-1)
            finite = np.isfinite(reward) & (nxt > 0).all(axis=-1)
            observed[length] += int(finite.sum())
            missing[length] += int((~finite).sum())
            action = chunk[:, origin + length]
            leaf = leaves[:, room]
            if length != 1:
                for block_index, time in zip(*np.nonzero(finite)):
                    key = (int(leaf[block_index, time]), int(action[block_index, time]))
                    leaf_action.setdefault((length, key), _Stat()).add(reward[block_index, time])
                continue
            window = origin[:, None] + np.arange(-30, 2)
            moved_obs = embeddings[chunk[:, window]]
            moved = encoder.encode(stage_descriptors(
                moved_obs.reshape(-1, 32, moved_obs.shape[-1]), stride=8)[2]).reshape(len(chunk), len(origin))
            for block_index, time in zip(*np.nonzero(finite)):
                source = int(leaf[block_index, time])
                value = float(reward[block_index, time])
                leaf_action.setdefault((1, (source, int(action[block_index, time]))), _Stat()).add(value)
                leaf_only.setdefault(source, _Stat()).add(value)
                arrived.setdefault(int(moved[block_index, time]), _Stat()).add(value)
    return leaf_action, leaf_only, arrived, {
        "observed": {str(key): int(value) for key, value in observed.items()},
        "missing": {str(key): int(value) for key, value in missing.items()},
    }


def _leaf_at(history, embeddings, encoder):
    window = np.asarray(history[-32:], dtype=np.int64)
    _, _, features = stage_descriptors(embeddings[window][None], stride=8)
    return int(encoder.encode(features)[0, 0])


def _arrived_leaf(history, action, embeddings, encoder):
    window = np.asarray(list(history[-31:]) + [int(action)], dtype=np.int64)
    _, _, features = stage_descriptors(embeddings[window][None], stride=8)
    return int(encoder.encode(features)[0, 0])


def _pair_separates(left, right):
    if left is None or right is None:
        return False
    difference = left[0] - right[0]
    error = (left[1] ** 2 / left[2] + right[1] ** 2 / right[2]) ** 0.5
    return abs(difference) > 1.96 * error


def audit(bundle, ids, embeddings, encoder, tables, learned, parent):
    leaf_action, leaf_only, arrived = learned
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    history_gain = []
    for index in np.linspace(8, len(blocks) - 2, ORIGINS, dtype=int):
        block = blocks[index]
        history = block[:128].tolist()
        ctrl, slow = start_episode(bundle, history)
        actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
        actions = list(map(int, actions))
        leaf = _leaf_at(history, embeddings, encoder)
        realized = _bigram(block, 129, tables)
        truth = int(block[128])
        local_top = actions[int(np.argmax(probs))]
        local_direct = leaf_action.get((1, (leaf, local_top)), _Stat()).read()
        local_moved = arrived.get(_arrived_leaf(history, local_top, embeddings, encoder), _Stat()).read()
        scored = []
        for action in actions:
            direct = leaf_action.get((1, (leaf, action)), _Stat()).read()
            moved = arrived.get(_arrived_leaf(history, action, embeddings, encoder), _Stat()).read()
            scored.append({"action": action, "leaf_action": direct, "after_move": moved})

        def chosen(field, baseline):
            best = None
            for item in scored:
                if item["action"] == local_top or not _pair_separates(item[field], baseline):
                    continue
                if item[field][0] <= baseline[0]:
                    continue
                if best is None or item[field][0] > best[field][0]:
                    best = item
            return local_top if best is None else best["action"]

        full = suffix_feedback(bundle.stateful_policy, block[:129], block[129:161])
        if full is not None:
            history_gain.append(float(full[0] - full[1]))
        truth_item = next((item for item in scored if item["action"] == truth), None)
        rows.append({
            "leaf": leaf,
            "parent": int(parent[leaf]),
            "truth_in_pool": truth in actions,
            "realized": realized,
            "local_top": local_top,
            "leaf_choice": chosen("leaf_action", local_direct),
            "move_choice": chosen("after_move", local_moved),
            "truth_leaf_error": None if truth_item is None or truth_item["leaf_action"] is None or realized is None
            else truth_item["leaf_action"][0] - realized,
            "truth_move_error": None if truth_item is None or truth_item["after_move"] is None or realized is None
            else truth_item["after_move"][0] - realized,
            "supported": sum(item["leaf_action"] is not None for item in scored),
            "supported_move": sum(item["after_move"] is not None for item in scored),
            "candidates": len(scored),
        })
    return rows, history_gain


def _error(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return None if not values else {"n": len(values), "mean": float(np.mean(values)),
                                    "absolute": float(np.mean(np.abs(values)))}


def summarize(rows, history_gain, parent):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["parent"], []).append(row["realized"])
    multi = {str(key): values for key, values in grouped.items() if len(values) > 1}
    return {
        "decisions": len(rows),
        "truth_in_pool": sum(row["truth_in_pool"] for row in rows),
        "mean_supported_leaf": float(np.mean([row["supported"] / row["candidates"] for row in rows])),
        "mean_supported_after_move": float(np.mean([row["supported_move"] / row["candidates"] for row in rows])),
        "leaf_rank_changes": sum(row["leaf_choice"] != row["local_top"] for row in rows),
        "move_rank_changes": sum(row["move_choice"] != row["local_top"] for row in rows),
        "readouts_disagree": sum(row["leaf_choice"] != row["move_choice"] for row in rows),
        "leaf_calibration": _error(rows, "truth_leaf_error"),
        "move_calibration": _error(rows, "truth_move_error"),
        "full_history_logprob_gain": None if not history_gain else {
            "n": len(history_gain), "mean": float(np.mean(history_gain)),
        },
        "parents_observed": len(grouped),
    }


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(BASE / "multiscale_stage_16m/stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    raw = encode(bundle, read_slice(CORPUS, 0, TRAIN))
    raw = raw[:len(raw) // WIDTH * WIDTH]
    tables = readout_tables(raw[:1_000_000], bundle.vocab_size)
    print("FIT", flush=True)
    learned = fit_tables(raw, embeddings, stage["encoder"], tables)
    stats = learned[-1]
    print("FIT_STATS", json.dumps(stats), flush=True)
    report = {"train_chars": TRAIN, "fit": stats, "development": {},
              "paired_rollout": "withheld_until_rank_signal_replicates"}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows, gain = audit(bundle, ids, embeddings, stage["encoder"], tables, learned[:3], stage["parent"])
        report["development"][str(offset)] = summarize(rows, gain, stage["parent"])
        print("DEV", offset, json.dumps(report["development"][str(offset)]), flush=True)
    path = OUT / "readout_interface.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
