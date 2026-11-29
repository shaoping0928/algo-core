"""Re-estimate one leaf-action transition on separate training blocks.

Each block fits its own exit counts. Held-out text keeps the summary prior fixed
and scores the true next character. Agreement is the sign of that character's
log-probability change. Entry, dwell and older history only group the held-out
errors. No continuation is sampled.
"""

import gzip
import json
import pickle

from diagnose_action_correction import CONFIRM, SEEN, correct, first_exit, kernel_raw, nll
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CHUNK_BLOCKS, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_stage_exit_shadow import outcomes
from stage_exit_kernel import StageExitKernel
from stage_summary import AGE_CUTS

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
KERNEL = BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz"
HORIZONS = (16, 32, 64)
TRAIN = 16_000_000
BLOCK = 4_000_000
GRID = 64 // 8
MIN_SUPPORT = 8


def age_code(age):
    return np.where(age < 0, 0, 1 + np.searchsorted(AGE_CUTS, age, side="right"))


def count_rows(keys, targets, n_out):
    keys = np.asarray(keys, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    order = np.argsort(keys, kind="mergesort")
    keys, targets = keys[order], targets[order]
    unique, start = np.unique(keys, return_index=True)
    stop = np.r_[start[1:], len(keys)]
    rows = {}
    for key, left, right in zip(unique.tolist(), start.tolist(), stop.tolist()):
        rows[key] = np.bincount(targets[left:right], minlength=n_out).astype(float)
    return rows


def raw_row(table, key):
    row = table.get(int(key))
    if row is None or row.sum() <= 0:
        return None, 0
    return row / row.sum(), float(row.sum())


def collect(ids, embeddings, summarizer):
    leaves, actions, ages, previous, older = [], [], [], [], []
    for start in range(0, len(ids) // WIDTH * WIDTH, WIDTH * CHUNK_BLOCKS):
        block = ids[start:start + WIDTH * CHUNK_BLOCKS]
        block = block[:len(block) // WIDTH * WIDTH].reshape(-1, WIDTH)
        summary = summarizer.summarize(embeddings[block])
        leaf = summary.leaf
        if leaf.shape[1] <= GRID:
            continue
        origin_ends = summary.ends[:leaf.shape[1] - GRID]
        if np.any(origin_ends + 1 >= WIDTH):
            raise RuntimeError("stage grid does not leave room for the next character")
        keep = leaf.shape[1] - GRID
        leaves.append(leaf)
        actions.append(block[:, origin_ends + 1])
        ages.append(summary.age[:, :keep])
        previous.append(summary.previous[:, :keep])
        older.append(summary.older[:, :keep])
        print("COLLECT", start, flush=True)
    return tuple(np.concatenate(part) for part in (leaves, actions, ages, previous, older))


def fit_kernel(leaves, actions, n_states, n_actions):
    source, episodes, destination, duration, kind = outcomes(leaves)
    prefix = actions.reshape(-1, 1)
    if len(prefix) != len(source):
        raise RuntimeError(f"actions {len(prefix)} do not match exits {len(source)}")
    kernel = StageExitKernel(n_states, n_actions, max_prefix=1, min_episodes=1, max_window=64)
    return kernel.fit(source, prefix, episodes, destination, duration, kind)


def fit_states(leaves, actions, ages, previous, older, readout, n_leaves, n_actions, n_older):
    source, _, destination, duration, kind = outcomes(leaves)
    action = actions.reshape(-1)
    age = age_code(ages.reshape(-1))
    entry = np.where(previous.reshape(-1) < 0, 0, previous.reshape(-1) + 1)
    history = np.where(older.reshape(-1) < 0, 0, older.reshape(-1) + 1)
    n_out = readout.unknown + 1
    n_age, n_entry = int(age.max()) + 1, n_leaves + 1
    tables = {}
    for horizon in HORIZONS:
        target = readout.outcome(destination, duration, kind, horizon)
        tables[horizon] = {
            "leaf_marginal": count_rows(source, target, n_out),
            "leaf_action": count_rows(source * n_actions + action, target, n_out),
            "age_marginal": count_rows(age * n_leaves + source, target, n_out),
            "age_action": count_rows((source * n_actions + action) * n_age + age, target, n_out),
            "entry_marginal": count_rows(entry * n_leaves + source, target, n_out),
            "entry_action": count_rows((source * n_actions + action) * n_entry + entry, target, n_out),
            "older_marginal": count_rows(history * n_leaves + source, target, n_out),
            "older_action": count_rows((source * n_actions + action) * (n_older + 1) + history, target, n_out),
            "n_age": n_age,
            "n_entry": n_entry,
        }
    return tables


def log_increment(action, marginal, target):
    if action is None or marginal is None or target >= len(action):
        return None
    return float(np.log(max(action[target], 1e-8)) - np.log(max(marginal[target], 1e-8)))


def sign_agreement(values):
    usable = [value for value in values if value is not None and abs(value) >= 0.02]
    if len(usable) < 2:
        return None
    signs = np.sign(usable)
    pairs = same = 0
    for left in range(len(signs)):
        for right in range(left + 1, len(signs)):
            pairs += 1
            same += int(signs[left] == signs[right])
    gaps = [abs(usable[i] - usable[j]) for i in range(len(usable)) for j in range(i + 1, len(usable))]
    return {"pairs": pairs, "agreement": same / pairs, "mean_gap": float(np.mean(gaps))}


def paired_gain(losses, baseline):
    delta = np.asarray(baseline, dtype=float) - np.asarray(losses, dtype=float)
    if not len(delta):
        return None
    samples = np.random.default_rng(0).choice(delta, size=(1000, len(delta)), replace=True).mean(axis=1)
    return {"n": int(len(delta)), "mean": float(delta.mean()),
            "low": float(np.quantile(samples, 0.025)), "high": float(np.quantile(samples, 0.975))}


def group_spread(gains, labels, minimum=20):
    buckets = {}
    for gain, label in zip(gains, labels):
        buckets.setdefault(int(label), []).append(gain)
    reported = {str(label): {"n": len(values), "mean": float(np.mean(values))}
                for label, values in buckets.items() if len(values) >= minimum}
    if len(reported) < 2:
        return {"bins": len(buckets), "reported": reported}
    means = np.asarray([item["mean"] for item in reported.values()])
    weights = np.asarray([item["n"] for item in reported.values()], dtype=float)
    center = np.average(means, weights=weights)
    spread = float(np.sqrt(np.average((means - center) ** 2, weights=weights)))
    return {"bins": len(buckets), "reported_bins": len(reported), "between_sd": spread,
            "lowest": float(means.min()), "highest": float(means.max()), "reported": reported}


def support_curve(gains, support):
    cuts = ((1, 8), (8, 32), (32, 128), (128, 10 ** 9))
    curve = []
    for low, high in cuts:
        chosen = [gain for gain, count in zip(gains, support) if low <= count < high]
        curve.append({"support": [low, high], "n": len(chosen),
                      "mean_gain": None if not chosen else float(np.mean(chosen))})
    return curve


def evaluate(ids, embeddings, summarizer, readout, fields, strength, kernels, pooled, states, n_actions):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    bundle_rows = []
    for start in range(0, len(blocks), 128):
        chunk = blocks[start:start + 128]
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
        leaf = summary.leaf[:, origin]
        truth = chunk[:, end + 1]
        age = age_code(summary.age[:, origin])
        entry = np.where(summary.previous[:, origin] < 0, 0, summary.previous[:, origin] + 1)
        history = np.where(summary.older[:, origin] < 0, 0, summary.older[:, origin] + 1)
        for row in range(len(chunk)):
            record = {"leaf": int(leaf[row]), "action": int(truth[row]), "age": int(age[row]),
                      "entry": int(entry[row]), "older": int(history[row]), "horizons": {}}
            for horizon in HORIZONS:
                target = first_exit(summary.leaf[row], origin, horizon)
                if target is None:
                    continue
                destination, duration, event = target
                observed = int(readout.outcome(
                    np.asarray([destination]), np.asarray([duration]), np.asarray([event]), horizon)[0])
                prior = readout.probabilities(key[row:row + 1], horizon, fields=fields, strength=strength)[0]
                increments, gains = [], []
                for kernel in kernels:
                    action_estimate = kernel.predict(record["leaf"], (record["action"],), horizon)
                    marginal_estimate = kernel.predict(record["leaf"], (), horizon)
                    action = kernel_raw(action_estimate, readout)
                    marginal = kernel_raw(marginal_estimate, readout)
                    support = int(action_estimate.episodes)
                    corrected, _ = correct(
                        prior, action, marginal, support, int(marginal_estimate.episodes), strength)
                    increments.append(log_increment(action, marginal, observed) if support >= MIN_SUPPORT else None)
                    gains.append(None if support < MIN_SUPPORT else nll(prior, observed) - nll(corrected, observed))
                pooled_action_estimate = pooled.predict(record["leaf"], (record["action"],), horizon)
                pooled_marginal_estimate = pooled.predict(record["leaf"], (), horizon)
                pooled_action = kernel_raw(pooled_action_estimate, readout)
                pooled_marginal = kernel_raw(pooled_marginal_estimate, readout)
                pooled_support = int(pooled_action_estimate.episodes)
                pooled_corrected, _ = correct(
                    prior, pooled_action, pooled_marginal, pooled_support,
                    int(pooled_marginal_estimate.episodes), strength)
                heavy, _ = correct(
                    prior, pooled_action, pooled_marginal, pooled_support,
                    int(pooled_marginal_estimate.episodes), strength * 4)
                state_nll = {}
                table = states[horizon]
                specs = (
                    ("leaf", record["leaf"], record["leaf"] * n_actions + record["action"],
                     "leaf_marginal", "leaf_action"),
                    ("age", int(age[row]) * summarizer.n_leaves + record["leaf"],
                     (record["leaf"] * n_actions + record["action"]) * table["n_age"] + int(age[row]),
                     "age_marginal", "age_action"),
                    ("entry", int(entry[row]) * summarizer.n_leaves + record["leaf"],
                     (record["leaf"] * n_actions + record["action"]) * table["n_entry"] + int(entry[row]),
                     "entry_marginal", "entry_action"),
                    ("older", int(history[row]) * summarizer.n_leaves + record["leaf"],
                     (record["leaf"] * n_actions + record["action"]) * (summarizer.n_older + 1) + int(history[row]),
                     "older_marginal", "older_action"),
                )
                for name, marginal_key, action_key, marginal_name, action_name in specs:
                    marginal, marginal_support = raw_row(table[marginal_name], marginal_key)
                    action, action_support = raw_row(table[action_name], action_key)
                    corrected, _ = correct(prior, action, marginal, action_support, marginal_support, strength)
                    state_nll[name] = nll(corrected, observed) if action is not None else nll(prior, observed)
                record["horizons"][str(horizon)] = {
                    "summary_nll": nll(prior, observed),
                    "block_increments": increments,
                    "block_gains": gains,
                    "pooled_gain": None if pooled_support <= 0 else nll(prior, observed) - nll(pooled_corrected, observed),
                    "heavy_gain": None if pooled_support <= 0 else nll(prior, observed) - nll(heavy, observed),
                    "pooled_support": pooled_support,
                    "state_nll": state_nll,
                    "stay": bool(observed == readout.stay),
                }
            bundle_rows.append(record)
    return bundle_rows


def mean(values):
    values = [value for value in values if value is not None]
    return None if not values else float(np.mean(values))


def summarize(rows, comparable):
    """`comparable` marks the 32 origins used by the previous correction report."""
    selected = [rows[index] for index in comparable if index < len(rows)]
    result = {"origins": len(rows), "comparable_origins": len(selected), "horizons": {}}
    for horizon in HORIZONS:
        items = [row["horizons"][str(horizon)] for row in selected if str(horizon) in row["horizons"]]
        present = [(row, row["horizons"][str(horizon)]) for row in rows if str(horizon) in row["horizons"]]
        all_items = [item for _, item in present]
        agreements = [sign_agreement(item["block_increments"]) for item in items]
        agreements = [item for item in agreements if item is not None]
        block_gains = []
        width = len(items[0]["block_gains"]) if items else 0
        for block in range(width):
            gains = [item["block_gains"][block] for item in items if item["block_gains"][block] is not None]
            block_gains.append({"supported": len(gains), "mean_gain": mean(gains)})
        pooled = [item["pooled_gain"] for item in items if item["pooled_gain"] is not None]
        heavy = [item["heavy_gain"] for item in items if item["heavy_gain"] is not None]
        summary = [item["summary_nll"] for item in items]
        state = {
            name: mean(item["summary_nll"] - item["state_nll"][name] for item in all_items)
            for name in ("leaf", "age", "entry", "older")
        }
        result["horizons"][str(horizon)] = {
            "summary_nll": mean(summary),
            "block_sign_agreement": None if not agreements else float(np.mean([item["agreement"] for item in agreements])),
            "block_mean_gap": None if not agreements else float(np.mean([item["mean_gap"] for item in agreements])),
            "origins_with_two_blocks": len(agreements),
            "block_gains": block_gains,
            "pooled_gain": paired_gain(
                [item["summary_nll"] - item["pooled_gain"] for item in items if item["pooled_gain"] is not None],
                [item["summary_nll"] for item in items if item["pooled_gain"] is not None]),
            "heavy_smooth_gain": paired_gain(
                [item["summary_nll"] - item["heavy_gain"] for item in items if item["heavy_gain"] is not None],
                [item["summary_nll"] for item in items if item["heavy_gain"] is not None]),
            "support_curve": support_curve(
                [item["pooled_gain"] for item in all_items if item["pooled_gain"] is not None],
                [item["pooled_support"] for item in all_items if item["pooled_gain"] is not None]),
            "state_gain_all_origins": state,
            "groups": {
                name: group_spread(
                    [item["pooled_gain"] for row, item in present if item["pooled_gain"] is not None],
                    [row[name] for row, item in present if item["pooled_gain"] is not None])
                for name in ("age", "entry", "older")
            },
        }
    return result


def comparable_indexes(n_blocks):
    return [int(index) for index in np.linspace(8, n_blocks - 2, 32)]


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    with gzip.open(KERNEL, "rb") as stream:
        pooled = pickle.load(stream)["leaf"]
    if summarizer.n_leaves != pooled.n_states:
        raise RuntimeError("summary leaves and the exit kernel use different state ids")
    embeddings = bundle.stage_model.feature_map.embeddings_
    fields, strength = settings["leaf"]
    readout = readouts["leaf"]
    print("ENCODE", flush=True)
    train = encode(bundle, read_slice(CORPUS, 0, TRAIN))
    train = train[:len(train) // WIDTH * WIDTH]
    kernels = []
    pieces = []
    for offset in range(0, TRAIN, BLOCK):
        arrays = collect(train[offset:offset + BLOCK], embeddings, summarizer)
        kernels.append(fit_kernel(arrays[0], arrays[1], pooled.n_states, pooled.n_actions))
        pieces.append(arrays)
        print("FIT", offset, flush=True)
    leaves, actions, ages, previous, older = (np.concatenate(part) for part in zip(*pieces))
    print("STATE TABLES", flush=True)
    states = fit_states(leaves, actions, ages, previous, older, readout, summarizer.n_leaves,
                        pooled.n_actions, summarizer.n_older)
    report = {"train_blocks": list(range(0, TRAIN, BLOCK)), "confirmation_offset": CONFIRM,
              "min_support": MIN_SUPPORT, "windows": {}}
    for offset in (*SEEN, CONFIRM):
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = evaluate(ids, embeddings, summarizer, readout, fields, strength, kernels, pooled, states,
                        pooled.n_actions)
        report["windows"][str(offset)] = summarize(rows, comparable_indexes(len(ids) // WIDTH))
        print("DEV", offset, json.dumps(report["windows"][str(offset)]), flush=True)
    path = OUT / "transition_stability.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
