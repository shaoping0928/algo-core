"""Freeze a support gate for the same-leaf exit correction.

Development windows choose the gate and the shrinkage toward the leaf
distribution. A later window only scores that frozen choice. Origins below the
gate keep the summary prior, and their gain is zero in the all-origin mean.
No continuation is sampled.
"""

import gzip
import json
import pickle

from diagnose_action_correction import correct, first_exit, kernel_raw, nll
from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from stage_summary import AGE_CUTS

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
KERNEL = BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz"
HORIZONS = (16, 32, 64)
GATES = (64, 128, 256)
PRESET = (128, 1)
NEW = 257_000_000
GRID = 64 // 8


def age_code(age):
    return np.where(age < 0, 0, 1 + np.searchsorted(AGE_CUTS, age, side="right"))


def interval(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    parts = [part for part in np.array_split(values, 8) if len(part)]
    means = np.asarray([part.mean() for part in parts])
    samples = np.random.default_rng(0).choice(means, size=(1000, len(means)), replace=True).mean(axis=1)
    return {"n": int(len(values)), "mean": float(values.mean()),
            "low": float(np.quantile(samples, 0.025)), "high": float(np.quantile(samples, 0.975))}


def gated_gain(prior, action, marginal, support, marginal_support, strength, gate, target):
    if support < gate:
        return 0.0, False
    corrected, _ = correct(prior, action, marginal, support, marginal_support, strength)
    gain = nll(prior, target) - nll(corrected, target)
    return 0.0 if gain is None else gain, True


def collect(ids, embeddings, summarizer, readout, exact, fields, strength):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    marginals = {}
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
        for row in range(len(chunk)):
            leaf = int(summary.leaf[row, origin])
            action = int(chunk[row, end + 1])
            record = {
                "leaf": leaf, "action": action,
                "age": int(age_code(summary.age[row, origin])),
                "entry": int(summary.previous[row, origin]),
                "older": int(summary.older[row, origin]),
                "block": start + row,
                "horizons": {},
            }
            for horizon in HORIZONS:
                target = first_exit(summary.leaf[row], origin, horizon)
                if target is None:
                    continue
                destination, duration, event = target
                observed = int(readout.outcome(
                    np.asarray([destination]), np.asarray([duration]), np.asarray([event]), horizon)[0])
                prior = readout.probabilities(key[row:row + 1], horizon, fields=fields, strength=strength)[0]
                cached = marginals.get((leaf, horizon))
                if cached is None:
                    marginal_estimate = exact.predict(leaf, (), horizon)
                    cached = (kernel_raw(marginal_estimate, readout), int(marginal_estimate.episodes))
                    marginals[(leaf, horizon)] = cached
                marginal, marginal_support = cached
                estimate = exact.predict(leaf, (action,), horizon)
                conditional = kernel_raw(estimate, readout)
                support = int(estimate.episodes)
                options = {"full": gated_gain(
                    prior, conditional, marginal, support, marginal_support, strength, 1, observed)}
                for gate in GATES:
                    for multiplier in (1, 4):
                        options[f"gate{gate}_x{multiplier}"] = gated_gain(
                            prior, conditional, marginal, support, marginal_support,
                            strength * multiplier, gate, observed)
                record["horizons"][str(horizon)] = {"support": support, "options": options}
            rows.append(record)
    return rows


def pack(rows, option, horizon):
    gains, triggered = [], []
    for row in rows:
        item = row["horizons"].get(str(horizon))
        if item is None:
            continue
        gain, fired = item["options"][option]
        gains.append(gain)
        triggered.append(fired)
    gains = np.asarray(gains, dtype=float)
    triggered = np.asarray(triggered, dtype=bool)
    return {
        "origins": int(len(gains)),
        "trigger_rate": float(triggered.mean()) if len(triggered) else None,
        "triggered": interval(gains[triggered]) if triggered.any() else None,
        "all_origins": interval(gains),
    }


def option_score(windows, option):
    scores = []
    for window in windows.values():
        horizon_means = [window[str(horizon)][option]["all_origins"]["mean"] for horizon in HORIZONS]
        scores.append(float(np.mean(horizon_means)))
    return float(min(scores)), float(np.mean(scores))


def freeze(dev):
    """Choose on development windows only. Prefer the pre-specified gate on a near tie."""
    names = [f"gate{gate}_x{multiplier}" for gate in GATES for multiplier in (1, 4)]
    ranked = sorted(names, key=lambda name: option_score(dev, name), reverse=True)
    best = ranked[0]
    preset = f"gate{PRESET[0]}_x{PRESET[1]}"
    if option_score(dev, preset)[0] >= option_score(dev, best)[0] - 0.005:
        best = preset
    return best


def group_spread(rows, option, horizon):
    buckets = {}
    for row in rows:
        item = row["horizons"].get(str(horizon))
        if item is None:
            continue
        gain, _ = item["options"][option]
        buckets.setdefault(int(row["entry"]), []).append(gain)
    reported = [float(np.mean(values)) for values in buckets.values() if len(values) >= 20]
    if len(reported) < 2:
        return {"reported_bins": len(reported)}
    reported = np.asarray(reported)
    return {"reported_bins": int(len(reported)), "between_sd": float(reported.std()),
            "lowest": float(reported.min()), "highest": float(reported.max())}


def candidates(bundle, ids, embeddings, summarizer, readout, exact, fields, strength, option):
    gate = int(option.split("_")[0].removeprefix("gate"))
    multiplier = int(option.split("_x")[1])
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    totals = {str(horizon): {"pool": 0, "triggered": 0, "true_triggered": 0,
                             "decisions": 0, "distinct_decisions": 0, "mean_l1": []}
              for horizon in HORIZONS}
    for index in np.linspace(8, len(blocks) - 2, 32, dtype=int):
        block = blocks[index]
        summary = summarizer.summarize(embeddings[block][None])
        origin = int(np.searchsorted(summary.ends, 127, side="right") - 1)
        if origin < 0 or origin + GRID >= summary.leaf.shape[1]:
            continue
        end = int(summary.ends[origin])
        if end + 1 >= WIDTH:
            continue
        prefix = block[:end + 1].tolist()
        ctrl, slow = start_episode(bundle, prefix)
        actions, _, _ = ctrl.decide_distribution(prefix[-8:], slow, k=8)
        actions = list(map(int, actions))
        truth = int(block[end + 1])
        key = np.asarray(summary.keys(summarizer.n_leaves, summarizer.n_older)[:, origin])
        if key.ndim == 1:
            key = key[None]
        leaf = int(summary.leaf[0, origin])
        for horizon in HORIZONS:
            target = first_exit(summary.leaf[0], origin, horizon)
            if target is None:
                continue
            prior = readout.probabilities(key, horizon, fields=fields, strength=strength)[0]
            marginal_estimate = exact.predict(leaf, (), horizon)
            marginal = kernel_raw(marginal_estimate, readout)
            signatures, distances, triggered = [], [], 0
            true_triggered = False
            for action in actions:
                estimate = exact.predict(leaf, (int(action),), horizon)
                conditional = kernel_raw(estimate, readout)
                support = int(estimate.episodes)
                if support >= gate and conditional is not None:
                    corrected, _ = correct(
                        prior, conditional, marginal, support, int(marginal_estimate.episodes),
                        strength * multiplier)
                    triggered += 1
                    distances.append(float(np.abs(corrected - prior).sum()))
                    signatures.append(tuple(np.round(corrected, 5)))
                    true_triggered = true_triggered or action == truth
                else:
                    signatures.append(tuple(np.round(prior, 5)))
            slot = totals[str(horizon)]
            slot["pool"] += len(actions)
            slot["triggered"] += triggered
            slot["true_triggered"] += int(true_triggered)
            slot["decisions"] += 1
            slot["distinct_decisions"] += int(len(set(signatures)) > 1)
            if distances:
                slot["mean_l1"].append(float(np.mean(distances)))
    for slot in totals.values():
        values = slot.pop("mean_l1")
        slot["mean_l1"] = None if not values else float(np.mean(values))
    return totals


def summarize_window(rows):
    names = ["full", *(f"gate{gate}_x{multiplier}" for gate in GATES for multiplier in (1, 4))]
    return {str(horizon): {name: pack(rows, name, horizon) for name in names} for horizon in HORIZONS}


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    with gzip.open(KERNEL, "rb") as stream:
        exact = pickle.load(stream)["leaf"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    fields, strength = settings["leaf"]
    readout = readouts["leaf"]
    dev_rows = {}
    dev = {}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        dev_rows[offset] = collect(ids, embeddings, summarizer, readout, exact, fields, strength)
        dev[str(offset)] = summarize_window(dev_rows[offset])
        print("DEV", offset, flush=True)
    chosen = freeze(dev)
    scores = {name: option_score(dev, name) for name in
              (f"gate{gate}_x{multiplier}" for gate in GATES for multiplier in (1, 4))}
    print("SCORES", json.dumps({name: {"worst": worst, "mean": mean} for name, (worst, mean) in scores.items()}), flush=True)
    print("FROZEN", chosen, flush=True)
    ids = encode(bundle, read_slice(CORPUS, NEW, EVAL_CHARS))
    new_rows = collect(ids, embeddings, summarizer, readout, exact, fields, strength)
    new_summary = summarize_window(new_rows)
    report = {
        "preset": {"gate": PRESET[0], "shrinkage_multiplier": PRESET[1]},
        "frozen": chosen,
        "new_offset": NEW,
        "development": dev,
        "confirmation": {
            "horizons": {horizon: {
                "prior_gain": 0.0,
                "full": new_summary[horizon]["full"],
                "frozen": new_summary[horizon][chosen],
                "entry_spread": group_spread(new_rows, chosen, int(horizon)),
            } for horizon in new_summary},
            "candidates": candidates(
                bundle, ids, embeddings, summarizer, readout, exact, fields, strength, chosen),
        },
    }
    for offset, window_ids in ((offset, encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS)))
                               for offset in DEVELOPMENT):
        report["development"][str(offset)]["candidates"] = candidates(
            bundle, window_ids, embeddings, summarizer, readout, exact, fields, strength, chosen)
    path = OUT / "support_gate.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CONFIRM", json.dumps(report["confirmation"], indent=2), flush=True)
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
