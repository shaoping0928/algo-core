"""Measure what the paired future-observation checkpoints retained in their state."""

import argparse
import gzip
import json
import pickle
from pathlib import Path

from diagnose_stage_baselines import CORPUS, SUMMARY, WIDTH, block_interval, encode, read_slice
from diagnose_stage_residual import checkpoints, design, log_loss, projection
from eval_future_observation_training import CHECKPOINT, OUT, StructuralSubstrateBundle, np, readout_states
from eval_multiscale_stage_16m import HORIZONS as STAGE_MODEL_HORIZONS
from learnable_ssm_policy import future_observation_targets


PILOT = OUT.with_name("future_observation_lm_w2")
STAGE_MODEL = SUMMARY.parent.parent / "stage_model.pkl.gz"
OFFSETS = {"fit": 251_000_000, "dev_1": 254_000_000, "dev_2": 255_500_000}
COUNT = 262_144
BLOCKS = 128
BATCH = 32
SHORT = 32
HORIZONS = (16, 32)
DIMENSION, PENALTY, STEPS = 8, 0.01, 16


def load_pickle(path):
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def chunk_inputs(rows, memory):
    chunks = np.zeros_like(rows)
    for row, target in zip(rows.tolist(), chunks):
        for i in range(len(row)):
            raw = memory.committed_chunk_id(row[max(0, i - 5):i + 1])
            target[i] = raw - memory.vocab_size + 1 if raw else 0
    return chunks


def split_inputs(bundle, offset, embeddings, summary):
    ids = encode(bundle, read_slice(CORPUS, offset, COUNT)).reshape(-1, WIDTH)
    chosen = np.linspace(1, len(ids) - 2, BLOCKS, dtype=int)
    blocks = ids[chosen]
    stages = summary.summarize(embeddings[blocks])
    steps = {h: h // summary.stride for h in HORIZONS}
    if any(h % summary.stride for h in HORIZONS):
        raise ValueError("forecast horizons must align with the stage grid")
    points = np.flatnonzero((stages.ends + 1 >= summary.history_size)
                            & (stages.ends + max(HORIZONS) < WIDTH))
    ends = stages.ends[points]
    recent = blocks[:, ends[:, None] - np.arange(SHORT - 1, -1, -1)].reshape(-1, SHORT)
    full = blocks[:, :int(ends[-1]) + 1]
    targets = {}
    for h, step in steps.items():
        future = stages.leaf[:, points[:, None] + np.arange(1, step + 1)]
        changed = future != stages.leaf[:, points, None]
        first = np.take_along_axis(future, changed.argmax(axis=-1, keepdims=True), axis=-1)[..., 0]
        targets[("fixed", h)] = future[..., -1].ravel()
        targets[("exit", h)] = np.where(changed.any(axis=-1), first, summary.n_leaves).ravel()
    return {
        "full": (full, chunk_inputs(full, bundle.chunk_memory), ends),
        "short": (recent, chunk_inputs(recent, bundle.chunk_memory), np.array([SHORT - 1])),
        "observations": blocks,
        "target": targets,
        "next": blocks[:, ends + 1].ravel(),
        "key": stages.keys(summary.n_leaves, summary.n_older)[:, points].reshape(-1, 4),
        "block": np.repeat(chosen, len(points)),
    }


def collect_states(model, inputs, memory, *, check=False):
    tokens, chunks, ends = inputs
    batches = []
    for low in range(0, len(tokens), BATCH):
        part = slice(low, low + BATCH)
        states = readout_states(model, tokens[part], chunks[part])[:, ends]
        batches.append(states.reshape(-1, model.hidden_dim).copy())
        if check and low == 0:
            model.reset_state()
            index = 0
            for t, (token, local_chunk) in enumerate(zip(tokens[0], chunks[0])):
                unit = int(local_chunk) + memory.vocab_size - 1 if local_chunk else 0
                model.observe(int(token), chunk_id=unit)
                if t == ends[index]:
                    np.testing.assert_allclose(states[0, index], model._effective_readout_vec(model.state, self_mode=False),
                                               atol=2e-5, rtol=0)
                    index += 1
    return np.concatenate(batches)


def next_loss(model, states, ids):
    valid = ids > 0
    rows = states[valid]
    target = ids[valid]
    losses = []
    for low in range(0, len(rows), 256):
        part = slice(low, low + 256)
        logits = rows[part] @ model.W_out_ + model.b_out_
        logits[:, 0] = -np.inf
        losses.append(log_loss(logits, target[part]))
    return np.concatenate(losses)


def fit_logits(inputs, priors, targets):
    states = {split: design(rows, DIMENSION) for split, rows in inputs.items()}
    fit = checkpoints(states["fit"], priors["fit"], targets["fit"], PENALTY)
    coef = next(weight for step, weight in fit if step == STEPS)
    return {split: log_loss(priors[split] + rows @ coef, targets[split])
            for split, rows in states.items() if split != "fit"}


def compare(losses, blocks, reference="probe", trial="state"):
    probe, joint = losses[reference], losses[trial]
    probe_history = probe["short"] - probe["full"]
    joint_history = joint["short"] - joint["full"]
    return {name: block_interval(values, blocks) for name, values in {
        "probe_full": probe["full"], "probe_short": probe["short"],
        "joint_full": joint["full"], "joint_short": joint["short"],
        "joint_gain_full": probe["full"] - joint["full"],
        "joint_gain_short": probe["short"] - joint["short"],
        "probe_history_gain": probe_history, "joint_history_gain": joint_history,
        "joint_minus_probe_history_gain": joint_history - probe_history,
    }.items()}


def comparisons(losses, blocks, pairs, prior=None):
    result = {}
    for reference, trial in pairs:
        row = compare(losses, blocks, reference, trial)
        if prior is not None:
            row.update({
                "prior_nll": block_interval(prior, blocks),
                "probe_full_gain_over_prior": block_interval(prior - losses[reference]["full"], blocks),
                "joint_full_gain_over_prior": block_interval(prior - losses[trial]["full"], blocks),
            })
        result[f"{trial}_vs_{reference}"] = row
    return next(iter(result.values())) if len(result) == 1 else result


def forecast_error(projected, splits, held, pairs, features, spans, normalization):
    """Fit equal-capacity readouts of the same future features for every checkpoint."""
    targets = {}
    center, scale = normalization
    for name, data in splits.items():
        blocks, ends = data["observations"], data["full"][2]
        start = int(ends[0])
        count = int(ends[-1]) - start + 1
        raw = future_observation_targets(features, blocks, start, count, spans)
        rows = raw.reshape(count, len(blocks), -1)[ends - start].transpose(1, 0, 2)
        targets[name] = (rows.reshape(len(data["block"]), -1) - center) / scale

    errors = {name: {} for name in held}
    for arm, histories in projected.items():
        for history, rows in histories.items():
            fit = design(rows["fit"], DIMENSION)
            penalty = np.eye(fit.shape[1]) * (len(fit) * PENALTY)
            penalty[-1, -1] = 0.0
            weights = np.linalg.solve(fit.T @ fit + penalty, fit.T @ targets["fit"])
            for name in held:
                difference = design(rows[name], DIMENSION) @ weights - targets[name]
                errors[name].setdefault(arm, {})[history] = (difference ** 2).reshape(
                    len(difference), len(spans), -1).mean(axis=-1)
    result = {}
    for index, (_, end) in enumerate(spans):
        result[str(end)] = {}
        for name, arms in errors.items():
            losses = {arm: {history: loss[:, index] for history, loss in rows.items()}
                      for arm, rows in arms.items()}
            result[str(end)][name] = comparisons(losses, splits[name]["block"], pairs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT, help="directory containing the matched checkpoints")
    parser.add_argument("--holdout", type=int, nargs="+", help="override the evaluation offsets")
    parser.add_argument("--arms", nargs="+", help="evaluate a subset of the saved checkpoints")
    parser.add_argument("--report", type=Path, help="override the diagnostic output path")
    args = parser.parse_args()
    pilot = args.pilot
    offsets = OFFSETS
    if args.holdout is not None:
        offsets = {"fit": OFFSETS["fit"], **{f"dev_{i}": n for i, n in enumerate(args.holdout, 1)}}
        windows = [offsets["fit"], *sorted(args.holdout)]
        if any(b - a < COUNT for a, b in zip(windows, windows[1:])) or windows[-1] + COUNT > 260_000_000:
            parser.error("evaluation windows must follow the fit window, be disjoint and stay below @260M")
    train = json.loads((pilot / "summary.json").read_text(encoding="utf-8"))
    arms = train["arms"]
    if args.arms is not None:
        if "probe" not in args.arms or len(set(args.arms)) < 2 or set(args.arms) - arms.keys():
            parser.error("choose the probe and at least one other saved arm")
        arms = {name: info for name, info in arms.items() if name in args.arms}
    pairs = [("probe", name) for name in arms if name != "probe"]
    if "window" in arms:
        if "point" in arms:
            pairs.append(("point", "window"))
        pairs.extend(("window", name) for name in arms if name.startswith("window_w"))
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    summary, readouts, settings = load_pickle(SUMMARY)
    stage_model = load_pickle(STAGE_MODEL)
    np.testing.assert_array_equal(stage_model["encoder"].centers, summary.encoder.centers)
    embeddings = bundle.stage_model.feature_map.embeddings_
    splits = {name: split_inputs(bundle, offset, embeddings, summary) for name, offset in offsets.items()}
    held = tuple(name for name in splits if name != "fit")
    projected, next_losses, forecast_targets = {}, {}, {}
    for arm, info in arms.items():
        model = load_pickle(Path(info.get("checkpoint", pilot / f"{arm}.pkl.gz")))
        update_state = info.get("update_state", arm != "probe")
        if model._future_update_state != update_state or model._future_weight != info.get("weight", train["weight"]):
            raise RuntimeError(f"unexpected future observation settings in {arm}")
        if "spans" in info and tuple(map(tuple, info["spans"])) != model._future_spans:
            raise RuntimeError(f"unexpected forecast spans in {arm}")
        if arm in ("point", "window"):
            forecast_targets[arm] = model._future_features, model._future_spans, model._future_normalization
        projected[arm], next_losses[arm] = {}, {}
        for history in ("full", "short"):
            rows = {}
            for name, data in splits.items():
                print("STATE", arm, history, name, flush=True)
                rows[name] = collect_states(model, data[history], bundle.chunk_memory, check=name == "fit")
            projected[arm][history] = projection(rows["fit"], rows)
            next_losses[arm][history] = {name: next_loss(model, rows[name], splits[name]["next"]) for name in held}

    result = {
        "pilot": pilot.name,
        "future_loss_weight": train["weight"],
        "arm_weights": {name: info.get("weight", train["weight"]) for name, info in arms.items()},
        "training_offset": train["train_offset"], "training_chars": train["train_length"],
        "training_positions": {arm: train["arms"][arm]["train"]["positions"] for arm in projected},
        "comparisons": {f"{trial}_vs_{reference}": {"probe": reference, "joint": trial}
                        for reference, trial in pairs},
        "offsets": offsets, "chars_per_window": COUNT, "blocks_per_window": BLOCKS,
        "origins_per_window": {name: len(data["block"]) for name, data in splits.items()},
        "history_chars": {"full_min": int(splits["fit"]["full"][2][0]) + 1,
                          "full_max": int(splits["fit"]["full"][2][-1]) + 1, "short": SHORT},
        "probe": {"dimension": DIMENSION, "penalty": PENALTY, "steps": STEPS,
                  "fit": "separate by checkpoint and history; shared settings and priors"},
        "stage_priors": {"fixed": "frozen leaf transition table", "exit": "frozen multiscale summary",
                         "history_comparison": "identical full-origin prior; vary SSM history only"},
        "intervals": "paired corpus block bootstrap, mean of block means",
        "next_token": {}, "stage": {},
    }
    for name in held:
        data = splits[name]
        losses = {arm: {history: values[name] for history, values in rows.items()} for arm, rows in next_losses.items()}
        result["next_token"][name] = comparisons(losses, data["block"][data["next"] > 0], pairs)

    readout = readouts["leaf"]
    fields, strength = settings["leaf"]
    for task in ("fixed", "exit"):
        result["stage"][task] = {}
        for h in HORIZONS:
            targets = {name: data["target"][task, h] for name, data in splits.items()}
            if task == "fixed":
                table = stage_model["counts"][STAGE_MODEL_HORIZONS.index(h)].astype(float) + 0.5
                table /= table.sum(axis=1, keepdims=True)
                priors = {name: np.log(table[data["key"][:, 0]]) for name, data in splits.items()}
            else:
                priors = {name: np.log(np.maximum(readout.probabilities(data["key"], h, fields=fields,
                                                                        strength=strength), 1e-12))
                          for name, data in splits.items()}
                targets = {name: np.where(target == summary.n_leaves, readout.stay, target)
                           for name, target in targets.items()}
            by_arm = {arm: {history: fit_logits(rows, priors, targets) for history, rows in inputs.items()}
                      for arm, inputs in projected.items()}
            output = {}
            for name in held:
                blocks = splits[name]["block"]
                losses = {arm: {history: values[name] for history, values in histories.items()}
                          for arm, histories in by_arm.items()}
                prior = log_loss(priors[name], targets[name])
                output[name] = comparisons(losses, blocks, pairs, prior)
            result["stage"][task][str(h)] = output
    if forecast_targets:
        result["future_observation_mse"] = {arm: forecast_error(projected, splits, held, pairs, *target)
                                            for arm, target in forecast_targets.items()}
    path = args.report or pilot / "stage_history.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
