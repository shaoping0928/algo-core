"""Compare regularized SSM corrections with a frozen first-exit prior."""

import gzip
import json
import pickle
from dataclasses import asdict, dataclass

from diagnose_stage_baselines import (
    CHECKPOINT, CORPUS, COUNT, FIT_OFFSET, MODEL_160, OUT, SUMMARY, WIDTH,
    StructuralSubstrateBundle, block_interval, encode, gather, np, read_slice,
)


TUNE_OFFSET = 252_000_000
CONFIRM_OFFSET = 252_500_000
HORIZONS = (16, 32)
MODES = ("state", "acted")
BLOCK_COUNTS = {"fit": 64, "tune": 64, "confirm": 64}
OFFSETS = {"fit": FIT_OFFSET, "tune": TUNE_OFFSET, "confirm": CONFIRM_OFFSET}
STEPS = (16, 64, 192)
DIMS = (8, 16, 32)
PENALTIES = (0.01, 0.1, 1.0)


@dataclass(frozen=True)
class Config:
    dimension: int
    penalty: float
    steps: int


def projection(train, others):
    """Fit a standardized PCA basis on fit rows only."""
    train = np.asarray(train, dtype=np.float64)
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-4)
    standardized = (train - center) / scale
    eigenvalues, axes = np.linalg.eigh(standardized.T @ standardized / len(train))
    chosen = np.argsort(eigenvalues)[-max(DIMS):][::-1]
    basis = axes[:, chosen] / np.sqrt(np.maximum(eigenvalues[chosen], 1e-8))
    return {name: ((values - center) / scale) @ basis for name, values in others.items()}


def design(features, dimension):
    return np.column_stack((features[:, :dimension], np.ones(len(features))))


def log_loss(logits, target):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(target)), target]


def checkpoints(inputs, log_prior, target, penalty):
    """Fit the convex multinomial correction from zero with a fixed step bound."""
    rows, width = log_prior.shape
    truth = np.eye(width)[target]
    bound = 0.5 * np.linalg.eigvalsh(inputs.T @ inputs / rows)[-1] + penalty
    coef = np.zeros((inputs.shape[1], width))
    iterate = coef.copy()
    momentum = 1.0
    for step in range(1, max(STEPS) + 1):
        logits = log_prior + inputs @ iterate
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        gradient = inputs.T @ (probabilities - truth) / rows
        gradient[:-1] += penalty * iterate[:-1]
        update = iterate - gradient / bound
        next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum ** 2)) / 2.0
        iterate = update + ((momentum - 1.0) / next_momentum) * (update - coef)
        coef, momentum = update, next_momentum
        if step in STEPS:
            yield step, coef


def evaluate(coef, inputs, log_prior, target):
    return log_loss(log_prior + inputs @ coef, target)


def tune_head(features, priors, targets):
    """Return development scores and corresponding coefficients, never holdout scores."""
    scores, coefficients = {}, {}
    for dimension in DIMS:
        fit = design(features["fit"], dimension)
        tune = design(features["tune"], dimension)
        for penalty in PENALTIES:
            for steps, coef in checkpoints(fit, priors["fit"], targets["fit"], penalty):
                key = Config(dimension, penalty, steps)
                scores[key] = float(evaluate(coef, tune, priors["tune"], targets["tune"]).mean())
                coefficients[key] = coef
    return scores, coefficients


def bias_loss(priors, targets):
    fit = np.ones((len(targets["fit"]), 1))
    coef = dict(checkpoints(fit, priors["fit"], targets["fit"], 0.0))[max(STEPS)]
    return {name: evaluate(coef, np.ones((len(target), 1)), priors[name], target)
            for name, target in targets.items()}


def compare(horizon, stored, readout, fields, strength, n_leaves):
    reference = stored["64M"]
    priors, targets = {}, {}
    for split, data in reference.items():
        prior = readout.probabilities(data["key"], horizon, fields=fields, strength=strength)
        priors[split] = np.log(np.maximum(prior.astype(np.float64), 1e-12))
        target = data["exit"][horizon]
        targets[split] = np.where(target < n_leaves, target, readout.stay)

    scores, coefficients, projected = {}, {}, {}
    for name, splits in stored.items():
        for mode in MODES:
            key = (name, mode)
            rows = {split: data[mode] for split, data in splits.items()}
            projected[key] = projection(rows["fit"], rows)
            scores[key], coefficients[key] = tune_head(projected[key], priors, targets)

    # Share the configuration across checkpoints and pre/post-action readouts.
    selected = min(next(iter(scores.values())),
                   key=lambda config: (np.mean([values[config] for values in scores.values()]),
                                       config.dimension, -config.penalty, config.steps))
    summary = {name: log_loss(priors[name], target) for name, target in targets.items()}
    bias = bias_loss(priors, targets)
    blocks = reference["confirm"]["block"]
    report = {
        "selected": asdict(selected),
        "calibration_mean_nll": {
            "summary": float(summary["tune"].mean()),
            "bias": float(bias["tune"].mean()),
            "selected_mean": float(np.mean([values[selected] for values in scores.values()])),
        },
        "summary_nll": block_interval(summary["confirm"], blocks),
        "bias_nll": block_interval(bias["confirm"], blocks),
        "bias_gain_over_summary": block_interval(summary["confirm"] - bias["confirm"], blocks),
        "models": {},
    }
    action_gain = {}
    for name in stored:
        losses = {}
        report["models"][name] = {}
        for mode in MODES:
            key = (name, mode)
            coef = coefficients[key][selected]
            losses[mode] = {split: evaluate(coef, design(projected[key][split], selected.dimension),
                                             priors[split], target)
                            for split, target in targets.items()}
            held = losses[mode]["confirm"]
            report["models"][name][mode] = {
                "fit_nll": float(losses[mode]["fit"].mean()),
                "tune_nll": float(losses[mode]["tune"].mean()),
                "nll": block_interval(held, blocks),
                "gain_over_summary": block_interval(summary["confirm"] - held, blocks),
                "gain_over_bias": block_interval(bias["confirm"] - held, blocks),
            }
        action_gain[name] = losses["state"]["confirm"] - losses["acted"]["confirm"]
        report["models"][name]["action_gain"] = block_interval(action_gain[name], blocks)
    report["action_gain_160_minus_64"] = block_interval(action_gain["160M"] - action_gain["64M"], blocks)
    return report


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(MODEL_160, "rb") as stream:
        large = pickle.load(stream)
    with gzip.open(SUMMARY, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    models = {"64M": bundle.stateful_policy, "160M": large}
    stored = {name: {} for name in models}
    for split, offset in OFFSETS.items():
        ids = encode(bundle, read_slice(CORPUS, offset, COUNT))
        blocks = np.linspace(1, len(ids) // WIDTH - 2, BLOCK_COUNTS[split], dtype=int)
        for name, model in models.items():
            print("COLLECT", split, name, flush=True)
            stored[name][split] = gather(model, ids, embeddings, summarizer, blocks, bundle.chunk_memory)
        small, large_split = (stored[name][split] for name in models)
        if not np.array_equal(small["key"], large_split["key"]) or any(
            not np.array_equal(small["exit"][horizon], large_split["exit"][horizon])
            for horizon in HORIZONS
        ):
            raise RuntimeError("stage keys or labels differ across checkpoints")
    report = {
        "offsets": OFFSETS,
        "samples": {name: len(rows["block"]) for name, rows in stored["64M"].items()},
        "blocks": BLOCK_COUNTS,
        "grid": {"dimensions": DIMS, "penalties": PENALTIES, "steps": STEPS},
        "bootstrap": "paired corpus blocks",
        "horizons": {},
    }
    fields, strength = settings["leaf"]
    for horizon in HORIZONS:
        result = compare(horizon, stored, readouts["leaf"], fields, strength, summarizer.n_leaves)
        report["horizons"][str(horizon)] = result
        print("HORIZON", horizon, json.dumps(result), flush=True)
    path = OUT / "stage_residual.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
