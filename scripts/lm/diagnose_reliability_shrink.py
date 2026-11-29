"""Scale the leaf correction by support and cross-block agreement.

Two continuous rules are compared on one development window and the better one
is frozen. A second window, unused for that choice, reports all-origin paired
NLL. The fixed gate of 128 stays a baseline. No continuation is sampled.
"""

import gzip
import json
import pickle

from diagnose_action_correction import correct, first_exit, kernel_raw, nll, smoothed
from diagnose_rollout_context import start_episode
from diagnose_transition_stability import collect as collect_blocks
from diagnose_transition_stability import fit_kernel
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
KERNEL = BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz"
HORIZONS = (16, 32, 64)
BLOCK = 4_000_000
SELECT = 256_200_000
CONFIRM = 256_800_000
GATE_WINDOW = 257_000_000
GRID = 64 // 8


def interval(values):
    values = np.asarray(values, dtype=float)
    parts = [part for part in np.array_split(values, 8) if len(part)]
    means = np.asarray([float(part.mean()) for part in parts])
    samples = np.random.default_rng(0).choice(means, size=(1000, len(means)), replace=True).mean(axis=1)
    return {"n": int(len(values)), "mean": float(values.mean()),
            "low": float(np.quantile(samples, 0.025)), "high": float(np.quantile(samples, 0.975))}


def agreement(ratios):
    usable = [ratio for ratio in ratios if ratio is not None]
    if len(usable) < 2:
        return 0.0
    scores = []
    for left in range(len(usable)):
        for right in range(left + 1, len(usable)):
            denom = float(np.linalg.norm(usable[left]) * np.linalg.norm(usable[right]))
            scores.append(0.0 if denom < 1e-8 else float(np.dot(usable[left], usable[right]) / denom))
    return float(np.mean(scores))


def log_ratio(action, marginal, support, marginal_support):
    if action is None or marginal is None or support <= 0:
        return None
    return np.log(smoothed(action, support)) - np.log(smoothed(marginal, max(marginal_support, 1)))


def apply_rule(prior, action, marginal, support, marginal_support, strength, rule, rho, target):
    if action is None or marginal is None or support <= 0:
        return 0.0
    if rule == "full":
        corrected, _ = correct(prior, action, marginal, support, marginal_support, strength)
    elif rule == "gate128":
        if support < 128:
            return 0.0
        corrected, _ = correct(prior, action, marginal, support, marginal_support, strength)
    elif rule == "agreement":
        weight = max(rho, 0.0)
        if weight <= 0.0:
            return 0.0
        corrected, _ = correct(prior, action, marginal, support, marginal_support, strength)
        corrected = weight * corrected + (1.0 - weight) * prior
    elif rule == "support_agreement":
        rho = max(rho, 0.25)
        corrected, _ = correct(prior, action, marginal, support, marginal_support, strength / rho)
    else:
        raise ValueError(rule)
    gain = nll(prior, target) - nll(corrected, target)
    return 0.0 if gain is None else gain


def score_window(ids, embeddings, summarizer, readout, exact, blocks, fields, strength):
    rows = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    marginals = {}
    ratios = {}
    gains = {rule: {str(horizon): [] for horizon in HORIZONS}
             for rule in ("full", "gate128", "agreement", "support_agreement")}
    for start in range(0, len(rows), 128):
        chunk = rows[start:start + 128]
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
            for horizon in HORIZONS:
                target = first_exit(summary.leaf[row], origin, horizon)
                if target is None:
                    continue
                destination, duration, event = target
                observed = int(readout.outcome(
                    np.asarray([destination]), np.asarray([duration]), np.asarray([event]), horizon)[0])
                prior = readout.probabilities(key[row:row + 1], horizon, fields=fields, strength=strength)[0]
                if (leaf, horizon) not in marginals:
                    estimate = exact.predict(leaf, (), horizon)
                    marginals[(leaf, horizon)] = (kernel_raw(estimate, readout), int(estimate.episodes))
                marginal, marginal_support = marginals[(leaf, horizon)]
                estimate = exact.predict(leaf, (action,), horizon)
                conditional = kernel_raw(estimate, readout)
                support = int(estimate.episodes)
                cache_key = (leaf, action, horizon)
                if cache_key not in ratios:
                    block_ratios = []
                    for kernel in blocks:
                        block_action = kernel_raw(kernel.predict(leaf, (action,), horizon), readout)
                        block_marginal_estimate = kernel.predict(leaf, (), horizon)
                        block_marginal = kernel_raw(block_marginal_estimate, readout)
                        block_ratios.append(log_ratio(
                            block_action, block_marginal, int(kernel.predict(leaf, (action,), horizon).episodes)
                            if block_action is not None else 0, int(block_marginal_estimate.episodes)))
                    # The action predict above is repeated. Recompute once per kernel.
                    ratios[cache_key] = agreement(block_ratios)
                rho = ratios[cache_key]
                for rule in gains:
                    gains[rule][str(horizon)].append(apply_rule(
                        prior, conditional, marginal, support, marginal_support, strength, rule, rho, observed))
    return {rule: {horizon: interval(values) for horizon, values in horizons.items()}
            for rule, horizons in gains.items()}


def block_ratios_for(kernels, readout, leaf, action, horizon):
    ratios = []
    for kernel in kernels:
        estimate = kernel.predict(leaf, (action,), horizon)
        marginal_estimate = kernel.predict(leaf, (), horizon)
        ratios.append(log_ratio(
            kernel_raw(estimate, readout), kernel_raw(marginal_estimate, readout),
            int(estimate.episodes), int(marginal_estimate.episodes)))
    return ratios


def score_window_clean(ids, embeddings, summarizer, readout, exact, kernels, fields, strength):
    """Same measurement without the duplicated kernel lookup."""
    rows = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    marginals = {}
    reliability = {}
    gains = {rule: {str(horizon): [] for horizon in HORIZONS}
             for rule in ("full", "gate128", "agreement", "support_agreement")}
    for start in range(0, len(rows), 128):
        chunk = rows[start:start + 128]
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
            for horizon in HORIZONS:
                target = first_exit(summary.leaf[row], origin, horizon)
                if target is None:
                    continue
                destination, duration, event = target
                observed = int(readout.outcome(
                    np.asarray([destination]), np.asarray([duration]), np.asarray([event]), horizon)[0])
                prior = readout.probabilities(key[row:row + 1], horizon, fields=fields, strength=strength)[0]
                if (leaf, horizon) not in marginals:
                    estimate = exact.predict(leaf, (), horizon)
                    marginals[(leaf, horizon)] = (kernel_raw(estimate, readout), int(estimate.episodes))
                marginal, marginal_support = marginals[(leaf, horizon)]
                estimate = exact.predict(leaf, (action,), horizon)
                conditional = kernel_raw(estimate, readout)
                support = int(estimate.episodes)
                cache_key = (leaf, action, horizon)
                if cache_key not in reliability:
                    reliability[cache_key] = agreement(block_ratios_for(kernels, readout, leaf, action, horizon))
                for rule in gains:
                    gains[rule][str(horizon)].append(apply_rule(
                        prior, conditional, marginal, support, marginal_support, strength,
                        rule, reliability[cache_key], observed))
    packed = {}
    for rule, horizons in gains.items():
        packed[rule] = {horizon: interval(values) for horizon, values in horizons.items()}
        packed[rule]["mean"] = float(np.mean([item["mean"] for item in packed[rule].values()]))
    differences = {}
    for horizon in HORIZONS:
        full = np.asarray(gains["full"][str(horizon)])
        gated = np.asarray(gains["gate128"][str(horizon)])
        differences[str(horizon)] = interval(full - gated)
    return packed, differences


def candidates(bundle, ids, embeddings, summarizer, readout, exact, kernels, fields, strength, rule):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    totals = {str(horizon): {"pool": 0, "moved": 0, "distinct_decisions": 0, "decisions": 0}
              for horizon in HORIZONS}
    for index in np.linspace(8, len(blocks) - 2, 32, dtype=int):
        block = blocks[index]
        summary = summarizer.summarize(embeddings[block][None])
        origin = int(np.searchsorted(summary.ends, 127, side="right") - 1)
        if origin < 0 or origin + GRID >= summary.leaf.shape[1]:
            continue
        end = int(summary.ends[origin])
        prefix = block[:end + 1].tolist()
        ctrl, slow = start_episode(bundle, prefix)
        actions, _, _ = ctrl.decide_distribution(prefix[-8:], slow, k=8)
        key = np.asarray(summary.keys(summarizer.n_leaves, summarizer.n_older)[:, origin])
        if key.ndim == 1:
            key = key[None]
        leaf = int(summary.leaf[0, origin])
        for horizon in HORIZONS:
            if first_exit(summary.leaf[0], origin, horizon) is None:
                continue
            prior = readout.probabilities(key, horizon, fields=fields, strength=strength)[0]
            marginal_estimate = exact.predict(leaf, (), horizon)
            marginal = kernel_raw(marginal_estimate, readout)
            signatures = []
            moved = 0
            for action in map(int, actions):
                estimate = exact.predict(leaf, (action,), horizon)
                conditional = kernel_raw(estimate, readout)
                rho = agreement(block_ratios_for(kernels, readout, leaf, action, horizon))
                gain = apply_rule(
                    prior, conditional, marginal, int(estimate.episodes), int(marginal_estimate.episodes),
                    strength, rule, rho, 0)
                if gain != 0.0 or (rule == "gate128" and estimate.episodes >= 128):
                    moved += 1
                corrected = prior
                if rule == "agreement" and rho > 0 and estimate.episodes:
                    corrected, _ = correct(prior, conditional, marginal, int(estimate.episodes),
                                           int(marginal_estimate.episodes), strength)
                    corrected = max(rho, 0.0) * corrected + (1.0 - max(rho, 0.0)) * prior
                elif rule == "support_agreement" and estimate.episodes:
                    corrected, _ = correct(prior, conditional, marginal, int(estimate.episodes),
                                           int(marginal_estimate.episodes), strength / max(rho, 0.25))
                elif rule == "gate128" and estimate.episodes >= 128:
                    corrected, _ = correct(prior, conditional, marginal, int(estimate.episodes),
                                           int(marginal_estimate.episodes), strength)
                signatures.append(tuple(np.round(np.asarray(corrected), 5)))
            slot = totals[str(horizon)]
            slot["pool"] += len(actions)
            slot["moved"] += moved
            slot["decisions"] += 1
            slot["distinct_decisions"] += int(len(set(signatures)) > 1)
    return totals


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
    print("FIT BLOCKS", flush=True)
    train = encode(bundle, read_slice(CORPUS, 0, 16_000_000))
    train = train[:len(train) // WIDTH * WIDTH]
    kernels = []
    for offset in range(0, 16_000_000, BLOCK):
        leaves, actions, *_ = collect_blocks(train[offset:offset + BLOCK], embeddings, summarizer)
        kernels.append(fit_kernel(leaves, actions, exact.n_states, exact.n_actions))
        print("FIT", offset, flush=True)
    select_ids = encode(bundle, read_slice(CORPUS, SELECT, EVAL_CHARS))
    selection, _ = score_window_clean(
        select_ids, embeddings, summarizer, readout, exact, kernels, fields, strength)
    ranking = sorted(("agreement", "support_agreement"), key=lambda name: selection[name]["mean"], reverse=True)
    frozen = ranking[0]
    print("SELECT", json.dumps({name: selection[name]["mean"] for name in selection}), flush=True)
    print("FROZEN", frozen, flush=True)
    confirm_ids = encode(bundle, read_slice(CORPUS, CONFIRM, EVAL_CHARS))
    confirmation, confirmation_diff = score_window_clean(
        confirm_ids, embeddings, summarizer, readout, exact, kernels, fields, strength)
    gate_ids = encode(bundle, read_slice(CORPUS, GATE_WINDOW, EVAL_CHARS))
    _, gate_diff = score_window_clean(
        gate_ids, embeddings, summarizer, readout, exact, kernels, fields, strength)
    report = {
        "selection_offset": SELECT,
        "confirmation_offset": CONFIRM,
        "frozen": frozen,
        "selection": selection,
        "confirmation": confirmation,
        "confirmation_full_minus_gate128": confirmation_diff,
        "gate_window_full_minus_gate128": {"offset": GATE_WINDOW, "difference": gate_diff},
        "confirmation_candidates": candidates(
            bundle, confirm_ids, embeddings, summarizer, readout, exact, kernels, fields, strength, frozen),
    }
    path = OUT / "reliability_shrink.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
