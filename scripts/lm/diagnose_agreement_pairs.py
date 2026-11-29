"""Pair the agreement shrinkage with the two baselines on the held-out window.

The rule stays the one frozen at 256.2M. This pass records the paired NLL
differences and how far a low-agreement candidate is moved back toward the
summary prior. All-origin paired NLL is the summary. No continuation is sampled.
"""

import gzip
import json
import pickle

from diagnose_action_correction import correct, first_exit, kernel_raw, nll
from diagnose_reliability_shrink import agreement, apply_rule, block_ratios_for, interval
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
CONFIRM = 256_800_000
GRID = 64 // 8
LOW = 0.5


def measure(ids, embeddings, summarizer, readout, exact, kernels, fields, strength):
    rows = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    marginals, reliability = {}, {}
    records = {str(horizon): [] for horizon in HORIZONS}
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
                rho = reliability[cache_key]
                full, _ = correct(prior, conditional, marginal, support, marginal_support, strength) if support else (prior, 0.0)
                weight = max(rho, 0.0)
                mixed = weight * np.asarray(full) + (1.0 - weight) * prior
                before = float(np.abs(np.asarray(full) - prior).sum())
                after = float(np.abs(mixed - prior).sum())
                gains = {
                    "full": apply_rule(prior, conditional, marginal, support, marginal_support, strength, "full", rho, observed),
                    "gate128": apply_rule(prior, conditional, marginal, support, marginal_support, strength, "gate128", rho, observed),
                    "agreement": apply_rule(prior, conditional, marginal, support, marginal_support, strength, "agreement", rho, observed),
                }
                records[str(horizon)].append({
                    "rho": rho, "weight": weight, "l1_before": before, "l1_after": after,
                    "low": rho < LOW, **gains,
                })
    return records


def attenuation(rows):
    def pack(chosen):
        if not chosen:
            return None
        return {
            "n": len(chosen),
            "mean_weight": float(np.mean([row["weight"] for row in chosen])),
            "mean_l1_before": float(np.mean([row["l1_before"] for row in chosen])),
            "mean_l1_after": float(np.mean([row["l1_after"] for row in chosen])),
        }
    return {"low_agreement": pack([row for row in rows if row["low"]]),
            "high_agreement": pack([row for row in rows if not row["low"]])}


def candidates(bundle, ids, embeddings, summarizer, readout, exact, kernels, fields, strength):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    chosen = []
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
        for horizon in (32,):
            if first_exit(summary.leaf[0], origin, horizon) is None:
                continue
            prior = readout.probabilities(key, horizon, fields=fields, strength=strength)[0]
            marginal_estimate = exact.predict(leaf, (), horizon)
            marginal = kernel_raw(marginal_estimate, readout)
            for action in map(int, actions):
                estimate = exact.predict(leaf, (action,), horizon)
                conditional = kernel_raw(estimate, readout)
                rho = agreement(block_ratios_for(kernels, readout, leaf, action, horizon))
                full, _ = correct(
                    prior, conditional, marginal, int(estimate.episodes), int(marginal_estimate.episodes), strength,
                ) if estimate.episodes else (prior, 0.0)
                weight = max(rho, 0.0)
                mixed = weight * np.asarray(full) + (1.0 - weight) * prior
                chosen.append({
                    "rho": rho, "weight": weight,
                    "l1_before": float(np.abs(np.asarray(full) - prior).sum()),
                    "l1_after": float(np.abs(mixed - prior).sum()),
                    "low": rho < LOW,
                })
    return attenuation(chosen)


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
    train = encode(bundle, read_slice(CORPUS, 0, 16_000_000))
    train = train[:len(train) // WIDTH * WIDTH]
    kernels = []
    for offset in range(0, 16_000_000, BLOCK):
        leaves, actions, *_ = collect_blocks(train[offset:offset + BLOCK], embeddings, summarizer)
        kernels.append(fit_kernel(leaves, actions, exact.n_states, exact.n_actions))
        print("FIT", offset, flush=True)
    ids = encode(bundle, read_slice(CORPUS, CONFIRM, EVAL_CHARS))
    measured = measure(ids, embeddings, summarizer, readout, exact, kernels, fields, strength)
    report = {"offset": CONFIRM, "low_agreement_below": LOW, "horizons": {}}
    for horizon, rows in measured.items():
        full = np.asarray([row["full"] for row in rows])
        gated = np.asarray([row["gate128"] for row in rows])
        agreed = np.asarray([row["agreement"] for row in rows])
        report["horizons"][horizon] = {
            "agreement_minus_full": interval(agreed - full),
            "agreement_minus_gate128": interval(agreed - gated),
            "attenuation": attenuation(rows),
            "full_gain_by_agreement": {
                "low": interval([row["full"] for row in rows if row["low"]]),
                "high": interval([row["full"] for row in rows if not row["low"]]),
            },
        }
        print("H", horizon, json.dumps(report["horizons"][horizon]), flush=True)
    report["candidate_attenuation_32"] = candidates(
        bundle, ids, embeddings, summarizer, readout, exact, kernels, fields, strength)
    path = OUT / "agreement_pairs.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
