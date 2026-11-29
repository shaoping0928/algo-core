"""Shadow the support of real controller candidates without changing the decision.

Each prefix depth records support, a value only when feedback was observed, and
whether that value would change the first-action ranking. An unsupported
candidate is unknown and stays on the local policy. The same rows separate a
fine state key from a sparse action prefix and from a stage with no evidence.
Development windows only; the sealed evaluation span is not read.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_stage_exit_shadow import TextExitShadow

OUT = BASE / "multiscale_stage_16m/sibling_value"
ORIGINS = 32
HORIZON = 32
DEPTHS = (1, 2, 3)


def value_of(estimate):
    """Mean observed return and its sampling interval. Missing feedback stays unknown."""
    mass = float(estimate.get("feedback_mass") or 0.0)
    if int(estimate["episodes"]) <= 0 or mass <= 0.0:
        return None, None
    mean = float(estimate["feedback_sum"] / mass)
    second = float(estimate.get("feedback_square") or 0.0) / mass
    variance = max(0.0, second - mean * mean)
    error = float(np.sqrt(variance / max(int(estimate["episodes"]), 1)))
    return mean, [mean - 1.96 * error, mean + 1.96 * error]


def reason(leaf_actions, parent_actions, parent_state):
    if leaf_actions > 0:
        return "supported"
    if parent_actions > 0:
        return "state_key_too_fine"
    if parent_state > 0:
        return "action_sequence_sparse"
    return "stage_evidence_missing"


def realized_return(block, actions, tables):
    """Mean local log probability of the observed suffix after a matched prefix."""
    end = 128
    if tuple(int(x) for x in block[end:end + len(actions)]) != tuple(actions):
        return None
    pair, totals, marginal = tables
    start, stop = end + len(actions), min(len(block) - 1, end + len(actions) + HORIZON)
    if stop <= start:
        return None
    prev, nxt = block[start - 1:stop - 1], block[start:stop]
    valid = nxt > 0
    if not valid.any():
        return None
    score = np.log((pair[prev, nxt] + 16.0 * marginal[nxt]) / (totals[prev] + 16.0))
    return float(score[valid].mean())


def collect(bundle, ids, shadow, kernels, tables):
    rows = []
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    origins = np.linspace(8, len(blocks) - 2, ORIGINS, dtype=int)
    for index in origins:
        block = blocks[index]
        history = block[:128].tolist()
        ctrl, slow = start_episode(bundle, history)
        trace = {}
        ctrl.stage_transition_shadow = shadow
        ctrl.decide_with_lookahead(history[-8:], slow, k=8, depth=3, trace=trace)
        batches = trace.get("stage_transition_shadow") or []
        if not batches:
            continue
        parent_state = kernels["parent"].predict(int(batches[0]["source_parent"]), (), HORIZON).episodes
        decision = []
        for batch in batches:
            for item in batch["estimates"]:
                actions = tuple(int(a) for a in item["actions"])
                if len(actions) not in DEPTHS:
                    continue
                leaf, parent = item["leaf"], item["parent"]
                mean, interval = value_of(leaf)
                record = {
                    "decision": int(index),
                    "depth": len(actions),
                    "episodes_leaf": int(leaf["episodes"]),
                    "episodes_parent": int(parent["episodes"]),
                    "unknown_leaf": float(leaf["unknown"]),
                    "value": mean,
                    "value_interval": interval,
                    "reason": reason(int(leaf["episodes"]), int(parent["episodes"]), int(parent_state)),
                    "realized_return": realized_return(block, actions, tables),
                    "rank_changed": False,
                    "fallback": False,
                }
                rows.append(record)
                if record["depth"] == 1:
                    decision.append(record)
        known = [row for row in decision if row["value"] is not None]
        value_best = max(known, key=lambda row: row["value"]) if known else None
        changed = bool(decision and value_best is not None and value_best is not decision[0])
        for row in decision:
            row["rank_changed"] = changed
            row["fallback"] = row["value"] is None
    return rows


def summarize(rows):
    report = {}
    for depth in DEPTHS:
        chosen = [row for row in rows if row["depth"] == depth]
        reasons = {name: sum(row["reason"] == name for row in chosen) for name in (
            "supported", "state_key_too_fine", "action_sequence_sparse", "stage_evidence_missing")}
        values = [row["value"] for row in chosen if row["value"] is not None]
        widths = [row["value_interval"][1] - row["value_interval"][0]
                  for row in chosen if row.get("value_interval")]
        returns = [row["realized_return"] for row in chosen if row["realized_return"] is not None]
        report[str(depth)] = {
            "candidates": len(chosen),
            "coverage": reasons["supported"] / len(chosen) if chosen else 0.0,
            "reasons": reasons,
            "valued": len(values),
            "value_mean": float(np.mean(values)) if values else None,
            "value_interval_width_mean": float(np.mean(widths)) if widths else None,
            "realized_matches": len(returns),
            "realized_return_mean": float(np.mean(returns)) if returns else None,
        }
    first = [row for row in rows if row["depth"] == 1]
    decisions = {row["decision"] for row in first}
    report["first_step"] = {
        "decisions": len(decisions),
        "value_would_change_supported_choice": len({
            row["decision"] for row in first if row["rank_changed"]
        }),
        "unknown_candidates": sum(row["fallback"] for row in first),
        "candidates": len(first),
    }
    return report


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(BASE / "multiscale_stage_16m/stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    with gzip.open(BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz", "rb") as stream:
        kernels = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    shadow = TextExitShadow(embeddings, stage["encoder"], stage["parent"], kernels)
    from diagnose_sibling_value import readout_tables
    raw = encode(bundle, read_slice(CORPUS, 0, 1_000_000))
    tables = readout_tables(raw, bundle.vocab_size)
    report = {"origins_per_window": ORIGINS, "development": {}}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = collect(bundle, ids, shadow, kernels, tables)
        report["development"][str(offset)] = summarize(rows)
        print("DEV", offset, json.dumps(report["development"][str(offset)]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidate_evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", OUT / "candidate_evidence.json", flush=True)


if __name__ == "__main__":
    main()
