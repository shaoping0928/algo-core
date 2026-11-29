"""Separate exit error from return mapping on residual-versus-count disagreements.

The readout stays a shadow model. Both branches already have realized exits and
returns, so a disagreement can be charged to the exit distribution, to the
learned exit-to-return table, or to an unreliable predicted state difference.
"""

import json

from diagnose_stage_baselines import block_interval, np
from diagnose_stage_candidate_fork import probabilities
from diagnose_stage_residual import log_loss, projection
from eval_first_exit_paired_control import GRAVITY, HISTORY, LOCAL, RECENT, STRIDE, WINDOW, calibrate_behavior, collect
from eval_multiscale_stage_16m import BASE
from eval_stage_residual_paired_control import (
    HORIZON, N_LEAVES, describe, dynamics_inputs, features, fit_dynamics, outcome_rows,
    residual, slice_pairs, target_values,
)
from multiscale_stage_model import StageEncoder
from stage_exit_kernel import StageExitKernel
from stage_summary import StageSummarizer, StageSummaryExitReadout


OUT = BASE / "multiscale_stage_16m/sibling_value/control_disagreement.json"


def prepare():
    behavior = calibrate_behavior(50_000)
    dynamics = fit_dynamics(collect(100_000, 1600, behavior, GRAVITY))
    data = collect(200_000, 1600, behavior, GRAVITY)
    split = len(data[0]) // 2
    base_data, residual_data = slice_pairs(data, 0, split), slice_pairs(data, split, len(data[0]))
    origin = base_data[0][:, 0, :HISTORY]
    encoder = StageEncoder().fit(describe(origin), N_LEAVES)
    summary = StageSummarizer(encoder, window=WINDOW, recent=RECENT, stride=STRIDE,
                              older_window=HISTORY - WINDOW, n_older=8).fit_older(origin)
    history, source, keys, dest, duration, event, rewards, actions = outcome_rows(base_data, summary)
    readout = StageSummaryExitReadout(N_LEAVES, (HORIZON,)).fit(keys, dest, duration, event)
    kernel = StageExitKernel(N_LEAVES, 2, max_prefix=1, max_window=HORIZON).fit(
        source, actions.reshape(-1, 1), np.repeat(np.arange(len(rewards)), 2), dest, duration, event,
    )
    held = outcome_rows(residual_data, summary)
    prior = np.log(np.maximum(readout.probabilities(held[2], HORIZON), 1e-12))
    target = readout.outcome(held[3], held[4], held[5], HORIZON)
    before, after = features(held[0], dynamics, held[7])
    values = target_values(source, readout.outcome(dest, duration, event, HORIZON), rewards, prior.shape[1])
    return behavior, dynamics, summary, readout, kernel, {"before": before, "after": after, "prior": prior, "target": target}, values


def predicted_and_actual(data, dynamics):
    traces = data[0].reshape(-1, *data[0].shape[2:])
    history = traces[:, :HISTORY]
    actions = np.asarray(data[3]).reshape(-1)
    before = describe(history)
    center, scale, coef = dynamics
    predicted = history[:, -1] + dynamics_inputs(before, actions, center, scale) @ coef
    actual = traces[:, HISTORY]
    predicted_window = np.concatenate((history[:, 1:], predicted[:, None, :]), axis=1)
    actual_window = np.concatenate((history[:, 1:], actual[:, None, :]), axis=1)
    return predicted, actual, describe(predicted_window), describe(actual_window)


def cosine(left, right):
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    usable = (left_norm > 1e-8) & (right_norm > 1e-8)
    value = np.full(len(left), np.nan)
    value[usable] = np.sum(left[usable] * right[usable], axis=1) / (left_norm[usable] * right_norm[usable])
    return value, usable


def choose(scores, local):
    gap = scores[:, 1] - scores[:, 0]
    return np.where(np.abs(gap) <= 1e-9, local, (gap > 0).astype(int)), gap


def better(values):
    gap = values[:, 1] - values[:, 0]
    return np.where(np.abs(gap) <= 1e-9, -1, (gap > 0).astype(int))


def subset(values, mask):
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(values)
    if not mask.any():
        return None
    return block_interval(values[mask], np.flatnonzero(mask))


def inspect(data, summary, readout, kernel, dynamics, train, values):
    history, source, keys, dest, duration, event, rewards, actions = outcome_rows(data, summary)
    np.testing.assert_array_equal(actions.reshape(-1, 2), np.tile([0, 1], (len(rewards), 1)))
    target = readout.outcome(dest, duration, event, HORIZON)
    prior = readout.probabilities(keys, HORIZON)
    base = np.log(np.maximum(prior, 1e-12))
    before, after = features(history, dynamics, actions)
    count_logits = np.zeros_like(base)
    for index, (leaf, action) in enumerate(zip(source, actions)):
        estimate = kernel.predict(int(leaf), (int(action),), HORIZON)
        combined = readout.with_action(estimate, prior[index])
        count_logits[index] = np.log(np.maximum(prior[index] if combined is None else combined, 1e-12))
    action_logits = base + residual(train["after"], {"held": after}, train["prior"], train["target"])["held"]
    count_prob = probabilities(count_logits)
    residual_prob = probabilities(action_logits)
    local = rewards[:, :, :LOCAL].sum(axis=-1).argmax(axis=-1)
    count_score = (count_prob * values[source]).sum(axis=1).reshape(-1, 2)
    residual_score = (residual_prob * values[source]).sum(axis=1).reshape(-1, 2)
    count_choice, count_gap = choose(count_score, local)
    residual_choice, residual_gap = choose(residual_score, local)
    disagree = residual_choice != count_choice
    late = rewards[:, :, HORIZON:].sum(axis=-1)
    early = rewards[:, :, :HORIZON].sum(axis=-1)
    total = rewards.sum(axis=-1)
    oracle_value = values[source, target].reshape(-1, 2)
    oracle_choice, oracle_gap = choose(oracle_value, np.full(len(local), -1))
    oracle_choice = np.where(np.abs(oracle_gap) <= 1e-9, -1, (oracle_gap > 0).astype(int))
    best_total = better(total)
    best_late = better(late)
    tie_fallback = disagree & ((np.abs(count_gap) <= 1e-9) | (np.abs(residual_gap) <= 1e-9))
    residual_worse = disagree & (best_total >= 0) & (residual_choice != best_total)
    substantive = residual_worse & ~tie_fallback
    mapping = substantive & (oracle_choice >= 0) & (oracle_choice != best_total)
    value_tie = substantive & (oracle_choice < 0)
    exit_flip = substantive & (oracle_choice == best_total)
    predicted, actual, predicted_desc, actual_desc = predicted_and_actual(data, dynamics)
    observation_error = np.linalg.norm(predicted - actual, axis=1).reshape(-1, 2).mean(axis=1)
    basis = projection(train["after"], {"predicted": predicted_desc, "actual": actual_desc})
    head_predicted = basis["predicted"][:, :8].reshape(-1, 2, 8)
    head_actual = basis["actual"][:, :8].reshape(-1, 2, 8)
    head_cosine, head_usable = cosine(head_predicted[:, 1] - head_predicted[:, 0], head_actual[:, 1] - head_actual[:, 0])
    raw_cosine, raw_usable = cosine(
        predicted_desc.reshape(-1, 2, predicted_desc.shape[-1])[:, 1]
        - predicted_desc.reshape(-1, 2, predicted_desc.shape[-1])[:, 0],
        actual_desc.reshape(-1, 2, actual_desc.shape[-1])[:, 1]
        - actual_desc.reshape(-1, 2, actual_desc.shape[-1])[:, 0],
    )
    count_nll = log_loss(count_logits, target).reshape(-1, 2)
    residual_nll = log_loss(action_logits, target).reshape(-1, 2)
    rows = np.flatnonzero(disagree)
    records = []
    for index in rows:
        records.append({
            "pair": int(index),
            "count_choice": int(count_choice[index]),
            "residual_choice": int(residual_choice[index]),
            "oracle_exit_choice": int(oracle_choice[index]),
            "better_total": int(best_total[index]),
            "better_late": int(best_late[index]),
            "count_gap": float(count_gap[index]),
            "residual_gap": float(residual_gap[index]),
            "oracle_gap": float(oracle_gap[index]),
            "total": [float(item) for item in total[index]],
            "late": [float(item) for item in late[index]],
            "early": [float(item) for item in early[index]],
            "true_exit": [int(item) for item in target.reshape(-1, 2)[index]],
            "count_nll": [float(item) for item in count_nll[index]],
            "residual_nll": [float(item) for item in residual_nll[index]],
            "observation_l2": float(observation_error[index]),
            "head_feature_cosine": None if not head_usable[index] else float(head_cosine[index]),
        })
    return {
        "pairs": int(len(total)),
        "disagreements": int(disagree.sum()),
        "residual_better_on_total": int((disagree & (best_total >= 0) & (residual_choice == best_total)).sum()),
        "classes_when_residual_has_worse_total": {
            "residual_worse": int(residual_worse.sum()),
            "tie_fallback": int((residual_worse & tie_fallback).sum()),
            "value_table_tie": int(value_tie.sum()),
            "value_mapping_wrong_for_total": int(mapping.sum()),
            "exit_distribution_flips_correct_value": int(exit_flip.sum()),
        },
        "return_residual_minus_count": {
            "total": subset(total[np.arange(len(total)), residual_choice] - total[np.arange(len(total)), count_choice], disagree),
            "late": subset(late[np.arange(len(late)), residual_choice] - late[np.arange(len(late)), count_choice], disagree),
            "early": subset(early[np.arange(len(early)), residual_choice] - early[np.arange(len(early)), count_choice], disagree),
        },
        "state_difference": {
            "observation_l2": {
                "disagreement": subset(observation_error, disagree),
                "agreement": subset(observation_error, ~disagree),
            },
            "head_feature_cosine": {
                "disagreement": subset(head_cosine, disagree),
                "agreement": subset(head_cosine, ~disagree),
                "negative_share_on_disagreement": float(np.mean(head_cosine[disagree & head_usable] < 0)) if np.any(disagree & head_usable) else None,
            },
            "raw_descriptor_cosine_negative_share_on_disagreement": (
                float(np.mean(raw_cosine[disagree & raw_usable] < 0)) if np.any(disagree & raw_usable) else None
            ),
        },
        "chosen_branch_nll": {
            "count": subset(count_nll[np.arange(len(count_nll)), count_choice], disagree),
            "residual": subset(residual_nll[np.arange(len(residual_nll)), residual_choice], disagree),
        },
        "records": records,
    }


def main():
    print("FIT", flush=True)
    behavior, dynamics, summary, readout, kernel, train, values = prepare()
    report = {"readout": "shadow", "conditions": {}}
    for name, seed, gravity in (("nominal", 300_000, GRAVITY), ("changed_gravity", 400_000, GRAVITY * 1.12)):
        print("INSPECT", name, flush=True)
        result = inspect(collect(seed, 600, behavior, gravity), summary, readout, kernel, dynamics, train, values)
        report["conditions"][name] = result
        printable = {key: value for key, value in result.items() if key != "records"}
        print(name, json.dumps(printable), flush=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
