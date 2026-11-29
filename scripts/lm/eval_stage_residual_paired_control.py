"""Test the shared exit residual on paired delayed-control outcomes."""

import json

from diagnose_stage_baselines import block_interval, np
from diagnose_stage_candidate_fork import probabilities, residual
from diagnose_stage_residual import log_loss
from eval_first_exit_paired_control import (
    GRAVITY, HISTORY, LAG, LOCAL, RECENT, STRIDE, WINDOW, calibrate_behavior, collect,
)
from eval_multiscale_stage_16m import BASE
from multiscale_stage_model import StageEncoder, stage_descriptors
from stage_exit_kernel import CENSORED, EXIT, TERMINAL, StageExitKernel
from stage_summary import StageSummarizer, StageSummaryExitReadout


HORIZON = 16
N_LEAVES = 16
OUT = BASE / "multiscale_stage_16m/sibling_value/stage_residual_paired_control.json"


def describe(history):
    return stage_descriptors(history, window=WINDOW, recent=RECENT, stride=STRIDE)[2][:, -1]


def outcome_rows(data, summary):
    traces, rewards, terminal = data
    traces = traces.reshape(-1, *traces.shape[2:])
    terminal = terminal.ravel()
    history = traces[:, :HISTORY]
    descriptions = summary.summarize(traces)
    origin = (HISTORY - WINDOW) // STRIDE
    source = descriptions.leaf[:, origin]
    keys = descriptions.keys(summary.n_leaves, summary.n_older)[:, origin]
    future = descriptions.leaf[:, origin + 1:origin + 1 + HORIZON // STRIDE]
    changed = future != source[:, None]
    first = changed.argmax(axis=1)
    exit_step = np.where(changed.any(axis=1), (first + 1) * STRIDE, HORIZON + 1)
    event = np.where((exit_step < terminal) & (exit_step <= HORIZON), EXIT,
                     np.where(terminal <= HORIZON, TERMINAL, CENSORED))
    destination = np.where(event == EXIT, future[np.arange(len(first)), first], -1)
    duration = np.minimum(np.minimum(exit_step, terminal), HORIZON)
    np.testing.assert_array_equal(history[::2], history[1::2])
    return history, source, keys, destination, duration, event, rewards


def dynamics_inputs(descriptor, action, center, scale):
    z = (descriptor - center) / scale
    signed = (2.0 * action - 1.0)[:, None]
    return np.column_stack((np.ones(len(z)), z, signed, z * signed))


def fit_dynamics(data):
    """Learn the next observation from causal history and the applied action."""
    traces = data[0].reshape(-1, *data[0].shape[2:])
    history = traces[:, :HISTORY]
    descriptor = describe(history)
    center, scale = descriptor.mean(axis=0), descriptor.std(axis=0).clip(1e-5)
    action = np.arange(len(history)) % 2
    inputs = dynamics_inputs(descriptor, action, center, scale)
    delta = traces[:, HISTORY] - history[:, -1]
    coef = np.linalg.solve(inputs.T @ inputs + np.eye(inputs.shape[1]), inputs.T @ delta)
    return center, scale, coef


def features(history, dynamics):
    before = describe(history)
    center, scale, coef = dynamics
    action = np.arange(len(history)) % 2
    prediction = history[:, -1] + dynamics_inputs(before, action, center, scale) @ coef
    shifted = np.concatenate((history[:, 1:], prediction[:, None, :]), axis=1)
    return before, describe(shifted)


def target_values(source, target, rewards, width):
    """Fit return after the prediction window, using training pairs only."""
    shape = (N_LEAVES, width)
    counts, totals = np.zeros(shape), np.zeros(shape)
    late = rewards[:, :, HORIZON:].sum(axis=-1).ravel()
    np.add.at(counts, (source, target), 1)
    np.add.at(totals, (source, target), late)
    mean = totals.sum(axis=1, keepdims=True) / np.maximum(1, counts.sum(axis=1, keepdims=True))
    return (totals + 32.0 * mean) / (counts + 32.0)


def paired_rank(predicted, realized):
    comparable = np.abs(realized) > 1e-9
    separates = comparable & (np.abs(predicted) > 1e-9)
    credit = np.where(separates, np.sign(predicted) == np.sign(realized), 0.5)
    return {
        "non_tied_actual_pairs": int(comparable.sum()),
        "separated_pairs": int(separates.sum()),
        "accuracy_with_prediction_ties_at_half": (
            block_interval(credit[comparable], np.flatnonzero(comparable))
            if comparable.any() else None
        ),
    }


def evaluate(data, summary, readout, kernel, dynamics, train, values):
    history, source, keys, dest, duration, event, rewards = outcome_rows(data, summary)
    target = readout.outcome(dest, duration, event, HORIZON)
    prior = readout.probabilities(keys, HORIZON)
    base = np.log(np.maximum(prior, 1e-12))
    before, after = features(history, dynamics)
    state_logits = base + residual(train["before"], {"held": before}, train["prior"], train["target"])["held"]
    action_logits = base + residual(train["after"], {"held": after}, train["prior"], train["target"])["held"]
    counts = []
    for index, leaf in enumerate(source):
        estimate = kernel.predict(int(leaf), (index % 2,), HORIZON)
        combined = readout.with_action(estimate, prior[index])
        counts.append(prior[index] if combined is None else combined)
    count_logits = np.log(np.maximum(np.stack(counts), 1e-12))
    branch_ids = np.repeat(np.arange(len(rewards)), 2)
    losses = {name: log_loss(logits, target) for name, logits in (
        ("summary", base), ("count_action", count_logits),
        ("state_residual", state_logits), ("action_residual", action_logits),
    )}
    actual_late = rewards[:, :, HORIZON:].sum(axis=-1)
    reward_gap = actual_late[:, 1] - actual_late[:, 0]
    local = rewards[:, :, :LOCAL].sum(axis=-1).argmax(axis=-1)
    total = rewards.sum(axis=-1)
    indices = np.arange(len(local))
    action_only = int(np.argmax(train["action_only_mean_return"]))
    action_only_total = total[:, action_only]
    prediction = {}
    choices = {}
    for name, logits in (("count_action", count_logits), ("action_residual", action_logits)):
        distributions = probabilities(logits)
        scores = (distributions * values[source]).sum(axis=1).reshape(-1, 2)
        gap = scores[:, 1] - scores[:, 0]
        chosen = np.where(np.abs(gap) <= 1e-9, local, (gap > 0).astype(int))
        choices[name] = chosen
        prediction[name] = {
            "mean_l1_between_branches": float(np.abs(distributions[1::2] - distributions[::2]).sum(axis=1).mean()),
            "late_return_ranking": paired_rank(gap, reward_gap),
            "choice_counts": np.bincount(chosen, minlength=2).tolist(),
            "different_from_observed_first8_choice": int(np.count_nonzero(chosen != local)),
            "return_gain_64_vs_observed_first8_choice": block_interval(
                total[indices, chosen] - total[indices, local], indices),
            "return_gain_64_vs_action_only": block_interval(total[indices, chosen] - action_only_total, indices),
        }
    prediction["action_only"] = {
        "choice": action_only,
        "late_return_ranking": paired_rank(np.full(len(indices), 2 * action_only - 1), reward_gap),
        "return_gain_64_vs_observed_first8_choice": block_interval(action_only_total - total[indices, local], indices),
    }
    return {
        "paired_origins": len(rewards),
        "nll": {name: block_interval(loss, branch_ids) for name, loss in losses.items()},
        "action_gain_over_state_residual": block_interval(losses["state_residual"] - losses["action_residual"], branch_ids),
        "action_gain_over_summary": block_interval(losses["summary"] - losses["action_residual"], branch_ids),
        "action_residual_minus_count_return_64": block_interval(
            total[indices, choices["action_residual"]] - total[indices, choices["count_action"]], indices),
        "prediction": prediction,
    }


def main():
    behavior = calibrate_behavior(50_000)
    print("COLLECT dynamics", flush=True)
    dynamics = fit_dynamics(collect(100_000, 1600, behavior, GRAVITY))
    print("COLLECT readout", flush=True)
    data = collect(200_000, 1600, behavior, GRAVITY)
    history = data[0][:, 0, :HISTORY]
    encoder = StageEncoder().fit(describe(history), N_LEAVES)
    summary = StageSummarizer(encoder, window=WINDOW, recent=RECENT, stride=STRIDE,
                              older_window=HISTORY - WINDOW, n_older=8).fit_older(history)
    history, source, keys, dest, duration, event, rewards = outcome_rows(data, summary)
    readout = StageSummaryExitReadout(N_LEAVES, (HORIZON,)).fit(keys, dest, duration, event)
    actions = (np.arange(len(source)) % 2)[:, None]
    kernel = StageExitKernel(N_LEAVES, 2, max_prefix=1, max_window=HORIZON).fit(
        source, actions, np.repeat(np.arange(len(rewards)), 2), dest, duration, event,
    )
    prior = np.log(np.maximum(readout.probabilities(keys, HORIZON), 1e-12))
    target = readout.outcome(dest, duration, event, HORIZON)
    before, after = features(history, dynamics)
    train = {
        "before": before, "after": after, "prior": prior, "target": target,
        "action_only_mean_return": rewards[:, :, HORIZON:].sum(axis=-1).mean(axis=0),
    }
    values = target_values(source, target, rewards, prior.shape[1])
    report = {
        "horizon_after_effect": HORIZON,
        "lag": LAG,
        "readout_training_pairs": len(rewards),
        "control_state": "raw observation summary advanced by a trained linear observation model",
        "evaluation": {},
    }
    for name, seed, gravity in (("nominal", 300_000, GRAVITY), ("changed_gravity", 400_000, GRAVITY * 1.12)):
        result = evaluate(collect(seed, 600, behavior, gravity), summary, readout, kernel, dynamics, train, values)
        report["evaluation"][name] = result
        print(name, json.dumps(result), flush=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
