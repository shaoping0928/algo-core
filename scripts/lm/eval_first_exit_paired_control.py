"""Probe first-action values on matched delayed-control branches."""

import json
from copy import deepcopy

from eval_multiscale_stage_16m import BASE, np
from eval_multiscale_stage_control import calibrate_behavior
from flappy import GRAVITY
from latent_world import latent
from multiscale_stage_model import StageEncoder, stage_descriptors
from stage_exit_kernel import CENSORED, EXIT, TERMINAL, StageExitKernel
from stage_summary import StageSummarizer, StageSummaryExitReadout


LAG = 2
HISTORY = 32
WINDOW = 16
RECENT = 4
STRIDE = 4
HORIZON = 32
LOCAL = 8
OUT = BASE / "multiscale_stage_16m/sibling_value/paired_control.json"


def pair(seed, mixtures, physics):
    rng = np.random.default_rng(seed)
    env = latent[LAG](seed, gravity=physics)
    probability = mixtures[rng.integers(len(mixtures)), 1]
    # Fix all future issued actions before trying either first action.
    actions = (rng.random(HISTORY + 2 * HORIZON) < probability).astype(int)
    history = [env.obs()]
    for action in actions[:HISTORY - LAG - 1]:
        obs, _, done = env.step(action)
        if done:
            return None
        history.append(obs)
    trials, rewards, stops = [], [], []
    for candidate in (0, 1):
        branch = deepcopy(env)
        branch_history = list(history)
        issued = np.r_[candidate, actions[HISTORY - LAG - 1:]]
        score = np.zeros(2 * HORIZON)
        trace = []
        stop = 2 * HORIZON + 1
        for t, action in enumerate(issued[:LAG + 2 * HORIZON]):
            obs, reward, done = branch.step(action)
            if t < LAG:
                if done:
                    return None
                branch_history.append(obs)
                continue
            effective = t - LAG
            score[effective] = reward
            trace.append(obs)
            if done:
                stop = effective + 1
                break
        trace.extend([trace[-1]] * (2 * HORIZON - len(trace)))
        trials.append(branch_history + trace)
        rewards.append(score)
        stops.append(stop)
    np.testing.assert_array_equal(trials[0][:HISTORY], trials[1][:HISTORY])
    return trials, rewards, stops, (0, 1)


def collect(first_seed, n, mixtures, physics):
    found = [row for seed in range(first_seed, first_seed + n)
             if (row := pair(seed, mixtures, physics)) is not None]
    return tuple(np.asarray(column) for column in zip(*found))


def encode(data, summarizer):
    traces, rewards, terminal = data[:3]
    blocks = traces.reshape(-1, *traces.shape[2:])
    summary = summarizer.summarize(blocks)
    origin = (HISTORY - WINDOW) // STRIDE
    source = summary.leaf[:, origin]
    assert np.array_equal(source[::2], source[1::2])
    keys = summary.keys(summarizer.n_leaves, summarizer.n_older)[:, origin]
    future = summary.leaf[:, origin + 1:origin + 1 + HORIZON // STRIDE]
    change = future != source[:, None]
    exit_step = np.where(change.any(axis=1), (change.argmax(axis=1) + 1) * STRIDE, HORIZON + 1)
    terminal = terminal.ravel()
    duration = np.minimum(np.minimum(exit_step, terminal), HORIZON)
    event = np.where((exit_step < terminal) & (exit_step <= HORIZON), EXIT,
                     np.where(terminal <= HORIZON, TERMINAL, CENSORED))
    destination = np.where(event == EXIT, future[np.arange(len(future)), change.argmax(axis=1)], -1)
    reward = rewards.reshape(-1, 2 * HORIZON)
    cumulative = np.pad(np.cumsum(reward, axis=1), ((0, 0), (1, 0)))
    strict = (cumulative[np.arange(len(duration)), duration + HORIZON]
              - cumulative[np.arange(len(duration)), duration]) / HORIZON
    return source, keys, duration, event, destination, strict, rewards


def fit_values(readout, source, dest, duration, event, strict):
    outcome = readout.outcome(dest, duration, event, HORIZON)
    shape = (readout.n_destinations, readout.unknown + 1)
    counts = np.zeros(shape)
    sums = np.zeros(shape)
    np.add.at(counts, (source, outcome), 1)
    np.add.at(sums, (source, outcome), strict)
    baseline = sums.sum(axis=1, keepdims=True) / np.maximum(1, counts.sum(axis=1, keepdims=True))
    return (sums - counts * baseline) / (counts + 32.0)


def evaluate(data, summarizer, model, readout, values):
    source, keys, duration, event, dest, _, rewards = encode(data, summarizer)
    prior = readout.probabilities(keys, HORIZON)
    target = readout.outcome(dest, duration, event, HORIZON)
    guesses = np.zeros(len(source))
    before, after = [], []
    for i, s in enumerate(source):
        estimate = model.predict(int(s), (i % 2,), HORIZON)
        probabilities = readout.with_action(estimate, prior[i])
        if probabilities is not None:
            guesses[i] = (probabilities - prior[i]) @ values[s]
            before.append(-np.log(max(1e-8, prior[i, target[i]])))
            after.append(-np.log(max(1e-8, probabilities[target[i]])))
    local = rewards[:, :, :LOCAL].sum(axis=2) / LOCAL
    unsteered = local.argmax(axis=1)
    guided = (local + 0.5 * guesses.reshape(-1, 2)).argmax(axis=1)
    outcome = rewards.sum(axis=2)
    index = np.arange(len(guided))
    baseline, adjusted = outcome[index, unsteered], outcome[index, guided]
    delta = adjusted - baseline
    samples = np.random.default_rng(19).choice(delta, size=(1000, len(delta)), replace=True).mean(axis=1)
    return {"paired_origins": len(index), "supported_branches": len(before), "total_branches": len(source),
            "state_only_nll": float(np.mean(before)), "action_nll": float(np.mean(after)),
            "changed": int(np.count_nonzero(guided != unsteered)), "better": int((delta > 0).sum()),
            "worse": int((delta < 0).sum()), "baseline_return": float(baseline.mean()),
            "guided_return": float(adjusted.mean()),
            "return_delta_ci": np.quantile(samples, [0.025, 0.975]).tolist()}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    mixtures = calibrate_behavior(50_000)
    train = collect(100_000, 1600, mixtures, GRAVITY)
    origin_histories = train[0][:, 0, :HISTORY]
    _, _, features = stage_descriptors(origin_histories, window=WINDOW, recent=RECENT, stride=STRIDE)
    encoder = StageEncoder().fit(features.reshape(-1, features.shape[-1]), 16)
    summarizer = StageSummarizer(encoder, window=WINDOW, recent=RECENT, stride=STRIDE,
                                 older_window=HISTORY - WINDOW, n_older=8).fit_older(origin_histories)
    source, keys, duration, event, dest, strict, _ = encode(train, summarizer)
    actions = np.tile([[0], [1]], (len(source) // 2, 1))
    model = StageExitKernel(16, 2, max_prefix=1, max_window=HORIZON).fit(
        source, actions, np.repeat(np.arange(len(source) // 2), 2), dest, duration, event,
    )
    readout = StageSummaryExitReadout(16, (HORIZON,)).fit(keys, dest, duration, event)
    values = fit_values(readout, source, dest, duration, event, strict)
    report = {"issued_action_lag": LAG, "comparison_steps_after_effect": 2 * HORIZON,
              "training_pairs": len(actions) // 2, "development": {}}
    for name, seed, physics in (("nominal", 300_000, GRAVITY), ("changed_gravity", 400_000, GRAVITY * 1.12)):
        result = evaluate(collect(seed, 600, mixtures, physics), summarizer, model, readout, values)
        report["development"][name] = result
        print(name, json.dumps(result), flush=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
