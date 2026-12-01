"""Test a continuous state learner on realized, delay-aligned Flappy replay."""

import gzip
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy

from diagnose_stage_baselines import block_interval
from diagnose_stage_residual import checkpoints, design, log_loss, projection
from eval_future_observation_control import fit, forward
from eval_future_observation_training import ROOT, np
from multiscale_stage_model import StageEncoder, stage_descriptors

sys.path.insert(0, str(ROOT / "probes"))
from flappy_replay_check import LAG, REPLAY, TRAINED, _eval_clone, _warm_agent_readout_cache, episode, replay_seed


SOURCE = ROOT / "results/flappy_replay_check/phase17_short"
OUT = SOURCE / "interval_learning"
FITTING = tuple(range(235, 241))
HOLDOUT = tuple(range(310, 326))
STEPS = 32
STRIDE = 4
SHORT = 16
SPANS = ((1, 16), (17, 32))
WINDOW = 16
LEAVES = 16
WEIGHT = 0.5
UPDATES = 400
MODEL_SEEDS = (514, 515)


def realized_trace(world, rows):
    observations = np.asarray([row["obs"] for row in rows], dtype=np.float32)
    after = np.asarray([row["next_obs"] for row in rows], dtype=np.float32)
    history = np.asarray([row["history"] for row in rows], dtype=np.int32)
    np.testing.assert_array_equal(observations[1:], after[:-1])
    applied = history[:, LAG]
    np.testing.assert_array_equal(applied, np.pad(history[:, 0], (LAG, 0))[:len(applied)])
    return world, np.concatenate((observations, after[-1:])), applied


def collect(seed, historical, cap):
    train = []
    regenerated = replay_seed(seed, cap, None, capture=lambda world, rows: train.append(realized_trace(world, rows)))
    if regenerated["replay"] != historical["replay"] or len(train) != len(REPLAY):
        raise RuntimeError(f"seed {seed} did not reproduce the historical replay")
    with gzip.open(SOURCE / historical["checkpoint"], "rb") as stream:
        policy = pickle.load(stream)
    with open(policy["base_model"], "rb") as stream:
        agent = _eval_clone(pickle.load(stream)["agent"])
    agent.online_feature_learner = None
    agent.prediction_branch = None
    _warm_agent_readout_cache(agent)
    splits = {"train": train}
    for name, worlds in (("fit", FITTING), ("held", HOLDOUT)):
        traces = []
        for world in worlds:
            _, rows = episode(seed, world, cap, policy["world"], agent, policy["regime"], policy["demand"],
                              deepcopy(policy["controller"]), replay_id=world)
            traces.append(realized_trace(world, rows))
        splits[name] = traces
    print("TRACES", seed, {name: sum(len(action) for _, _, action in traces) for name, traces in splits.items()}, flush=True)
    return seed, splits


def load_traces():
    cache = OUT / "traces.pkl.gz"
    if cache.is_file():
        with gzip.open(cache, "rb") as stream:
            return pickle.load(stream)
    original = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    historical = {row["seed"]: row for row in original["seeds"]}
    combined = {name: [] for name in ("train", "fit", "held")}
    with ThreadPoolExecutor(max_workers=len(TRAINED)) as pool:
        tasks = [pool.submit(collect, seed, historical[seed], original["cap"]) for seed in TRAINED]
        for seed, splits in sorted(future.result() for future in as_completed(tasks)):
            for name, rows in splits.items():
                combined[name].extend((seed, *row) for row in rows)
    with gzip.open(cache, "wb", compresslevel=1) as stream:
        pickle.dump(combined, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return combined


def sample(traces, maximum, center, scale):
    width = STEPS + maximum
    observations, actions, world_ids = [], [], []
    for _, world, obs, applied in traces:
        for start in range(0, len(obs) - width + 1, 16):
            observations.append(obs[start:start + width])
            actions.append(applied[start:start + STEPS])
            world_ids.append(world)
    raw = np.asarray(observations, dtype=np.float32)
    normalized = ((raw - center) / scale).transpose(1, 0, 2)
    indexed_actions = np.eye(2, dtype=np.float32)[np.asarray(actions).T]
    inputs = np.concatenate((normalized[:STEPS], indexed_actions), axis=-1)
    return inputs, normalized, raw, np.asarray(world_ids)


def interval_targets(observations):
    cumulative = np.pad(np.cumsum(observations, axis=0, dtype=np.float32), ((1, 0), (0, 0), (0, 0)))
    return np.concatenate([(cumulative[last + 1:last + 1 + STEPS] - cumulative[first:first + STEPS]) / (last - first + 1)
                           for first, last in SPANS], axis=-1)


def stage_labels(fitting, held):
    def descriptors(raw):
        return stage_descriptors(raw, window=WINDOW, recent=4, stride=STRIDE)

    ends, _, fit = descriptors(fitting)
    _, _, test = descriptors(held)
    encoder = StageEncoder().fit(fit.reshape(-1, fit.shape[-1]), LEAVES)
    origin = int(np.flatnonzero(ends == STEPS - 1)[0])
    result = {}
    leaves = {name: encoder.encode(rows) for name, rows in (("fit", fit), ("held", test))}
    for _, h in SPANS:
        for task in ("fixed", "exit"):
            labels = {}
            for name, value in leaves.items():
                future = value[:, origin + 1:origin + 1 + h // STRIDE]
                if task == "fixed":
                    labels[name] = future[:, -1]
                else:
                    changed = future != value[:, origin, None]
                    choice = future[np.arange(len(future)), changed.argmax(axis=1)]
                    labels[name] = np.where(changed.any(axis=1), choice, LEAVES)
            width = LEAVES + (task == "exit")
            counts = np.full((LEAVES, width), 0.5)
            np.add.at(counts, (leaves["fit"][:, origin], labels["fit"]), 1)
            log_prior = np.log(counts / counts.sum(axis=1, keepdims=True))
            result[task, h] = labels, {name: log_prior[value[:, origin]] for name, value in leaves.items()}
    return result


def read_states(model, inputs):
    return np.concatenate([forward(model, inputs[:, start:start + 64])[0][-1]
                           for start in range(0, inputs.shape[1], 64)])


def stage_loss(model, fitting, held, labels):
    losses = {}
    for history, length in (("full", STEPS), ("short", SHORT)):
        rows = {"fit": read_states(model, fitting[-length:]), "held": read_states(model, held[-length:])}
        inputs = {name: design(values, 8) for name, values in projection(rows["fit"], rows).items()}
        for key, (target, prior) in labels.items():
            steps = checkpoints(inputs["fit"], prior["fit"], target["fit"], 0.01)
            coef = next(weights for step, weights in steps if step == 16)
            losses.setdefault(key, {})[history] = log_loss(prior["held"] + inputs["held"] @ coef, target["held"])
    return losses


def pair(before, after, worlds):
    return {"probe": block_interval(before, worlds), "joint": block_interval(after, worlds),
            "gain": block_interval(before - after, worlds)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_traces()
    native = np.concatenate([obs for _, _, obs, _ in data["train"]])
    center, scale = native.mean(axis=0), native.std(axis=0).clip(1e-5)
    train = sample(data["train"], 32, center, scale)
    fitting = sample(data["fit"], 32, center, scale)
    held = sample(data["held"], 32, center, scale)
    one = sample(data["held"], 1, center, scale)
    targets = interval_targets(train[1])
    targets -= targets.mean(axis=(0, 1))
    targets /= targets.std(axis=(0, 1)).clip(1e-4)
    labels = stage_labels(fitting[2], held[2])
    report = {"lag": LAG, "replay_worlds": REPLAY, "probe_fit_worlds": FITTING, "holdout_worlds": HOLDOUT,
              "weight": WEIGHT, "spans": SPANS, "updates": UPDATES, "full_history": STEPS, "short_history": SHORT,
              "frames": {name: sum(len(action) for _, _, _, action in rows) for name, rows in data.items()},
              "origins": {"train": len(train[3]), "probe_fit": len(fitting[3]), "stage": len(held[3]), "one_step": len(one[3])},
              "models": {}}
    for seed in MODEL_SEEDS:
        scores = {}
        for name, update in (("probe", False), ("joint", True)):
            model = fit(train[0], train[1], update, UPDATES, WEIGHT, seed, future_targets=targets)
            one_error = (read_states(model, one[0]) @ model.W_out_ - one[1][STEPS]) ** 2
            scores[name] = one_error.mean(axis=1), stage_loss(model, fitting[0], held[0], labels)
            print("FITTED", seed, name, flush=True)
        probe_one, probe_stage = scores["probe"]
        joint_one, joint_stage = scores["joint"]
        stage = {}
        for task, horizon in labels:
            probe, joint = probe_stage[task, horizon], joint_stage[task, horizon]
            row = {name: pair(probe[name], joint[name], held[3]) for name in probe}
            row["extra_history_gain"] = block_interval(
                (joint["short"] - joint["full"]) - (probe["short"] - probe["full"]), held[3])
            stage[f"{task}_{horizon}"] = row
        report["models"][str(seed)] = {"one_step_mse": pair(probe_one, joint_one, one[3]), "stage_nll": stage}
    path = OUT / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
