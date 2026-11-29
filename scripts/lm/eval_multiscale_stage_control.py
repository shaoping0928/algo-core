"""Run the same representation and action prediction gates on delayed control."""

import argparse
import json

from eval_multiscale_stage_16m import BASE, HORIZONS, OFFSETS, STATES, STRIDE, metrics, np
from latent_world import latent
from multiscale_stage_model import (
    StageEncoder, StageActionForecast, pool_stage_successors, stage_descriptors,
)

OUT = BASE / "multiscale_stage_16m"
CAP = 320
TERMINAL = STATES
N = STATES + 1


def trace_episode(seed, frequencies, rng):
    world = latent[2](seed)
    world.max_t = CAP
    observations, actions, total = [], [], 0.0
    for _ in range(CAP):
        action = int(rng.choice(len(frequencies), p=frequencies))
        observations.append(world.obs())
        actions.append(action)
        _, reward, done = world.step(action)
        total += reward
        if done:
            break
    return observations, actions, total


def calibrate_behavior(seed):
    """Select exploratory action mixtures using only realized episode return."""
    rng = np.random.default_rng(seed)
    policies = rng.dirichlet((1.0, 1.0), size=128)
    values = [np.mean([trace_episode(seed + i, policy, rng)[2] for i in range(12)])
              for policy in policies]
    return policies[np.argsort(values)[-12:]]


def collect(start_seed, episodes, mixtures):
    """Collect raw observations and discrete actions under randomized behavior."""
    rng = np.random.default_rng(start_seed)
    for seed in range(start_seed, start_seed + episodes):
        if mixtures is not None and rng.random() < 0.85:
            frequencies = mixtures[rng.integers(len(mixtures))]
        else:
            frequencies = rng.dirichlet((1.0, 1.0))
        observations, actions, _ = trace_episode(seed, frequencies, rng)
        ends, recent, full = stage_descriptors(np.asarray(observations)[None, :, :])
        if len(ends):
            yield np.asarray(actions)[ends], recent[0], full[0], len(actions) < CAP


def encoded(episodes, short, full):
    return [(actions, short.encode(recent), full.encode(desc), terminal)
            for actions, recent, desc, terminal in episodes]


def events(episodes, offset):
    for actions, recent, states, terminal in episodes:
        count = len(states)
        for origin in range(count):
            target = origin + offset
            if target < count or terminal:
                yield recent[origin], states[origin], actions[origin], states[target] if target < count else TERMINAL


def arrays(episodes, offset):
    rows = np.asarray(list(events(episodes, offset)), dtype=np.int64)
    return rows.T


def count(episodes, index):
    result = []
    for offset in OFFSETS:
        rows = arrays(episodes, offset)
        result.append(np.bincount(rows[index] * N + rows[3], minlength=N * N).reshape(N, N))
    return np.stack(result)


def action_nll(forecast, rows, settings):
    _, source, action, target = rows
    parent = forecast.parent[target]
    indices = np.arange(len(source))

    def score(prob):
        return {"parent": float(-np.log((prob @ forecast.membership)[indices, parent]).mean()),
                "leaf": float(-np.log(prob[indices, target]).mean())}

    return {"n": len(source), "state_only": score(forecast.state_prob[source]),
            **{key: score(forecast.probabilities(source, action, *setting)) for key, setting in settings.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapt-exploration", action="store_true")
    args = parser.parse_args()
    mixtures = calibrate_behavior(50_000) if args.adapt_exploration else None
    raw_train = list(collect(100_000, 6_000, mixtures))
    recent = np.concatenate([item[1] for item in raw_train])
    full = np.concatenate([item[2] for item in raw_train])
    short_encoder = StageEncoder().fit(recent, STATES)
    encoder = StageEncoder().fit(full, STATES)
    train = encoded(raw_train, short_encoder, encoder)
    calibration = encoded(collect(200_000, 2_000, mixtures), short_encoder, encoder)
    development = [encoded(collect(seed, 2_000, mixtures), short_encoder, encoder)
                   for seed in (300_000, 400_000)]
    fine_counts = count(train, 1)
    recent_counts = count(train, 0)
    # Terminal is a realized outcome. It cannot be a source, so it does not merge.
    mapping, merges = pool_stage_successors(fine_counts, count(calibration, 1))
    held_out = [metrics(fine_counts, recent_counts, count(split, 1), count(split, 0), mapping)
                for split in development]
    report = {"lag": 2, "horizons": HORIZONS, "terminal": TERMINAL,
              "behavior_mixtures": mixtures.tolist() if mixtures is not None else None,
              "n_train_with_full_history": len(train), "merges": merges,
              "stage_development": held_out}
    stage_gate = bool(merges) and all(
        np.all(np.asarray(row["fine_from_parent"]) - row["fine_from_leaf"] <= 0.01)
        and row["fine_from_leaf"][1] < row["fine_from_recent_only"][1]
        and row["parent_from_parent"][1] < row["parent_unconditional"][1] for row in held_out
    )
    report["stage_gate"] = bool(stage_gate)
    print("STAGES", json.dumps(report), flush=True)
    if stage_gate:
        _, source, action, target = arrays(train, OFFSETS[1])
        sparse = np.bincount((source * 2 + action) * N + target, minlength=2 * N * N).reshape(N, 2, N)
        forecast = StageActionForecast(fine_counts[1], mapping, sparse)
        settings = {f"{kind}_{w}": (w, w if kind == "parent" else None)
                    for kind in ("leaf", "parent") for w in (32.0, 128.0, 512.0, 2048.0)}
        cal = action_nll(forecast, arrays(calibration, OFFSETS[1]), settings)
        chosen = min(settings, key=lambda name: cal[name]["parent"])
        action_dev = [action_nll(forecast, arrays(split, OFFSETS[1]), {chosen: settings[chosen]})
                      for split in development]
        report["selected_action_setting"] = chosen
        report["action_development"] = action_dev
        report["action_gate"] = all(row[chosen][field] < row["state_only"][field]
                                    for row in action_dev for field in ("parent", "leaf"))
    filename = "delayed_control_adapted.json" if args.adapt_exploration else "delayed_control_report.json"
    (OUT / filename).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
