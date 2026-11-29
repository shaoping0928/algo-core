"""Audit persistent goals, then candidate-conditioned forecasts on frozen stages."""

import argparse
import gzip
import json
import pickle

from eval_multiscale_stage_16m import (
    BASE, CALIBRATION, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, STRIDE, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice, summaries, CHUNK_BLOCKS,
)
from multiscale_stage_model import PersistentStageGoal, StageActionForecast

HORIZON = 32
SHIFT = HORIZON // STRIDE


def events(ids, embeddings, encoder):
    states = []
    for i in range(0, len(ids), CHUNK_BLOCKS * WIDTH):
        _, _, descriptors = summaries(ids[i:i + CHUNK_BLOCKS * WIDTH], embeddings)
        states.append(encoder.encode(descriptors))
    states = np.concatenate(states)
    # Descriptors end at indices 31, 39, ...; the aligned action is the next symbol.
    actions = ids.reshape(-1, WIDTH)[:, 32::STRIDE]
    return states, actions


def evaluate_goals(states, membership, state_prob, ratio):
    mapping = membership.argmax(axis=1)
    forecasts = state_prob @ membership
    decisions = switches = hit = exact = multi_child = 0
    for row in states:
        tracker = PersistentStageGoal(evidence_ratio=ratio)
        parents = mapping[row]
        last_source = last_target = None
        for t, state in enumerate(row[:-SHIFT]):
            source = int(parents[t])
            target = tracker.advance(source, forecasts[state])
            if target is not None:
                decisions += 1
                switches += last_source == source and last_target is not None and last_target != target
                hit += bool((parents[t + 1:t + 1 + SHIFT] == target).any())
                exact += parents[t + SHIFT] == target
                multi_child += membership[:, target].sum() > 1
            last_source, last_target = source, target
    return {"n": decisions, "same_parent_switches": int(switches),
            "target_reached_within_horizon": float(hit / decisions),
            "exact_horizon_hit_rate": float(exact / decisions),
            "multi_child_goal_fraction": float(multi_child / decisions)}


def counts_with_actions(states, actions, n_states, n_actions):
    source = states[:, :-SHIFT]
    key = (source * n_actions + actions[:, :source.shape[1]]) * n_states + states[:, SHIFT:]
    return np.bincount(key.ravel(), minlength=n_states * n_actions * n_states).reshape(
        n_states, n_actions, n_states,
    )


def assess(forecast, data, settings):
    states, actions = data
    source = states[:, :-SHIFT].ravel()
    target = states[:, SHIFT:].ravel()
    action = actions[:, :states.shape[1] - SHIFT].ravel()
    mapping = forecast.parent
    number = np.arange(len(source))

    def measure(p):
        parent_p = (p @ forecast.membership)[number, mapping[target]]
        return {"parent": float(-np.log(parent_p).mean()),
                "leaf": float(-np.log(p[number, target]).mean())}

    return {"n": len(source), "state_only": measure(forecast.state_prob[source]),
            **{name: measure(forecast.probabilities(source, action, *strengths))
               for name, strengths in settings.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-m", type=int, choices=(16, 32), default=16)
    args = parser.parse_args()
    out = BASE / f"multiscale_stage_{args.train_m}m"
    stage_report = json.loads((out / "stage_report.json").read_text(encoding="utf-8"))
    if not stage_report["stage_gate"]:
        raise SystemExit("Stage representation gate did not pass")
    with gzip.open(out / "stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    embeddings = bundle.stage_model.feature_map.embeddings_
    mapping = stage["parent"]
    membership = np.eye(int(mapping.max()) + 1)[mapping]
    fine = stage["counts"][stage_report["horizons"].index(HORIZON)]
    state_prob = (fine + 0.5) / (fine + 0.5).sum(axis=1, keepdims=True)
    dev = {offset: events(encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS)),
                          embeddings, stage["encoder"]) for offset in DEVELOPMENT}
    goals = {}
    for offset, (states, _) in dev.items():
        goals[offset] = {
            "reselect": evaluate_goals(states, membership, state_prob, 1.0),
            "hold": evaluate_goals(states, membership, state_prob, 2.0),
        }
        print("GOALS", offset, json.dumps(goals[offset]), flush=True)
    goal_gate = all(
        g["hold"]["same_parent_switches"] <= g["reselect"]["same_parent_switches"]
        and g["hold"]["target_reached_within_horizon"] >= g["reselect"]["target_reached_within_horizon"] - 0.01
        for g in goals.values()
    )
    report = {"horizon": HORIZON, "goals": goals, "goal_gate": bool(goal_gate)}
    (out / "goal_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("GOAL_GATE", goal_gate, flush=True)
    if not goal_gate:
        return
    train_ids = encode(bundle, read_slice(CORPUS, 0, args.train_m * 1_000_000))
    train_states, train_actions = events(train_ids, embeddings, stage["encoder"])
    counts = counts_with_actions(train_states, train_actions, len(mapping), len(embeddings))
    forecast = StageActionForecast(fine, mapping, counts)
    settings = {f"{kind}_{weight}": (weight, weight if kind == "parent" else None)
                for kind in ("leaf", "parent") for weight in (32.0, 128.0, 512.0, 2048.0)}
    calibration = events(encode(bundle, read_slice(CORPUS, CALIBRATION, EVAL_CHARS)),
                         embeddings, stage["encoder"])
    calibration_scores = assess(forecast, calibration, settings)
    selected = min(settings, key=lambda option: calibration_scores[option]["parent"])
    held_out = {offset: assess(forecast, data, {selected: settings[selected]})
                for offset, data in dev.items()}
    action_gate = all(row[selected]["parent"] < row["state_only"]["parent"]
                      and row[selected]["leaf"] < row["state_only"]["leaf"] for row in held_out.values())
    action = {"selected": selected, "strengths": settings[selected], "calibration": calibration_scores,
              "development": held_out, "action_gate": bool(action_gate)}
    (out / "action_report.json").write_text(json.dumps(action, indent=2, allow_nan=False), encoding="utf-8")
    print("ACTIONS", json.dumps(action), flush=True)
    if action_gate:
        with gzip.open(out / "action_model.pkl.gz", "wb") as stream:
            pickle.dump((forecast, settings[selected]), stream, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
