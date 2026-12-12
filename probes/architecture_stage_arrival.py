"""Frozen first-exit audit. Never use realized boundaries to select an action."""
import json
from pathlib import Path

import numpy as np

from probes.architecture_stage_audit import _train
from probes.architecture_stage_forks import compare


def training_examples(bridge, replay, horizon):
    episodes = {}
    for row in replay:
        episodes.setdefault(row.episode, []).append(row)
    paths = [sorted(episodes[k], key=lambda r: r.step) for k in sorted(episodes)]
    examples = []
    for seg in bridge.memory.segments:
        if not seg.reached or not seg.arrival:
            continue
        path = paths[seg.trajectory_index]
        tail = path[seg.stop:seg.stop + horizon]
        if len(tail) < horizon and not path[-1].signal.done:
            continue
        n = bridge._obs_dim
        end = path[seg.stop - 1]
        assert np.allclose(end.next_obs, seg.arrival[:n])
        examples.append(dict(source=seg.source, target=seg.key_signal,
                             duration=seg.support, entry=seg.entry[:n],
                             before=np.asarray(end.obs).tolist(), arrival=seg.arrival[:n],
                             crossing_delta=seg.crossing_delta[:n],
                             follow_return=sum(float(r.signal.dopamine - r.signal.pain) for r in tail)))
    return examples


def collect(seeds, output, horizon=64, *, capture_paths=False):
    replay = []
    system, bridge, _, _ = _train("gated", replay_out=replay)
    data = dict(horizon=horizon, train=training_examples(bridge, replay, horizon), rows=[])
    bridge.split_credit = True
    system.planner.stage_bonus_weight = 0.
    system.collect_round(500)
    system.planner.stage_bonus_weight = .05
    frozen = bridge.diagnostics()
    output.parent.mkdir(exist_ok=True)
    for seed in seeds:
        row = compare(system, seed, "repeat", horizon, capture_arrivals=True, capture_paths=capture_paths)
        assert bridge.diagnostics() == frozen
        data["rows"].append(row)
        output.write_text(json.dumps(data), encoding="utf8")
        print(seed, row["frames"], len(row["events"]), flush=True)
    return data


FEATURES = {
    "edge": (), "duration": ("duration",), "before": ("before",),
    "arrival": ("arrival",), "arrival_no_clock": ("arrival",),
    "motion": ("arrival", "crossing_delta"),
    "path": ("entry", "duration", "arrival", "crossing_delta"),
    "motion_raw": ("arrival", "crossing_delta"),
}


def forecast(train, test, fields, *, scale_motion=True, omit_clock=False):
    """Fixed ridge penalty, training-only normalization. No action labels."""
    y = np.array([row["follow_return"] for row in train])
    if not fields:
        return np.full(len(test), y.mean())

    def matrix(rows):
        return np.array([np.hstack([row[k] for k in fields]) for row in rows])

    x = matrix(train)
    if omit_clock:
        # Identify constant positive increments using training cuts only.
        delta = np.array([r["crossing_delta"] for r in train])
        keep = ~((np.ptp(delta, axis=0) == 0) & (delta[0] > 0))
        return _ridge(x[:, keep], matrix(test)[:, keep], y)
    return _ridge(x, matrix(test), y, train if scale_motion and fields[-1] == "crossing_delta" else None)


def _ridge(x, query, y, motion_rows=None):
    mu, sd = x.mean(axis=0), x.std(axis=0)
    if motion_rows is not None:
        # A nearly constant difference can be float32 roundoff. Bound its
        # scale by the training spread of the underlying state coordinate.
        parent = np.std([r["before"] for r in motion_rows], axis=0)
        sd[-len(parent):] = np.maximum(sd[-len(parent):], parent)
    sd[sd < 1e-8] = 1.
    z = (x - mu) / sd
    w = np.linalg.solve(z.T @ z + len(y) * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return y.mean() + ((query - mu) / sd) @ w


def summarize(data):
    pairs = []
    for row in data["rows"]:
        for e in row["events"]:
            if "return_delta" not in e:
                continue
            a, b = e["local_boundary"], e["guided_boundary"]
            assert a["origin"] == b["origin"]
            change = dict(seed=row["seed"], step=e["step"], net=b["net"]-a["net"],
                          local=a.get("delay") if a["reached"] else None,
                          guided=b.get("delay") if b["reached"] else None)
            pairs.append(change)
            if not (a["reached"] and b["reached"]):
                continue
            train = [r for r in data["train"] if (r["source"], r["target"])
                     == (e["source"], e["target"])]
            change.update(n_train=len(train), actual=b["follow_return"]-a["follow_return"])
            if not train:
                continue
            predicted = {}
            for name, fields in FEATURES.items():
                local, guided = forecast(train, [a, b], fields, scale_motion=name != "motion_raw",
                                         omit_clock=name == "arrival_no_clock")
                predicted[name] = float(guided-local)
            change["predicted"] = predicted
    both = [r for r in pairs if "predicted" in r]
    scores = {}
    if both:
        for name in FEATURES:
            errors = [r["predicted"][name] - r["actual"] for r in both]
            scores[name] = dict(mse=float(np.mean(np.square(errors))),
                                mae=float(np.mean(np.abs(errors))),
                                predicted_negative=sum(r["predicted"][name] < 0 for r in both),
                                correct=sum(r["predicted"][name]*r["actual"] > 0 for r in both),
                                non_ties=sum(r["actual"] != 0 for r in both))
    groups = {}
    for pair in pairs:
        a, b = pair["local"], pair["guided"]
        if a is None or b is None:
            group = "neither" if a is b else ("guided_only" if a is None else "local_only")
        else:
            group = "earlier" if b < a else "later" if b > a else "same"
        counts = groups.setdefault(group, dict(n=0, positive=0, negative=0, tied=0))
        counts["n"] += 1
        change = pair["net"]
        counts["positive" if change > 0 else "negative" if change < 0 else "tied"] += 1
    return dict(pairs=pairs, scored=len(both), scores=scores, fork_net_by_arrival=groups,
                by_world={seed: {
                    name: float(np.mean([(r["predicted"][name] - r["actual"]) ** 2
                                         for r in both if r["seed"] == seed]))
                    for name in FEATURES
                } for seed in sorted({r["seed"] for r in both})})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(200, 205)))
    parser.add_argument("--inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("results/stage_entry.json"))
    args = parser.parse_args()
    if args.inputs:
        chunks = [json.loads(path.read_text(encoding="utf8")) for path in args.inputs]
        data = chunks[0]
        for chunk in chunks[1:]:
            if chunk["train"] != data["train"] or chunk["horizon"] != data["horizon"]:
                parser.error("incompatible training data or horizons")
            data["rows"].extend(chunk["rows"])
    else:
        data = collect(args.seeds, args.output)
    data["summary"] = summarize(data)
    print(json.dumps(data["summary"]["scores"], indent=2))
    args.output.write_text(json.dumps(data, indent=2), encoding="utf8")
