"""Fit causal state summaries on 16M and compare first exits in shadow mode."""

import gzip
import json
import pickle
from dataclasses import asdict

from eval_multiscale_stage_16m import CALIBRATION
from eval_stage_exit_shadow import (
    BASE, CHECKPOINT, CHUNK_BLOCKS, CORPUS, DEVELOPMENT, EVAL_CHARS, HORIZONS,
    MAX_WINDOW, N_TRAIN, OUT as EXACT_OUT, PREFIX, STRIDE, WIDTH,
    StructuralSubstrateBundle, encode, np, outcomes, read_slice, rollout,
)
from stage_summary import SUMMARY_FIELDS, StageSummarizer, StageSummaryExitReadout


OUT = BASE / "multiscale_stage_16m/stage_summary_shadow"
FIELD_SETS = ((1,), (2,), (3,), (1, 2), (1, 2, 3))
STRENGTHS = (8.0, 32.0, 128.0, 512.0)


def records(ids, embeddings, summarizer):
    leaves, summaries, actions = [], [], []
    first = (summarizer.history_size - summarizer.window) // STRIDE
    last = -(MAX_WINDOW // STRIDE)
    for i in range(0, len(ids), WIDTH * CHUNK_BLOCKS):
        block = ids[i:i + WIDTH * CHUNK_BLOCKS].reshape(-1, WIDTH)
        summary = summarizer.summarize(embeddings[block])
        leaves.append(summary.leaf[:, first:])
        summaries.append(summary.keys(summarizer.n_leaves, summarizer.n_older)[:, first:last])
        ends = summary.ends[first:last]
        actions.append(block[:, ends[:, None] + np.arange(1, PREFIX + 1)])
    return (np.concatenate(leaves), np.concatenate(summaries).reshape(-1, len(SUMMARY_FIELDS)),
            np.concatenate(actions).reshape(-1, PREFIX))


def observations(data, parent):
    leaves, keys, actions = data
    return {name: (keys, actions, outcomes(labels)) for name, labels in
            (("leaf", leaves), ("parent", parent[leaves]))}


def nll(probabilities, target):
    return float(-np.log(np.maximum(probabilities[np.arange(len(target)), target], 1e-8)).mean())


def calibrate(readout, data):
    keys, _, (_, _, destination, duration, event) = data
    targets = {h: readout.outcome(destination, duration, event, h) for h in HORIZONS}
    options = [((), 32.0), *((fields, strength) for fields in FIELD_SETS for strength in STRENGTHS)]

    def joint_loss(option):
        fields, strength = option
        return sum(nll(readout.probabilities(keys, h, fields=fields, strength=strength), target)
                   for h, target in targets.items())

    # Fixed mixture weights retain the cumulative exit probabilities across windows.
    return min(options, key=joint_loss)


def assess(readout, exact, settings, data):
    keys, actions, (sources, _, destination, duration, events) = data
    fields, strength = settings
    result = {}
    for horizon in HORIZONS:
        target = readout.outcome(destination, duration, events, horizon)
        plain = readout.probabilities(keys, horizon, fields=())
        summarized = readout.probabilities(keys, horizon, fields=fields, strength=strength)
        matched, plain_action, summary_action = [], [], []
        for i, (source, action) in enumerate(zip(sources, actions)):
            estimate = exact.predict(int(source), action, horizon)
            if estimate.episodes:
                matched.append(i)
                plain_action.append(readout.with_action(estimate, plain[i]))
                summary_action.append(readout.with_action(estimate, summarized[i]))
        result[horizon] = {
            "origins": len(keys), "exact_depth3_supported": len(matched),
            "leaf_prior_nll": nll(plain, target), "summary_prior_nll": nll(summarized, target),
            "matched_leaf_prior_nll": nll(plain[matched], target[matched]) if matched else None,
            "matched_summary_prior_nll": nll(summarized[matched], target[matched]) if matched else None,
            "matched_leaf_plus_action_nll": nll(np.asarray(plain_action), target[matched]) if matched else None,
            "matched_summary_plus_action_nll": nll(np.asarray(summary_action), target[matched]) if matched else None,
        }
    return result


class SummaryShadow:
    def __init__(self, embeddings, summarizer, parent, exact, readouts, settings):
        self.embeddings = embeddings
        self.summarizer = summarizer
        self.parent = parent
        self.exact = exact
        self.readouts = readouts
        self.settings = settings

    def prepare(self, history):
        history = history[-self.summarizer.history_size:]
        summary = self.summarizer.latest(self.embeddings[np.asarray(history, dtype=np.int64)])
        if summary is None:
            return lambda paths: {"candidates": len(paths), "estimates": []}
        keys = summary.keys(self.summarizer.n_leaves, self.summarizer.n_older)[:, -1]
        info = {name: int(getattr(summary, name)[0, -1]) for name in ("leaf", "nearby", "previous", "age", "older")}
        sources = {"leaf": info["leaf"], "parent": int(self.parent[info["leaf"]])}
        priors = {}
        for name, readout in self.readouts.items():
            fields, strength = self.settings[name]
            priors[name] = readout.probabilities(keys, 32, fields=fields, strength=strength)[0]

        def observe(paths):
            rows = []
            for path in paths:
                row = {"actions": list(path)}
                for name, source in sources.items():
                    estimate = self.exact[name].predict(source, path, 32)
                    row[name] = {"action": asdict(estimate)}
                    if estimate.episodes:
                        row[name]["combined"] = self.readouts[name].with_action(estimate, priors[name]).tolist()
                rows.append(row)
            return {"candidates": len(paths), "summary": info, "state_prior": {
                name: value.tolist() for name, value in priors.items()
            }, "estimates": rows}

        return observe


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(EXACT_OUT.parent / "stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    with gzip.open(EXACT_OUT / "kernel.pkl.gz", "rb") as stream:
        exact = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    parent = stage["parent"]
    ids = encode(bundle, read_slice(CORPUS, 0, N_TRAIN))
    summarizer = StageSummarizer(stage["encoder"]).fit_older(embeddings[ids.reshape(-1, WIDTH)[::64]])
    train = observations(records(ids, embeddings, summarizer), parent)
    print("FIT", len(train["leaf"][0]), flush=True)

    def load_split(offset):
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        return observations(records(ids, embeddings, summarizer), parent)

    calibration = load_split(CALIBRATION)
    readouts, settings = {}, {}
    for name, size in (("leaf", len(parent)), ("parent", int(parent.max()) + 1)):
        keys, _, (_, _, destination, duration, events) = train[name]
        readouts[name] = StageSummaryExitReadout(size, HORIZONS).fit(keys, destination, duration, events)
        settings[name] = calibrate(readouts[name], calibration[name])
    report = {"train_chars": N_TRAIN, "train_origins": len(train["leaf"][0]),
              "calibration_offset": CALIBRATION, "horizons": HORIZONS, "development": {},
              "settings": {name: {"fields": [SUMMARY_FIELDS[i] for i in f], "strength": w}
                           for name, (f, w) in settings.items()}}
    for offset in DEVELOPMENT:
        split = load_split(offset)
        result = {name: assess(readouts[name], exact[name], settings[name], split[name]) for name in readouts}
        report["development"][offset] = result
        print("DEV", offset, json.dumps(result), flush=True)
    shadow = SummaryShadow(embeddings, summarizer, parent, exact, readouts, settings)
    details = []
    for offset in DEVELOPMENT:
        prompt = encode(bundle, read_slice(CORPUS, offset + 32768, 256)).tolist()
        draws = np.random.default_rng(118).random(48)
        before, base_probs, _ = rollout(bundle, prompt, draws)
        after, probabilities, trace = rollout(bundle, prompt, draws, shadow)
        assert before == after and base_probs == probabilities, "summary shadow changed decoding"
        details.append({"offset": offset + 32768, "steps": len(draws), "traces": trace})
    depth3 = [row for item in details for turn in item["traces"] for batch in turn for row in batch["estimates"]
              if len(row["actions"]) == 3]
    report["same_decoding"] = True
    report["shadow_depth3"] = {"candidates": len(depth3), **{
        name: sum(row[name]["action"]["episodes"] > 0 for row in depth3) for name in exact
    }}
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with gzip.open(OUT / "trace.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(details, stream)
    with gzip.open(OUT / "summary_model.pkl.gz", "wb") as stream:
        pickle.dump((summarizer, readouts, settings), stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("SHADOW", json.dumps(report["shadow_depth3"]), flush=True)


if __name__ == "__main__":
    main()
