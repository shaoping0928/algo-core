"""Fit an ordered stage-exit kernel on 16M and audit it without steering decoding."""

import gzip
import json
import math
import pickle
from dataclasses import asdict

from diagnose_rollout_context import sample, start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CHUNK_BLOCKS, CORPUS, DEVELOPMENT, EVAL_CHARS, HORIZONS, STRIDE, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice, summaries,
)
from multiscale_stage_model import stage_descriptors
from stage_exit_kernel import CENSORED, EXIT, STAY, StageExitKernel

OUT = BASE / "multiscale_stage_16m/stage_exit_shadow"
N_TRAIN = 16_000_000
PREFIX = 3
MAX_WINDOW = max(HORIZONS)


def records(ids, embeddings, encoder):
    leaves, actions = [], []
    width = MAX_WINDOW // STRIDE
    for i in range(0, len(ids), WIDTH * CHUNK_BLOCKS):
        block = ids[i:i + WIDTH * CHUNK_BLOCKS].reshape(-1, WIDTH)
        ends, _, desc = summaries(block.ravel(), embeddings)
        leaves.append(encoder.encode(desc))
        origins = ends[:-width]
        actions.append(block[:, origins[:, None] + np.arange(1, PREFIX + 1)])
    leaf = np.concatenate(leaves)
    return leaf, np.concatenate(actions).reshape(-1, PREFIX)


def outcomes(states):
    """Find the first grid exit. Block ends are not synthetic terminal events."""
    width = MAX_WINDOW // STRIDE
    source = states[:, :-width]
    candidates = np.lib.stride_tricks.sliding_window_view(states[:, 1:], width, axis=1)
    changed = candidates != source[:, :, None]
    exits = changed.any(axis=2)
    index = changed.argmax(axis=2)
    duration = np.where(exits, (index + 1) * STRIDE, MAX_WINDOW)
    destination = np.where(exits, np.take_along_axis(candidates, index[..., None], axis=2)[..., 0], STAY)
    episodes = np.broadcast_to(np.arange(len(states))[:, None], source.shape)
    kind = np.where(exits, EXIT, CENSORED)
    return tuple(x.ravel() for x in (source, episodes, destination, duration, kind))


def assess(kernel, labels, actions):
    source, _, destination, duration, kind = outcomes(labels)
    metrics = {}
    for length in range(1, PREFIX + 1):
        count = 0
        action_loss = np.zeros(len(HORIZONS))
        state_loss = np.zeros(len(HORIZONS))
        unknown_sum = np.zeros(len(HORIZONS))
        supported_all_loss = action_loss.copy()
        full = len(source)
        for s, action, target, t, event in zip(source, actions, destination, duration, kind):
            first = kernel.predict(int(s), action[:length], HORIZONS[0])
            if first.episodes == 0:
                unknown_sum += 1
                continue
            count += 1
            blend = first.episodes / (first.episodes + 32.0)
            for i, h in enumerate(HORIZONS):
                observed = int(target) if event == EXIT and t <= h else STAY
                conditional = first if i == 0 else kernel.predict(int(s), action[:length], h)
                baseline = kernel.predict(int(s), (), h)
                p = baseline.destination.get(observed, 0.0)
                q = conditional.destination.get(observed, 0.0)
                action_loss[i] -= math.log(max(q, 1e-8))
                state_loss[i] -= math.log(max(p, 1e-8))
                supported_all_loss[i] -= math.log(max(blend * q + (1 - blend) * p, 1e-8))
                unknown_sum[i] += conditional.unknown
        metrics[length] = {"origins": full, "supported": count,
                           "coverage": count / full, "unknown": (unknown_sum / full).tolist(),
                           "matched_state_only_nll": (state_loss / count).tolist() if count else None,
                           "matched_exact_nll": (action_loss / count).tolist() if count else None,
                           "matched_shrunk_nll": (supported_all_loss / count).tolist() if count else None}
    return metrics


class TextExitShadow:
    def __init__(self, embeddings, encoder, mapping, kernels):
        self.embeddings, self.encoder, self.mapping, self.kernels = embeddings, encoder, mapping, kernels

    def __call__(self, history, candidates):
        if len(history) < 32:
            return {"candidates": len(candidates), "estimates": []}
        obs = self.embeddings[np.asarray(history[-32:], dtype=np.int64)][None, :, :]
        _, _, desc = stage_descriptors(obs)
        fine = int(self.encoder.encode(desc)[0, 0])
        parent = int(self.mapping[fine])
        rows = []
        for candidate in candidates:
            rows.append({
                "actions": list(candidate),
                **{name: asdict(self.kernels[name].predict(source, candidate, 32))
                   for name, source in (("leaf", fine), ("parent", parent))},
            })
        return {"candidates": len(candidates), "source_leaf": fine, "source_parent": parent, "estimates": rows}


def rollout(bundle, prompt, draws, shadow=None):
    ctrl, slow = start_episode(bundle, list(prompt))
    ctrl.stage_transition_shadow = shadow
    history, selected, decisions, traces = list(prompt), [], [], []
    for draw in draws:
        trace = {}
        acts, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=8, depth=3, trace=trace)
        action, _ = sample(acts, probs, draw)
        selected.append(action)
        decisions.append((acts, probs.tolist()))
        traces.append(trace.get("stage_transition_shadow", []))
        bundle.temp_memory.observe(action, source="self")
        slow = bundle.class_policy.update_slow_state(slow, action)
        history.append(action)
    return selected, decisions, traces


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    stage_path = BASE / "multiscale_stage_16m/stage_model.pkl.gz"
    with gzip.open(stage_path, "rb") as stream:
        stage = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    parent = stage["parent"]
    leaves, actions = records(encode(bundle, read_slice(CORPUS, 0, N_TRAIN)), embeddings, stage["encoder"])
    kernels = {}
    report = {"train_chars": N_TRAIN, "horizons": HORIZONS, "action_prefix_lengths": [1, 2, 3],
              "train_origins": len(actions), "development": {}}
    for name, labels, size in (("leaf", leaves, len(parent)),
                                ("parent", parent[leaves], int(parent.max()) + 1)):
        s, e, y, t, event = outcomes(labels)
        kernels[name] = StageExitKernel(size, len(embeddings), max_window=MAX_WINDOW).fit(s, actions, e, y, t, event)
        print("FIT", name, len(actions), [len(x[0]) for x in kernels[name].tables], flush=True)
    with gzip.open(OUT / "kernel.pkl.gz", "wb") as stream:
        pickle.dump(kernels, stream, protocol=pickle.HIGHEST_PROTOCOL)
    for offset in DEVELOPMENT:
        dev, a = records(encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS)), embeddings, stage["encoder"])
        parts = {name: assess(kernels[name], labels, a)
                 for name, labels in (("leaf", dev), ("parent", parent[dev]))}
        report["development"][offset] = parts
        print("DEV", offset, json.dumps(parts), flush=True)
    report["decision_gate"] = all(
        row[3]["coverage"] >= 0.5 and row[3]["matched_shrunk_nll"][1] < row[3]["matched_state_only_nll"][1]
        for parts in report["development"].values() for row in parts.values()
    )
    shadow = TextExitShadow(embeddings, stage["encoder"], parent, kernels)
    details = []
    for offset in DEVELOPMENT:
        prompt = encode(bundle, read_slice(CORPUS, offset + 32768, 256)).tolist()
        draws = np.random.default_rng(118).random(48)
        before, base_probs, _ = rollout(bundle, prompt, draws)
        after, probabilities, trace = rollout(bundle, prompt, draws, shadow)
        assert before == after and base_probs == probabilities, "shadow path changed decoding"
        details.append({"offset": offset + 32768, "steps": len(draws), "traces": trace})
    buckets = {}
    for step in (1, 2, 3):
        candidates = [row for episode in details for turn in episode["traces"]
                      for depth in turn for row in depth["estimates"] if len(row["actions"]) == step]
        buckets[step] = {"candidates": len(candidates),
                         **{f"{name}_supported": sum(r[name]["episodes"] > 0 for r in candidates)
                            for name in kernels}}
    report["same_decoding"] = True
    report["shadow_coverage"] = buckets
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with gzip.open(OUT / "trace.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(details, stream, ensure_ascii=False)
    print("SHADOW", json.dumps(buckets), "DECISION_GATE", report["decision_gate"], flush=True)


if __name__ == "__main__":
    main()
