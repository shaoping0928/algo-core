"""Fit supported-prefix returns on 64M characters and compare development decisions.

The sealed span at 260M is not read. Unsupported candidates keep the local score.
"""

import gzip
import json
import pickle

from diagnose_candidate_evidence import collect, summarize
from diagnose_candidate_evidence import collect, summarize
from diagnose_rollout_context import decode, sample, start_episode
from diagnose_sibling_value import readout_tables
from diagnose_supported_value import training_rows
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_sibling_first_action import suffix_feedback
from eval_stage_exit_shadow import MAX_WINDOW, TextExitShadow, outcomes
from multiscale_stage_model import stage_descriptors
from stage_exit_kernel import StageExitKernel

OUT = BASE / "multiscale_stage_16m/sibling_value"
TRAIN = 64_000_000
STEPS = 24
PROMPTS = 4
WEIGHT = 0.5


def fit_kernel(raw, embeddings, encoder, parent, tables):
    leaves, actions, feedback = training_rows(raw, embeddings, encoder, tables)
    source, episodes, destination, duration, kind = outcomes(leaves)
    if len(feedback) != len(source):
        raise RuntimeError(f"feedback rows {len(feedback)} do not match exits {len(source)}")
    kernel = StageExitKernel(len(parent), len(embeddings), max_window=MAX_WINDOW)
    return kernel.fit(source, actions, episodes, destination, duration, kind, feedback=feedback)


def choose(ctrl, history, slow, embeddings, encoder, kernel, weight):
    actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
    actions = list(map(int, actions))
    local = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
    window = np.asarray(history[-32:], dtype=np.int64)
    _, _, features = stage_descriptors(embeddings[window][None], stride=8)
    leaf = int(encoder.encode(features)[0, 0])
    values = np.zeros(len(actions))
    known = np.zeros(len(actions), dtype=bool)
    for index, action in enumerate(actions):
        estimate = kernel.predict(leaf, (action,), 32)
        if estimate.episodes > 0 and estimate.feedback_mass > 0:
            values[index] = estimate.feedback_sum / estimate.feedback_mass
            known[index] = True
    adjusted = local.copy()
    if known.any() and weight:
        centered = values[known] - values[known].mean()
        adjusted[known] = local[known] + weight * centered / (centered.std() + 1e-6)
        if not known[int(np.argmax(adjusted))]:
            adjusted = local
    changed = int(np.argmax(adjusted)) != int(np.argmax(local))
    return actions, adjusted - np.logaddexp.reduce(adjusted), changed


def rollouts(bundle, ids, embeddings, encoder, kernel):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    for index in np.linspace(8, len(blocks) - 2, PROMPTS, dtype=int):
        block = blocks[index]
        prompt = block[:128].tolist()
        reference = block[128 + STEPS:128 + STEPS + 32]
        draws = np.random.default_rng(118 + int(index)).random(STEPS)
        episode = {"block": int(index)}
        for name, weight in (("local", 0.0), ("supported_value", WEIGHT)):
            ctrl, slow = start_episode(bundle, prompt)
            history, produced, changed = list(prompt), [], 0
            for draw in draws:
                actions, logp, active = choose(
                    ctrl, history, slow, embeddings, encoder, kernel, weight,
                )
                action, _ = sample(actions, np.exp(logp), draw)
                changed += int(active)
                bundle.temp_memory.observe(action, source="self")
                slow = bundle.class_policy.update_slow_state(slow, action)
                history.append(action)
                produced.append(action)
            triples = list(zip(produced, produced[1:], produced[2:]))
            native = suffix_feedback(bundle.stateful_policy, history, reference)
            episode[name] = {
                "text": decode(bundle, produced),
                "changed_steps": changed,
                "repeated_trigrams": len(triples) - len(set(triples)),
                "reference_tail_nll": None if native is None else float(-native[0]),
            }
        rows.append(episode)
        print("ROLLOUT", json.dumps(episode, ensure_ascii=False), flush=True)
    return rows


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
    print("ENCODE", TRAIN, flush=True)
    raw = encode(bundle, read_slice(CORPUS, 0, TRAIN))
    raw = raw[:len(raw) // WIDTH * WIDTH]
    tables = readout_tables(raw[:1_000_000], bundle.vocab_size)
    print("FIT", flush=True)
    kernels = dict(kernels)
    kernels["leaf"] = fit_kernel(raw, embeddings, stage["encoder"], stage["parent"], tables)
    shadow = TextExitShadow(embeddings, stage["encoder"], stage["parent"], kernels)
    report = {"train_chars": TRAIN, "development": {}, "rollouts": {}}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = collect(bundle, ids, shadow, kernels, tables)
        report["development"][str(offset)] = summarize(rows)
        print("DEV", offset, json.dumps(report["development"][str(offset)]), flush=True)
        report["rollouts"][str(offset)] = rollouts(bundle, ids, embeddings, stage["encoder"], kernels["leaf"])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "supported_value_64m.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
