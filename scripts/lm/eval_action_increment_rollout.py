"""Sample continuations with and without the action increment on a fixed summary.

The summary is read at the current history, before the candidate is applied.
A supported action adds its raw change in the log probability of the summary's
predicted exit. The difference is not rescaled inside the candidate set.
Unsupported actions keep the local score. The same draws are used for both arms.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import decode, sample, start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_sibling_first_action import suffix_feedback

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
KERNEL = BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz"
HORIZON = 32
STEPS = 24
PROMPTS = 4
WINDOWS = (*DEVELOPMENT, 259_600_000)


def choose(ctrl, history, slow, embeddings, summarizer, readout, exact, fields, strength, guided):
    actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
    actions = list(map(int, actions))
    local = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
    if not guided:
        return actions, local - np.logaddexp.reduce(local), False
    summary = summarizer.latest(embeddings[np.asarray(history, dtype=np.int64)])
    increment = np.zeros(len(actions))
    if summary is not None:
        key = np.asarray(summary.keys(summarizer.n_leaves, summarizer.n_older)[:, -1])
        if key.ndim == 1:
            key = key[None]
        leaf = int(summary.leaf[0, -1])
        prior = readout.probabilities(key, HORIZON, fields=fields, strength=strength)[0]
        mode = int(np.argmax(prior))
        base = np.log(max(float(prior[mode]), 1e-8))
        for index, action in enumerate(actions):
            estimate = exact.predict(leaf, (int(action),), HORIZON)
            if not estimate.episodes:
                continue
            updated = readout.with_action(estimate, prior)
            increment[index] = np.log(max(float(updated[mode]), 1e-8)) - base
    adjusted = local + increment
    return actions, adjusted - np.logaddexp.reduce(adjusted), int(np.argmax(adjusted)) != int(np.argmax(local))


def rollouts(bundle, ids, embeddings, summarizer, readout, exact, fields, strength):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    for index in np.linspace(8, len(blocks) - 2, PROMPTS, dtype=int):
        block = blocks[index]
        prompt = block[:128].tolist()
        reference = block[128 + STEPS:128 + STEPS + 32]
        draws = np.random.default_rng(118 + int(index)).random(STEPS)
        episode = {"block": int(index), "prompt": decode(bundle, prompt[-24:])}
        for name, guided in (("local", False), ("action_increment", True)):
            ctrl, slow = start_episode(bundle, prompt)
            history, produced, changed = list(prompt), [], 0
            for draw in draws:
                actions, logp, active = choose(
                    ctrl, history, slow, embeddings, summarizer, readout, exact, fields, strength, guided,
                )
                action, _ = sample(actions, np.exp(logp), draw)
                changed += int(active and guided)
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
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    with gzip.open(KERNEL, "rb") as stream:
        exact = pickle.load(stream)["leaf"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    fields, strength = settings["leaf"]
    report = {"horizon": HORIZON, "steps": STEPS, "windows": {}}
    for offset in WINDOWS:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = rollouts(bundle, ids, embeddings, summarizer, readouts["leaf"], exact, fields, strength)
        report["windows"][str(offset)] = {
            "same_text": sum(row["local"]["text"] == row["action_increment"]["text"] for row in rows),
            "changed_steps": sum(row["action_increment"]["changed_steps"] for row in rows),
            "repeated_trigrams": {
                "local": sum(row["local"]["repeated_trigrams"] for row in rows),
                "action_increment": sum(row["action_increment"]["repeated_trigrams"] for row in rows),
            },
            "reference_tail_nll": {
                "local": float(np.mean([row["local"]["reference_tail_nll"] for row in rows])),
                "action_increment": float(np.mean([row["action_increment"]["reference_tail_nll"] for row in rows])),
            },
            "episodes": rows,
        }
        print("WINDOW", offset, json.dumps({k: v for k, v in report["windows"][str(offset)].items() if k != "episodes"}), flush=True)
    path = OUT / "action_increment_rollout.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
