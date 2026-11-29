"""Replay the first sample split, then continue both branches locally.

The action increment is applied only at the first step where it changes the
sampled symbol. Every later step uses the local policy on that branch. This
separates a one-step probability change from a bonus that stays on. Looping
text is recorded for diagnosis and is not used as a training target.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import decode, sample, start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
KERNEL = BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz"
HORIZON = 32
STEPS = 24
PROMPTS = 4
WINDOWS = (*DEVELOPMENT, 259_600_000)


def entropy(probability):
    probability = np.asarray(probability, dtype=float)
    probability = probability / probability.sum()
    return float(-(probability * np.log(np.maximum(probability, 1e-12))).sum())


def longest_run(text):
    if not text:
        return {"length": 0, "symbol": ""}
    best = run = 1
    symbol = text[0]
    for previous, current in zip(text, text[1:]):
        run = run + 1 if current == previous else 1
        if run > best:
            best, symbol = run, current
    return {"length": int(best), "symbol": symbol}


def repeated_trigrams(ids):
    triples = list(zip(ids, ids[1:], ids[2:]))
    return len(triples) - len(set(triples))


def score(ctrl, history, slow, embeddings, summarizer, readout, exact, fields, strength):
    actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
    actions = list(map(int, actions))
    local = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
    increment = np.zeros(len(actions))
    supported = np.zeros(len(actions), dtype=bool)
    mode = None
    mode_is_stay = None
    mode_probability = None
    summary = summarizer.latest(embeddings[np.asarray(history, dtype=np.int64)])
    if summary is not None:
        key = np.asarray(summary.keys(summarizer.n_leaves, summarizer.n_older)[:, -1])
        if key.ndim == 1:
            key = key[None]
        leaf = int(summary.leaf[0, -1])
        prior = readout.probabilities(key, HORIZON, fields=fields, strength=strength)[0]
        mode = int(np.argmax(prior))
        mode_is_stay = bool(mode == readout.stay)
        mode_probability = float(prior[mode])
        base = np.log(max(mode_probability, 1e-8))
        for index, action in enumerate(actions):
            estimate = exact.predict(leaf, (int(action),), HORIZON)
            if not estimate.episodes:
                continue
            updated = readout.with_action(estimate, prior)
            if updated is None:
                continue
            supported[index] = True
            increment[index] = np.log(max(float(updated[mode]), 1e-8)) - base
    guided = local + increment
    local_logp = local - np.logaddexp.reduce(local)
    guided_logp = guided - np.logaddexp.reduce(guided)
    return {
        "actions": actions,
        "supported": supported.tolist(),
        "increment": [float(value) for value in increment],
        "local_logp": local_logp,
        "guided_logp": guided_logp,
        "mode": mode,
        "mode_is_stay": mode_is_stay,
        "mode_probability": mode_probability,
    }


def advance(bundle, ctrl, slow, history, action):
    bundle.temp_memory.observe(action, source="self")
    slow = bundle.class_policy.update_slow_state(slow, action)
    history.append(action)
    return slow


def continue_local(bundle, prompt, prefix, draws, embeddings, summarizer, readout, exact, fields, strength):
    ctrl, slow = start_episode(bundle, prompt)
    history = list(prompt)
    for action in prefix:
        slow = advance(bundle, ctrl, slow, history, action)
    produced = list(prefix)
    for draw in draws:
        row = score(ctrl, history, slow, embeddings, summarizer, readout, exact, fields, strength)
        action, _ = sample(row["actions"], np.exp(row["local_logp"]), draw)
        slow = advance(bundle, ctrl, slow, history, action)
        produced.append(action)
    return produced


def episode(bundle, block, index, embeddings, summarizer, readout, exact, fields, strength):
    prompt = block[:128].tolist()
    draws = np.random.default_rng(118 + int(index)).random(STEPS)
    ctrl, slow = start_episode(bundle, prompt)
    history, produced = list(prompt), []
    split = None
    for step, draw in enumerate(draws):
        row = score(ctrl, history, slow, embeddings, summarizer, readout, exact, fields, strength)
        local_action, local_weights = sample(row["actions"], np.exp(row["local_logp"]), draw)
        guided_action, guided_weights = sample(row["actions"], np.exp(row["guided_logp"]), draw)
        if split is None and local_action != guided_action:
            symbols = [bundle.itos[int(action)] for action in row["actions"]]
            local_probability = np.exp(row["local_logp"])
            guided_probability = np.exp(row["guided_logp"])
            split = {
                "step": step,
                "draw": float(draw),
                "candidates": symbols,
                "supported": row["supported"],
                "prior_mode_is_stay": row["mode_is_stay"],
                "prior_mode_probability": row["mode_probability"],
                "local_score": [round(float(value), 4) for value in row["local_logp"]],
                "increment": [round(value, 4) for value in row["increment"]],
                "local_probability": [round(float(value), 4) for value in local_probability],
                "guided_probability": [round(float(value), 4) for value in guided_probability],
                "local_entropy": round(entropy(local_probability), 4),
                "guided_entropy": round(entropy(guided_probability), 4),
                "tempered_local_entropy": round(entropy(list(local_weights.values())), 4),
                "tempered_guided_entropy": round(entropy(list(guided_weights.values())), 4),
                "local_top": symbols[int(np.argmax(row["local_logp"]))],
                "guided_top": symbols[int(np.argmax(row["guided_logp"]))],
                "local_sample": bundle.itos[local_action],
                "guided_sample": bundle.itos[guided_action],
                "top_changed": symbols[int(np.argmax(row["local_logp"]))] != symbols[int(np.argmax(row["guided_logp"]))],
            }
            once = continue_local(
                bundle, prompt, produced + [guided_action], draws[step + 1:],
                embeddings, summarizer, readout, exact, fields, strength,
            )
            # The call above reset the controller. Rebuild the local branch.
            ctrl, slow = start_episode(bundle, prompt)
            history = list(prompt)
            for action in produced:
                slow = advance(bundle, ctrl, slow, history, action)
            slow = advance(bundle, ctrl, slow, history, local_action)
            produced.append(local_action)
            continue
        action = local_action
        slow = advance(bundle, ctrl, slow, history, action)
        produced.append(action)
    local_ids = produced
    once_ids = once if split is not None else list(local_ids)
    return {
        "block": int(index),
        "prompt": decode(bundle, prompt[-24:]),
        "split": split,
        "local": {"text": decode(bundle, local_ids), "repeated_trigrams": repeated_trigrams(local_ids),
                  "longest_run": longest_run(decode(bundle, local_ids))},
        "one_step": {"text": decode(bundle, once_ids), "repeated_trigrams": repeated_trigrams(once_ids),
                     "longest_run": longest_run(decode(bundle, once_ids))},
    }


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
    readout = readouts["leaf"]
    report = {"windows": {}}
    for offset in WINDOWS:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
        rows = []
        for index in np.linspace(8, len(blocks) - 2, PROMPTS, dtype=int):
            row = episode(
                bundle, blocks[index], int(index), embeddings, summarizer, readout, exact, fields, strength,
            )
            rows.append(row)
            print("FORK", offset, json.dumps(row, ensure_ascii=False), flush=True)
        report["windows"][str(offset)] = rows
    path = OUT / "increment_fork.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
