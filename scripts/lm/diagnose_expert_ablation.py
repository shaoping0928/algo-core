"""Remove one local expert after a fixed write and rerun the same draws.

The prefix and the committed symbol stay fixed. Only the later local scores
change, by dropping chunk grammar, working memory, or the state-space blend.
Ordinary prompts from the same continuation batch are the control.
"""

import gzip
import json

from diagnose_rollout_context import decode, sample, start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_sibling_first_action import suffix_feedback

OUT = BASE / "multiscale_stage_16m/sibling_value"
STEPS = 24
MODES = ("local", "no_chunk", "no_memory", "no_ssm")
WINDOWS = (258_500_000, 259_100_000, 259_600_000)
LOOPS = (
    {"name": "space_after_shift", "offset": 259_100_000, "block": 8},
    {"name": "space_direct", "offset": 259_100_000, "block": 684},
    {"name": "publication", "offset": 259_600_000, "block": 684},
)


def silence(ctrl, mode):
    if mode == "no_ssm":
        ctrl.stateful_weight = 0.0
        return
    if mode == "local":
        return
    original = ctrl._compute_expert_maps

    def wrapped(*args, **kwargs):
        maps, entropy, gate, info = original(*args, **kwargs)
        maps = list(maps)
        if mode == "no_chunk":
            maps[2] = {}
        elif mode == "no_memory":
            maps[1] = {}
        return tuple(maps), entropy, gate, info

    ctrl._compute_expert_maps = wrapped


def longest_run(text):
    best = run = 1
    symbol = text[:1]
    for previous, current in zip(text, text[1:]):
        run = run + 1 if current == previous else 1
        if run > best:
            best, symbol = run, current
    return {"length": int(best), "symbol": symbol}


def repeated_trigrams(ids):
    triples = list(zip(ids, ids[1:], ids[2:]))
    return len(triples) - len(set(triples))


def advance(bundle, slow, history, action):
    bundle.temp_memory.observe(action, source="self")
    slow = bundle.class_policy.update_slow_state(slow, action)
    history.append(action)
    return slow


def local_choice(ctrl, history, slow, draw):
    actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
    actions = list(map(int, actions))
    logp = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
    logp = logp - np.logaddexp.reduce(logp)
    action, _ = sample(actions, np.exp(logp), draw)
    probability = {int(candidate): float(value) for candidate, value in zip(actions, np.exp(logp))}
    return action, probability


def play(bundle, prompt, draws, prefix, mode, watch):
    ctrl, slow = start_episode(bundle, prompt)
    silence(ctrl, mode)
    history = list(prompt)
    for action in prefix:
        slow = advance(bundle, slow, history, action)
    produced = list(prefix)
    early = []
    for step, draw in enumerate(draws):
        action, probability = local_choice(ctrl, history, slow, draw)
        if step < 3:
            early.append({
                "step": len(prefix) + step,
                "sampled": bundle.itos[action],
                "top": bundle.itos[max(probability, key=probability.get)],
                "top_probability": round(max(probability.values()), 4),
                "watched_probability": None if watch is None else round(probability.get(watch, 0.0), 4),
            })
        slow = advance(bundle, slow, history, action)
        produced.append(action)
    text = decode(bundle, produced)
    return produced, {
        "text": text,
        "longest_run": longest_run(text),
        "repeated_trigrams": repeated_trigrams(produced),
        "early": early,
    }


def fork_prefix(bundle, block, index):
    prompt = block[:128].tolist()
    draws = np.random.default_rng(118 + int(index)).random(STEPS)
    ctrl, slow = start_episode(bundle, prompt)
    history, produced = list(prompt), []
    for step, draw in enumerate(draws):
        actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
        actions = list(map(int, actions))
        logp = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
        # The stored fork compared the local sample with the action-increment sample.
        # Replaying that sample requires the same increment, so the caller passes it.
        local, _ = sample(actions, np.exp(logp - np.logaddexp.reduce(logp)), draw)
        slow = advance(bundle, slow, history, local)
        produced.append(local)
        if step == index:
            break
    return prompt, draws, produced


def metrics(bundle, history, produced, reference):
    native = suffix_feedback(bundle.stateful_policy, history, reference)
    return None if native is None else float(-native[0])


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    # The increment fork is recomputed with the same helper as the layer trace,
    # imported lazily so this file can also score ordinary prompts alone.
    from diagnose_loop_layers import distributions
    from eval_action_increment_rollout import HORIZON, KERNEL, MODEL
    import pickle
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    with gzip.open(KERNEL, "rb") as stream:
        exact = pickle.load(stream)["leaf"]
    fields, strength = settings["leaf"]
    cached = {}
    report = {"loops": [], "ordinary": []}

    def blocks_for(offset):
        if offset not in cached:
            ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
            cached[offset] = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
        return cached[offset]

    for case in LOOPS:
        block = blocks_for(case["offset"])[case["block"]]
        prompt = block[:128].tolist()
        draws = np.random.default_rng(118 + int(case["block"])).random(STEPS)
        ctrl, slow = start_episode(bundle, prompt)
        history, produced = list(prompt), []
        split = guided = None
        for step, draw in enumerate(draws):
            row = distributions(
                ctrl, history, slow, bundle.stage_model.feature_map.embeddings_,
                summarizer, readouts["leaf"], exact, fields, strength)
            local, _ = sample(row["actions"], np.exp(row["local"]), draw)
            guided_action, _ = sample(row["actions"], np.exp(row["guided"]), draw)
            action = guided_action if local != guided_action and split is None else local
            if split is None and local != guided_action:
                split, guided = step, guided_action
                action = guided_action
            slow = advance(bundle, slow, history, action)
            produced.append(action)
            if split is not None:
                break
        prefix = produced
        reference = block[128 + STEPS:128 + STEPS + 32]
        arms = {}
        for mode in MODES:
            produced_ids, summary = play(bundle, prompt, draws[split + 1:], prefix, mode, guided)
            full_history = prompt + produced_ids
            summary["reference_tail_nll"] = metrics(bundle, full_history, produced_ids, reference)
            arms[mode] = summary
        report["loops"].append({"name": case["name"], "split": split, "written": bundle.itos[guided], "arms": arms})
        print("LOOP", case["name"], json.dumps(report["loops"][-1], ensure_ascii=False), flush=True)

    for offset in WINDOWS:
        rows = blocks_for(offset)
        for index in np.linspace(8, len(rows) - 2, 4, dtype=int):
            block = rows[int(index)]
            prompt = block[:128].tolist()
            draws = np.random.default_rng(118 + int(index)).random(STEPS)
            reference = block[128 + STEPS:128 + STEPS + 32]
            arms = {}
            for mode in MODES:
                produced_ids, summary = play(bundle, prompt, draws, [], mode, None)
                summary["reference_tail_nll"] = metrics(bundle, prompt + produced_ids, produced_ids, reference)
                arms[mode] = {key: value for key, value in summary.items() if key != "early"}
            report["ordinary"].append({"offset": offset, "block": int(index), "arms": arms})
            print("ORD", offset, int(index), json.dumps(arms, ensure_ascii=False), flush=True)
    path = OUT / "expert_ablation.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
