"""Keep one expert after the space that already survived single removals.

The prefix, written symbol and later draws stay fixed. Each arm leaves the base
scores in place and retains only chunk grammar, working memory, or the
state-space blend. The same twelve prompts, started without a forced symbol,
are the control.
"""

from diagnose_rollout_context import decode, sample, start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_sibling_first_action import suffix_feedback

OUT = BASE / "multiscale_stage_16m/sibling_value"
STEPS = 24
MODES = ("local", "only_chunk", "only_memory", "only_ssm", "only_base")
WINDOWS = (258_500_000, 259_100_000, 259_600_000)
CASE = {"name": "space_direct", "offset": 259_100_000, "block": 684}


def silence(ctrl, mode):
    drop_chunk = mode in ("only_memory", "only_ssm", "only_base")
    drop_memory = mode in ("only_chunk", "only_ssm", "only_base")
    if mode in ("only_chunk", "only_memory", "only_base"):
        ctrl.stateful_weight = 0.0
    if not (drop_chunk or drop_memory):
        return
    original = ctrl._compute_expert_maps

    def wrapped(*args, **kwargs):
        maps, entropy, gate, info = original(*args, **kwargs)
        maps = list(maps)
        if drop_memory:
            maps[1] = {}
        if drop_chunk:
            maps[2] = {}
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


def play(bundle, prompt, draws, prefix, mode, watch):
    ctrl, slow = start_episode(bundle, prompt)
    silence(ctrl, mode)
    history = list(prompt)
    for action in prefix:
        slow = advance(bundle, slow, history, action)
    produced = list(prefix)
    early = []
    for step, draw in enumerate(draws):
        actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
        actions = list(map(int, actions))
        logp = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
        logp -= np.logaddexp.reduce(logp)
        action, _ = sample(actions, np.exp(logp), draw)
        probability = {int(candidate): float(value) for candidate, value in zip(actions, np.exp(logp))}
        if step < 3:
            early.append({
                "sampled": bundle.itos[action],
                "top": bundle.itos[max(probability, key=probability.get)],
                "watched_probability": None if watch is None else round(probability.get(watch, 0.0), 4),
            })
        slow = advance(bundle, slow, history, action)
        produced.append(action)
    text = decode(bundle, produced)
    return {
        "text": text,
        "longest_run": longest_run(text),
        "repeated_trigrams": repeated_trigrams(produced),
        "early": early,
        "history": prompt + produced,
    }


def main():
    import gzip
    import json
    import pickle
    from diagnose_loop_layers import distributions
    from eval_action_increment_rollout import KERNEL, MODEL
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
    ids = encode(bundle, read_slice(CORPUS, CASE["offset"], EVAL_CHARS))
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    block = blocks[CASE["block"]]
    prompt = block[:128].tolist()
    draws = np.random.default_rng(118 + CASE["block"]).random(STEPS)
    ctrl, slow = start_episode(bundle, prompt)
    history, produced = list(prompt), []
    split = written = None
    for step, draw in enumerate(draws):
        row = distributions(ctrl, history, slow, embeddings, summarizer, readouts["leaf"], exact, fields, strength)
        local, _ = sample(row["actions"], np.exp(row["local"]), draw)
        guided, _ = sample(row["actions"], np.exp(row["guided"]), draw)
        action = guided if split is None and local != guided else local
        if split is None and local != guided:
            split, written = step, guided
        slow = advance(bundle, slow, history, action)
        produced.append(action)
        if split is not None:
            break
    reference = block[128 + STEPS:128 + STEPS + 32]
    arms = {}
    for mode in MODES:
        summary = play(bundle, prompt, draws[split + 1:], produced, mode, written)
        native = suffix_feedback(bundle.stateful_policy, summary.pop("history"), reference)
        summary["reference_tail_nll"] = None if native is None else float(-native[0])
        arms[mode] = summary
        print("ARM", mode, json.dumps(summary, ensure_ascii=False), flush=True)
    cached = {CASE["offset"]: blocks}
    ordinary = []
    for offset in WINDOWS:
        if offset not in cached:
            raw = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
            cached[offset] = raw[:len(raw) // WIDTH * WIDTH].reshape(-1, WIDTH)
        rows = cached[offset]
        for index in np.linspace(8, len(rows) - 2, 4, dtype=int):
            row = rows[int(index)]
            row_prompt = row[:128].tolist()
            row_draws = np.random.default_rng(118 + int(index)).random(STEPS)
            row_reference = row[128 + STEPS:128 + STEPS + 32]
            record = {"offset": offset, "block": int(index), "arms": {}}
            for mode in MODES:
                summary = play(bundle, row_prompt, row_draws, [], mode, None)
                native = suffix_feedback(bundle.stateful_policy, summary.pop("history"), row_reference)
                summary.pop("early")
                summary["reference_tail_nll"] = None if native is None else float(-native[0])
                record["arms"][mode] = summary
            ordinary.append(record)
            print("ORD", offset, int(index), flush=True)
    report = {"case": CASE, "split": split, "written": bundle.itos[written], "arms": arms, "ordinary": ordinary}
    path = OUT / "joint_ablation.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
