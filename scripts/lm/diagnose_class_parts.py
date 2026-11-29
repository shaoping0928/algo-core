"""Split the class-policy score on the prefix where space is already first.

The candidate list is the policy's own proposal. Class transition, within-class
emission, slow-state modulation and the local symbol pairing are rescored on
that same list.
"""

import gzip
import pickle

from diagnose_joint_ablation import CASE, STEPS, advance, silence
from diagnose_loop_layers import distributions
from diagnose_rollout_context import sample, start_episode
from eval_action_increment_rollout import KERNEL, MODEL
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"


def ranking(pairs, symbol):
    ordered = sorted(pairs, key=lambda item: (-item[1], item[0]))
    values = {action: value for action, value in ordered}
    total = sum(values.values())
    watched = values.get(symbol, -1.0)
    share = 0.0 if total <= 0 or symbol not in values else values[symbol] / total
    rank = 1 + sum(1 for value in values.values() if value > watched)
    tied = sum(1 for value in values.values() if value == watched)
    return rank, share, ordered[0][0], tied


def decompose(ctrl, ctx, slow):
    policy = ctrl.class_policy
    candidates, _ = policy.propose_next_symbols(
        ctx, slow, k=16, top_c=16,
        local_weight=ctrl.local_weight, semantic_gamma=ctrl.semantic_gamma,
    )
    classes, class_probabilities = policy.predict_next_classes(ctx, top_c=16)
    class_mass = {int(cid): float(prob) for cid, prob in zip(classes, class_probabilities)}
    emb = getattr(policy, "emb_centered_norm_", None)
    if emb is None:
        emb = policy.feature_map.embeddings_
    direction = None
    if slow is not None and float(np.linalg.norm(slow)) > 1e-6:
        direction = np.asarray(slow, dtype=float) / float(np.linalg.norm(slow))
    local = {}
    if ctrl.local_weight > 0.0:
        context = [int(token) for token in ctx[-policy.local_ctx_len:]]
        keys = [(-1, context[-1])]
        for order in range(2, len(context) + 1):
            keys.append((10 + order,) + tuple(context[-order:]))
        symbols, probabilities = policy.local_index.propose_cached(keys, k=64)
        local = {int(symbol): float(prob) for symbol, prob in zip(symbols, probabilities) if int(symbol) > 0}
    gamma = float(ctrl.semantic_gamma)
    weight = float(ctrl.local_weight)
    rows = []
    for symbol in map(int, candidates):
        cid = int(policy.sym_to_class_[symbol])
        members = policy.class_members_.get(cid)
        emission = 0.0
        modulated = 0.0
        if members is not None and cid in policy.class_emit_probs_:
            found = np.flatnonzero(members == symbol)
            if len(found):
                emission = float(policy.class_emit_probs_[cid][int(found[0])])
                factor = 1.0
                if direction is not None and gamma > 0.0:
                    factor = float(np.exp(gamma * float(emb[symbol] @ direction)))
                modulated = emission * factor
        class_probability = class_mass.get(cid, 0.0)
        local_probability = local.get(symbol, 1e-4)
        class_emit = class_probability * emission
        class_slow = class_probability * modulated
        full = (max(class_slow, 1e-12) ** (1.0 - weight)) * (local_probability ** weight)
        rows.append((symbol, cid, class_probability, emission, modulated, local_probability,
                     class_emit, class_slow, full))
    return rows


def summarize(bundle, rows, symbol):
    names = {
        "class": 2,
        "emission": 3,
        "slow_modulated_emission": 4,
        "local": 5,
        "class_emission": 6,
        "class_emission_slow": 7,
        "full": 8,
    }
    report = {}
    for name, column in names.items():
        scored = [(row[0], row[column]) for row in rows]
        rank, share, top, tied = ranking(scored, symbol)
        report[name] = {
            "rank": rank,
            "tied": tied,
            "share": round(share, 4),
            "top": bundle.itos[top],
            "is_top": top == symbol and tied == 1,
        }
    cid = rows[[row[0] for row in rows].index(symbol)][1] if symbol in [row[0] for row in rows] else None
    same_class = [row for row in rows if row[1] == cid]
    report["within_class"] = {
        "class_id": None if cid is None else int(cid),
        "class_probability": None if not same_class else round(same_class[0][2], 4),
        "emission_is_top": bool(same_class) and max(same_class, key=lambda row: row[3])[0] == symbol,
        "modulated_is_top": bool(same_class) and max(same_class, key=lambda row: row[4])[0] == symbol,
    }
    return report


def main():
    import json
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
    block = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)[CASE["block"]]
    prompt = block[:128].tolist()
    draws = np.random.default_rng(118 + CASE["block"]).random(STEPS)
    ctrl, slow = start_episode(bundle, prompt)
    history, prefix, split, written = list(prompt), [], None, None
    for step, draw in enumerate(draws):
        row = distributions(ctrl, history, slow, embeddings, summarizer, readouts["leaf"], exact, fields, strength)
        local, _ = sample(row["actions"], np.exp(row["local"]), draw)
        guided, _ = sample(row["actions"], np.exp(row["guided"]), draw)
        action = guided if split is None and local != guided else local
        if split is None and local != guided:
            split, written = step, guided
        slow = advance(bundle, slow, history, action)
        prefix.append(action)
        if split is not None:
            break
    ctrl, slow = start_episode(bundle, prompt)
    silence(ctrl, "only_base")
    history = list(prompt)
    for action in prefix:
        slow = advance(bundle, slow, history, action)
    steps = []
    for draw in draws[split + 1:split + 4]:
        detail = decompose(ctrl, history[-8:], slow)
        steps.append(summarize(bundle, detail, written))
        actions, probabilities, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
        logp = np.log(np.maximum(np.asarray(probabilities, dtype=float), 1e-12))
        logp -= np.logaddexp.reduce(logp)
        action, _ = sample(list(map(int, actions)), np.exp(logp), draw)
        slow = advance(bundle, slow, history, action)
        print("STEP", json.dumps(steps[-1], ensure_ascii=False), flush=True)
    path = OUT / "class_parts.json"
    path.write_text(json.dumps({"written": bundle.itos[written], "steps": steps}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
