"""Find the first remaining score that ranks the repeated symbol first.

Chunk grammar, working memory and the state-space blend are removed. The class
policy is recorded before and after the virtual-DAG boost, then the shared
layers that still run. The prefix and written symbol match the persistent loop.
"""

import gzip
import json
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
CHAIN = ("class", "dag", "frame", "fused", "recency", "context", "circuit", "root")


def top_and_share(mapping, symbol):
    if not mapping:
        return None, None
    total = float(sum(mapping.values()))
    if total <= 0:
        return None, None
    best = max(mapping.items(), key=lambda item: (item[1], -item[0]))[0]
    return int(best), float(mapping.get(symbol, 0.0)) / total


def class_maps(ctrl, ctx, slow):
    candidates, probabilities = ctrl.class_policy.propose_next_symbols(
        ctx, slow, k=16, top_c=16, local_weight=ctrl.local_weight, semantic_gamma=ctrl.semantic_gamma,
    )
    raw = {int(action): float(prob) for action, prob in zip(candidates, probabilities) if int(action) > 0}
    previous = int(ctx[-1]) if len(ctx) else 0
    node = ctrl.virtual_dag.forward_node(previous) if previous > 0 else None
    boosted = dict(raw)
    if node is not None:
        for action in list(boosted):
            if action in node.members:
                boosted[action] *= 1.25
        scale = sum(boosted.values())
        if scale > 0:
            boosted = {action: value / scale for action, value in boosted.items()}
    return raw, boosted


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
    ids = encode(bundle, read_slice(CORPUS, CASE["offset"], EVAL_CHARS))
    block = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)[CASE["block"]]
    prompt = block[:128].tolist()
    draws = np.random.default_rng(118 + CASE["block"]).random(STEPS)
    ctrl0, slow0 = start_episode(bundle, prompt)
    history0 = list(prompt)
    prefix, split, written = [], None, None
    for step, draw in enumerate(draws):
        row = distributions(ctrl0, history0, slow0, embeddings, summarizer, readouts["leaf"], exact, fields, strength)
        local, _ = sample(row["actions"], np.exp(row["local"]), draw)
        guided, _ = sample(row["actions"], np.exp(row["guided"]), draw)
        action = guided if split is None and local != guided else local
        if split is None and local != guided:
            split, written = step, guided
        slow0 = advance(bundle, slow0, history0, action)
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
        ctx = history[-8:]
        raw, boosted = class_maps(ctrl, ctx, slow)
        trace = {}
        actions, probs, _ = ctrl.decide_distribution(ctx, slow, k=8, trace=trace)
        stages = {
            "class": raw,
            "dag": boosted,
            "frame": trace.get("experts", {}).get("frame", {}),
            "fused": trace.get("fused_experts", {}),
            "recency": trace.get("after_recency", {}),
            "context": trace.get("after_context", {}),
            "circuit": trace.get("after_circuit", {}),
            "root": trace.get("root_distribution", {}),
        }
        recorded = []
        first = None
        for name in CHAIN:
            best, share = top_and_share(stages[name], written)
            item = {
                "layer": name,
                "top": None if best is None else bundle.itos[best],
                "watched_share": None if share is None else round(share, 4),
                "watched_is_top": best == written,
            }
            recorded.append(item)
            if first is None and best == written:
                first = name
        logp = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
        logp -= np.logaddexp.reduce(logp)
        action, _ = sample(list(map(int, actions)), np.exp(logp), draw)
        steps.append({
            "sampled": bundle.itos[action],
            "first_top": first,
            "layers": recorded,
        })
        slow = advance(bundle, slow, history, action)
        print("STEP", json.dumps(steps[-1], ensure_ascii=False), flush=True)
    path = OUT / "remaining_layers.json"
    path.write_text(json.dumps({
        "written": bundle.itos[written], "split": split, "steps": steps,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
