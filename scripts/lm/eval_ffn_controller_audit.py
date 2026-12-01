"""Audit the frozen FFN controller and its scoring components with paired seeds."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import json
from collections import Counter
from unittest.mock import patch

import numpy as np

from diagnose_rollout_context import decode, start_episode
from eval_ffn_256m_frozen import BASE, verify_hash
from eval_v4096_256m_frozen import CHECKPOINT, OFFSET, SCORE, WARMUP, load_model, read_slice, readout_states
from eval_s1_multihead_scale import CORPUS, DEV_WINDOWS, StructuralSubstrateBundle, encode_text, read_corpus_slices


RUN = BASE / "ffn_256m"
ARMS = ("full", "no_source_diff", "no_union", "no_lookahead", "ssm_top8")
K = 8
BEAM = 5
TEMPERATURE = 0.65


def prepare(bundle, prompt, arm):
    ctrl, slow = start_episode(bundle, prompt, float(bundle.metadata["union_blend_alpha_dev"]))
    if arm == "no_union":
        ctrl.stateful_weight = 0.0
    if arm == "no_lookahead":
        ctrl.lookahead_depth = 1
    return ctrl, slow


def source_patch(bundle, arm):
    field = bundle.temp_memory.circuit_field
    if arm != "no_source_diff":
        return nullcontext()
    if field is None:
        raise ValueError("The source differentiation ablation needs the circuit field")
    step = field.step_single_event

    def no_source_diff(symbol, salience, *, is_self=False, **kwargs):
        return step(symbol, salience, is_self=False, **kwargs)

    return patch.object(field, "step_single_event", no_source_diff)


def predict(bundle, ctrl, slow, history, arm, trace=None):
    if arm != "ssm_top8":
        return ctrl.decide_with_lookahead(history[-8:], slow, k=K, beam_width=BEAM, trace=trace)[:2]
    scores = bundle.stateful_policy.predict_symbol_map(k=K, self_mode=False)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [symbol for symbol, _ in ranked], np.asarray([value for _, value in ranked])


def roll(bundle, prompt, seed, length, arm):
    ctrl, slow = prepare(bundle, prompt, arm)
    history = list(prompt)
    rng = np.random.RandomState(seed)
    with source_patch(bundle, arm):
        for _ in range(length):
            acts, probs = predict(bundle, ctrl, slow, history, arm)
            mask = np.asarray(acts) > 0
            weights = np.power(np.clip(probs[mask], 1e-12, 1.0), 1.0 / TEMPERATURE)
            symbol = int(rng.choice(np.asarray(acts)[mask], p=weights / weights.sum()))
            history.append(symbol)
            bundle.temp_memory.observe(symbol, source="self")
            slow = bundle.class_policy.update_slow_state(slow, symbol)
    gen = history[len(prompt):]
    counts = Counter(zip(gen, gen[1:], gen[2:]))
    return {"text": decode(bundle, gen), "ids": gen,
            "repeat_trigrams": sum(count - 1 for count in counts.values())}


def replay(bundle, prompt, generated):
    grams = list(zip(generated, generated[1:], generated[2:]))
    marker, count = Counter(grams).most_common(1)[0]
    if count < 2:
        return None
    position = [i for i, gram in enumerate(grams) if gram == marker][1] + 2
    target = int(generated[position])
    results = {}
    for arm in ARMS:
        ctrl, slow = prepare(bundle, prompt, arm)
        history = list(prompt)
        with source_patch(bundle, arm):
            for symbol in generated[:position]:
                history.append(symbol)
                bundle.temp_memory.observe(symbol, source="self")
                slow = bundle.class_policy.update_slow_state(slow, symbol)
            trace = {}
            acts, probs = predict(bundle, ctrl, slow, history, arm, trace)
            probs = np.power(np.clip(probs, 1e-12, 1.0), 1.0 / TEMPERATURE)
            probs /= probs.sum()
            field = bundle.temp_memory.circuit_differentiator()
            results[arm] = {"p_sample": float(dict(zip(acts, probs)).get(target, 0.0)),
                            "in_pool": target in acts, "circuit_delta": float(field[target]),
                            "before_circuit": trace.get("after_ssm", {}).get(target),
                            "after_circuit": trace.get("after_circuit", {}).get(target),
                            "top3": decode(bundle, acts[:3])}
    return {"step": position + 1, "trigram": decode(bundle, marker), "target": decode(bundle, [target]),
            "tail": decode(bundle, generated[max(0, position - 24):position]), "scores": results}


def sealed_membership(bundle, corpus):
    # In the frozen controller depth-2 reranks the same eight root symbols, so
    # set membership under teacher forcing is exact without running each beam.
    ids = encode_text(read_slice(corpus, OFFSET + SCORE[0] - WARMUP, WARMUP + SCORE[1] - SCORE[0]), bundle.vocab)
    model = bundle.stateful_policy
    known = ids > 0
    local = bundle.chunk_memory.match_stream_chunks(ids)
    vecs = readout_states(model, ids[None, known], local[None, known])[0]
    counts = np.cumsum(known) - known
    ctrl, slow = prepare(bundle, ids[:WARMUP].tolist(), "full")
    history = ids[:WARMUP].tolist()
    pure, joint, pure_first, joint_first, membership_checks = [], [], [], [], 0
    for pos in range(WARMUP, len(ids)):
        actual = int(ids[pos])
        if not actual:
            continue
        scores = vecs[counts[pos] - 1] @ model.W_out_ + model.b_out_
        scores[0] = -np.inf
        pure.append(actual in np.argpartition(scores, -K)[-K:])
        pure_first.append(int(np.argmax(scores)) == actual)
        acts = ctrl.decide_distribution(history[-8:], slow, k=K)[0]
        joint.append(actual in acts)
        joint_first.append(bool(acts) and acts[0] == actual)
        if pos % 251 == 0:
            beam_acts = ctrl.decide_with_lookahead(history[-8:], slow, k=K, depth=2, beam_width=BEAM)[0]
            if set(acts) != set(beam_acts):
                raise AssertionError("Beam membership differs from the root score")
            membership_checks += 1
        history.append(actual)
        bundle.temp_memory.observe(actual, source="external")
        slow = bundle.class_policy.update_slow_state(slow, actual)
    both = np.asarray([pure, joint], dtype=np.int32)
    paired = both[1] - both[0]
    sums = np.asarray([paired[i:i + 250].sum() for i in range(0, len(paired), 250)])
    counts = np.asarray([len(paired[i:i + 250]) for i in range(0, len(paired), 250)])
    rng = np.random.default_rng(602)
    draw = rng.integers(0, len(sums), size=(5000, len(sums)))
    interval = np.quantile(sums[draw].sum(1) / counts[draw].sum(1), [0.025, 0.975])
    return {"n": len(paired), "ssm_top8": float(both[0].mean()), "joint_top8": float(both[1].mean()),
            "ssm_top1": float(np.mean(pure_first)), "joint_root_top1": float(np.mean(joint_first)),
            "joint_top8_delta": float(paired.mean()), "ci95": interval.tolist(),
            "joint_recovered": int((paired > 0).sum()), "joint_dropped": int((paired < 0).sum()),
            "root_beam_membership_checks": membership_checks, "ssm_weight_clipped": min(max(ctrl.stateful_weight, 0.0), 0.50)}


def compare(rows, arms, seed_count):
    values = np.asarray([[row["models"][arm]["repeat_trigrams"] for row in rows] for arm in arms])
    result = {"total": dict(zip(arms, values.sum(1).tolist())), "n_pairs": len(rows), "full_minus": {}}
    rng = np.random.default_rng(27)
    for idx, arm in enumerate(arms[1:], 1):
        d = (values[0] - values[idx]).reshape(-1, seed_count).mean(1)
        draw = rng.integers(0, len(d), size=(5000, len(d)))
        result["full_minus"][arm] = {"mean": float(d.mean()), "ci95_over_prompts": np.quantile(d[draw].mean(1), [0.025, 0.975]).tolist()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-sealed-membership", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    historical = json.loads((RUN / "sealed_comparison.json").read_text(encoding="utf-8"))
    frozen = historical["frozen"]
    spec = frozen["models"]["ffn_256m"]
    verify_hash(Path(spec["path"]), spec["sha256"])
    verify_hash(CHECKPOINT, frozen["bundle"]["sha256"])
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    bundle.stateful_policy = load_model(Path(spec["path"]))
    bundle.temp_memory.attach_stateful_policy(bundle.stateful_policy)
    bundle.temp_memory.enable_circuit_field(use_gpu=True)
    report = {"sealed_prompts": {}, "dev": []}

    for name, row in historical["rollout"].items():
        prompt = encode_text(row["prompt"], bundle.vocab).tolist()
        expected = row["models"]["ffn_256m"]
        arms = {arm: roll(bundle, prompt, row["seed"], len(expected["ids"]), arm) for arm in ARMS}
        if arms["full"]["ids"] != expected["ids"]:
            raise AssertionError(f"{name} did not reproduce the frozen controller rollout")
        report["sealed_prompts"][name] = {"prompt": row["prompt"], "models": arms,
                                          "forced_replay": replay(bundle, prompt, expected["ids"])}
        print(name, {arm: result["repeat_trigrams"] for arm, result in arms.items()}, flush=True)

    raw = read_corpus_slices(DEV_WINDOWS)
    for off, _ in DEV_WINDOWS:
        for start in (460, 2400, 4200, 7000):
            prefix = raw[off][start:start + 60]
            prompt = encode_text(prefix, bundle.vocab).tolist()
            for seed in (121, 242):
                arms = {arm: roll(bundle, prompt, seed, 64, arm) for arm in ARMS}
                report["dev"].append({"offset": off + start, "prompt": prefix, "seed": seed, "models": arms})
        print("DEV", off, flush=True)
    report["repeat_comparison"] = compare(report["dev"], ARMS, 2)
    print("PAIRED", report["repeat_comparison"], flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.check_sealed_membership:
        report["sealed_membership"] = sealed_membership(bundle, CORPUS)
        recorded = historical["ssm_only"]["ffn_256m"]["top8"]
        if not np.isclose(report["sealed_membership"]["ssm_top8"], recorded, atol=1e-10):
            raise AssertionError("Pure SSM membership differs from the original sealed evaluation")
        print("SEALED", report["sealed_membership"], flush=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
