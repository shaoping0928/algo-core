"""Select UnionBlend on development text, then evaluate a frozen epoch-two checkpoint."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np

from check_v4096_scale_convergence import write_json
from diagnose_rollout_context import decode, start_episode
from eval_ffn_256m_frozen import BASE, PROTOCOL, SOURCES, identify
from eval_s1_multihead_scale import CORPUS, encode_text, read_corpus_slices
from eval_v4096_256m_frozen import (
    CHECKPOINT, COUNT, GENERATED, OFFSET, PROMPTS, PROMPT_LENGTH, ROOT, SCORE, WARMUP,
    StructuralSubstrateBundle, load_model, paired_metrics, read_slice, score, verify_hash,
)


EPOCH1 = BASE / "ffn_256m" / "ssm_covered_256m.pkl.gz"
EVAL_OFFSETS = (257_200_000, 258_300_000, 259_100_000)
ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50)
MODES = ("full", "one_step", "damped")
K, BEAM, TEMPERATURE = 8, 5, 0.65
DEV_LENGTH = WARMUP + SCORE[1] - SCORE[0]
FROZEN_PROTOCOL = {**PROTOCOL, "ppl_below": 29.0, "modes": list(MODES), "recent_span": 64,
                   "revisited_path_uplift_retained": 0.5}


def use_model(bundle, path):
    model = load_model(path)
    if model.ffn_dim != 1024 or model.chunk_vocab_size != bundle.chunk_memory.n_multi_chunks + 1:
        raise ValueError("Unexpected SwiGLU checkpoint or symbol bundle")
    bundle.stateful_policy = model
    bundle.temp_memory.attach_stateful_policy(model)
    return model


def warmed_bundle():
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    bundle.temp_memory.enable_circuit_field(use_gpu=True)
    return bundle


def rank_alpha(trace, vdiff, weight, alpha):
    scores = dict(trace["after_context"])
    if scores and trace.get("ssm") and alpha > 0.01:
        mass = sum(scores.values())
        if mass > 1e-12:
            for k in scores:
                scores[k] *= (1 - alpha) / mass
        for k, prob in trace["ssm"].items():
            if k > 0:
                scores[k] = scores.get(k, 0.0) + alpha * prob
    if vdiff is not None and weight > 0:
        for k in scores:
            if 0 < k < len(vdiff):
                scores[k] *= math.exp(0.25 * weight * min(1.2, max(-2.5, float(vdiff[k]))))
    return sorted(scores, key=lambda token: (-scores[token], token))[:K]


def joint_probe(bundle, ids, alphas):
    history = ids[:WARMUP].tolist()
    ctrl, slow = start_episode(bundle, history, 0.45)
    if ctrl.self_stateful_beta != 0 or ctrl.stage_guidance is not None:
        raise ValueError("Alpha replay assumes the frozen controller has neither PMI modulation nor stage rewrites")
    rows = []
    crosschecks = 0
    for t in range(WARMUP, len(ids)):
        actual = int(ids[t])
        if actual <= 0:
            continue
        trace = {}
        ctrl.decide_distribution(history[-8:], slow, k=K, trace=trace)
        vd = bundle.temp_memory.circuit_differentiator()
        ranks = [rank_alpha(trace, vd, ctrl.circuit_diff_weight, a) for a in alphas]
        if (t - WARMUP) % 521 == 0:
            for alpha, predicted in zip(alphas, ranks):
                ctrl.stateful_weight = alpha
                actual_rank = ctrl.decide_distribution(history[-8:], slow, k=K)[0]
                if predicted != actual_rank:
                    raise AssertionError(f"Cached rank differs from controller for alpha={alpha}")
                crosschecks += 1
            ctrl.stateful_weight = 0.45
        rows.append([actual in r for r in ranks])
        history.append(actual)
        bundle.temp_memory.observe(actual, source="external")
        slow = bundle.class_policy.update_slow_state(slow, actual)
    return np.asarray(rows, dtype=bool), crosschecks


def damped_probabilities(acts, probs, trace, history):
    """Reduce search uplift on a projected transition already observed in the recent stream."""
    recent = history[-FROZEN_PROTOCOL["recent_span"]:]
    observed = set(zip(recent, recent[1:], recent[2:], recent[3:]))
    root = trace["root_distribution"]
    paths = {row["token"]: row["path"] for row in trace["lookahead"]}
    adjusted = np.asarray(probs, dtype=float).copy()
    damped = 0
    for i, token in enumerate(acts):
        path = paths.get(token)
        if path and len(path) == 2 and tuple(recent[-2:]) + tuple(path) in observed and probs[i] > root[token]:
            adjusted[i] = math.sqrt(probs[i] * root[token])
            damped += 1
    return adjusted / adjusted.sum(), damped


def rollout(bundle, prompt, seed, alpha, mode, length):
    ctrl, slow = start_episode(bundle, prompt, alpha)
    rng = np.random.RandomState(seed)
    history = list(prompt)
    damped = 0
    for _ in range(length):
        if mode == "one_step":
            acts, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=K)
        else:
            trace = {} if mode == "damped" else None
            acts, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=K, depth=2, beam_width=BEAM, trace=trace)
            if trace and "lookahead" in trace:
                probs, changed = damped_probabilities(acts, probs, trace, history)
                damped += changed
        mask = np.asarray(acts) > 0
        weights = np.power(np.clip(probs[mask], 1e-12, 1.0), 1.0 / TEMPERATURE)
        token = int(rng.choice(np.asarray(acts)[mask], p=weights / weights.sum()))
        history.append(token)
        bundle.temp_memory.observe(token, source="self")
        slow = bundle.class_policy.update_slow_state(slow, token)
    generated = history[len(prompt):]
    text = decode(bundle, generated)
    counts = Counter(zip(generated, generated[1:], generated[2:]))
    return {"text": text, "repeat_trigrams": sum(n - 1 for n in counts.values()),
            "spaces": text.count(" "), "longest_space_run": max((len(m[0]) for m in re.finditer(r" +", text)), default=0),
            "damped_candidates": damped}


def quality_trials(bundle, cases, alpha, length):
    return [{"key": key, "seed": seed, "prompt": prompt,
             "models": {mode: rollout(bundle, encode_text(prompt, bundle.vocab).tolist(), seed, alpha, mode, length)
                        for mode in MODES}}
            for key, prompt, seed in cases]


def pool_verify(windows, chosen):
    n = sum(row["pure"]["n"] for row in windows)
    ce = sum(row["pure"]["nll"] * row["pure"]["n"] for row in windows) / n
    return {"n": n, "ppl": math.exp(ce), "pure_top8": sum(row["pure"]["top8"] * row["pure"]["n"] for row in windows) / n,
            "joint_top8": sum(row["joint_hits"][chosen] for row in windows) / n}


def development(train_summary, out):
    summary = json.loads(train_summary.read_text(encoding="utf-8"))
    last, cfg = summary["checkpoints"][-1], summary["config"]
    if (cfg["replay_source_coverage"], cfg["base_coverage"] + last["added"], last["added"]) != (
        256_000_000, 256_000_000, cfg["extension"],
    ):
        raise ValueError("Expected the final full-corpus replay checkpoint")
    path = train_summary.parent / "ssm_covered_256m.pkl.gz"
    bundle = warmed_bundle()
    raw = read_corpus_slices([(off, DEV_LENGTH) for off in EVAL_OFFSETS])
    dev_ids = {off: encode_text(raw[off], bundle.vocab) for off in EVAL_OFFSETS}
    old = use_model(bundle, EPOCH1)
    baseline = {off: score(old, ids, bundle.chunk_memory, WARMUP, DEV_LENGTH) for off, ids in dev_ids.items()}
    model = use_model(bundle, path)
    if model.total_tokens_trained != cfg["base_bptt_positions"] + last["train"]["added_bptt_positions"]:
        raise ValueError("Epoch-two checkpoint and training summary disagree")
    windows = []
    for offset, ids in dev_ids.items():
        pure = score(model, ids, bundle.chunk_memory, WARMUP, DEV_LENGTH)
        hits, checked = joint_probe(bundle, ids, ALPHAS)
        if len(hits) != pure["n"]:
            raise AssertionError("Pure and joint evaluation did not see the same targets")
        windows.append({"offset": offset, "pure": pure, "epoch1": baseline[offset],
                        "paired_against_epoch1": paired_metrics(baseline[offset], pure),
                        "joint_hits": hits.sum(0).tolist(), "rank_crosschecks": checked})
        print("DEV", offset, pure["ppl"], pure["top8"], hits.mean(0).tolist(), flush=True)
    chosen = max(range(len(ALPHAS)), key=lambda i: (windows[0]["joint_hits"][i], -abs(ALPHAS[i] - 0.45)))
    verify = pool_verify(windows[1:], chosen)
    passes = verify["ppl"] < FROZEN_PROTOCOL["ppl_below"] and max(verify["pure_top8"], verify["joint_top8"]) >= FROZEN_PROTOCOL["top8_at_least"]
    report = {"alphas": ALPHAS, "selection_offset": EVAL_OFFSETS[0], "selected_alpha": ALPHAS[chosen],
              "verification_offsets": EVAL_OFFSETS[1:], "verification": verify, "dev_gate": passes, "windows": windows}
    write_json(out / "alpha_development.json", report)
    print("CHOSEN", ALPHAS[chosen], verify, "gate", passes, flush=True)
    cases = [(f"{off}+{begin}", raw[off][begin:begin + PROMPT_LENGTH], seed)
             for off in EVAL_OFFSETS for begin in (460, 2400, 4200, 5600) for seed in (121, 242)]
    write_json(out / "development_rollouts.json", {"alpha": ALPHAS[chosen], "rows": quality_trials(bundle, cases, ALPHAS[chosen], 64)})
    if passes:
        manifest = {"protocol": FROZEN_PROTOCOL, "alpha": ALPHAS[chosen], "model": identify(path), "epoch1": identify(EPOCH1),
                    "dev": identify(out / "alpha_development.json"), "train": identify(train_summary),
                    "bundle": identify(CHECKPOINT),
                    "sources": [identify(ROOT / name) for name in (*SOURCES, "scripts/lm/eval_ffn_epoch2.py")]}
        write_json(out / "frozen.json", manifest)


def sealed(manifest_path, destination):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["protocol"] != FROZEN_PROTOCOL:
        raise ValueError("Evaluation protocol changed after development")
    for key in ("model", "epoch1", "dev", "train", "bundle"):
        spec = manifest[key]
        verify_hash(Path(spec["path"]), spec["sha256"])
    for spec in manifest["sources"]:
        verify_hash(Path(spec["path"]), spec["sha256"])
    if not json.loads(Path(manifest["dev"]["path"]).read_text(encoding="utf-8"))["dev_gate"]:
        raise ValueError("The frozen candidate did not pass the development gate")

    bundle = warmed_bundle()
    model = use_model(bundle, Path(manifest["model"]["path"]))
    text = read_slice(CORPUS, OFFSET, COUNT)
    ids = encode_text(text[SCORE[0] - WARMUP:SCORE[1]], bundle.vocab)
    pure = score(model, ids, bundle.chunk_memory, WARMUP, DEV_LENGTH)
    before = score(load_model(Path(manifest["epoch1"]["path"])), ids, bundle.chunk_memory, WARMUP, DEV_LENGTH)
    hits, checks = joint_probe(bundle, ids, (manifest["alpha"],))
    if len(hits) != pure["n"]:
        raise AssertionError("Joint and pure models used different reserved targets")
    joint = float(hits.mean())
    p3 = text.find("大上海时代广", 0, COUNT - 180)
    if p3 < 0:
        raise ValueError("Missing historical P3 in the reserved slice")
    cases = [(label, text[start:start + PROMPT_LENGTH], seed) for label, start, seed in (*PROMPTS, ("P3", p3, 14))]
    report = {"frozen": manifest, "pure": pure, "epoch1_pure": before, "pure_pair": paired_metrics(before, pure),
              "joint_top8": joint, "rank_crosschecks": checks,
              "passes": {"ppl": pure["ppl"] < FROZEN_PROTOCOL["ppl_below"],
                         "pure_top8": pure["top8"] >= FROZEN_PROTOCOL["top8_at_least"],
                         "joint_top8": joint >= FROZEN_PROTOCOL["top8_at_least"]},
              "rollouts": quality_trials(bundle, cases, manifest["alpha"], GENERATED)}
    write_json(destination, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train-summary", type=Path)
    action.add_argument("--frozen", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "sealed.json"
    if args.frozen:
        if destination.exists():
            parser.error("The reserved evaluation report already exists")
        sealed(args.frozen, destination)
    else:
        if (args.output_dir / "alpha_development.json").exists():
            parser.error("The development report already exists")
        development(args.train_summary, args.output_dir)
