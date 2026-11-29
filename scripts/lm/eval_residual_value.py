"""Score first actions by the return the local stage does not already expect.

The action value minus the stage-only value is fit on the first 48M characters.
A later 16M slice checks whether the nominal interval covers the realized
suffix. Intervals that stay too wide after that correction do not change the
ranking. Development prompts compare this residual with the local policy.
The sealed span at 260M is not read.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import decode, sample, start_episode
from diagnose_sibling_value import readout_tables
from eval_supported_value_64m import fit_kernel
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_sibling_first_action import suffix_feedback
from eval_stage_exit_shadow import MAX_WINDOW, outcomes
from multiscale_stage_model import stage_descriptors
from stage_exit_kernel import StageExitKernel

OUT = BASE / "multiscale_stage_16m/sibling_value"
FIT_CHARS = 48_000_000
CALIBRATE = (48_000_000, 64_000_000)
STEPS = 24
PROMPTS = 4
WEIGHT = 0.5
MAX_WIDTH = 1.0


def moments(estimate):
    """Return the mean, the spread of one future suffix, and the sample size."""
    if estimate.episodes <= 0 or estimate.feedback_mass <= 0:
        return None
    mean = float(estimate.feedback_sum / estimate.feedback_mass)
    second = float(estimate.feedback_square / estimate.feedback_mass)
    spread = float(np.sqrt(max(0.0, second - mean * mean)))
    return mean, spread, int(estimate.episodes)


def prediction_width(stat):
    mean, spread, count = stat
    scale = np.sqrt(1.0 + 1.0 / max(count, 1))
    return 2.0 * 1.96 * spread * scale


def future_return(tokens, start, tables):
    pair, totals, marginal = tables
    stop = min(len(tokens) - 1, start + 32)
    if stop <= start:
        return None
    prev, nxt = tokens[start - 1:stop - 1], tokens[start:stop]
    valid = nxt > 0
    if not valid.any():
        return None
    score = np.log((pair[prev, nxt] + 16.0 * marginal[nxt]) / (totals[prev] + 16.0))
    return float(score[valid].mean())


def calibrate(ids, embeddings, encoder, kernel, tables):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    chosen = blocks[:: max(len(blocks) // 2000, 1)]
    errors = []
    for block in chosen:
        ends, _, features = stage_descriptors(embeddings[block][None], stride=8)
        origin = int(ends[len(ends) // 2])
        if origin + 33 >= WIDTH:
            continue
        leaf = int(encoder.encode(features)[0, len(ends) // 2])
        action = int(block[origin + 1])
        predicted = moments(kernel.predict(leaf, (action,), 32))
        realized = future_return(block, origin + 1, tables)
        if predicted is None or predicted[1] <= 1e-8 or realized is None:
            continue
        scale = np.sqrt(1.0 + 1.0 / predicted[2])
        errors.append(abs(realized - predicted[0]) / (predicted[1] * scale))
    errors = np.asarray(errors, dtype=float)
    if not len(errors):
        return 1.0, {"samples": 0}
    inflation = float(np.quantile(errors, 0.95) / 1.96)
    covered = float(np.mean(errors <= 1.96))
    covered_after = float(np.mean(errors <= 1.96 * max(inflation, 1.0)))
    return max(inflation, 1.0), {
        "samples": int(len(errors)),
        "nominal_coverage": covered,
        "inflation": max(inflation, 1.0),
        "coverage_after": covered_after,
    }


def choose(ctrl, history, slow, embeddings, encoder, kernel, inflation, weight):
    actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
    actions = list(map(int, actions))
    local = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
    window = np.asarray(history[-32:], dtype=np.int64)
    _, _, features = stage_descriptors(embeddings[window][None], stride=8)
    leaf = int(encoder.encode(features)[0, 0])
    base = moments(kernel.predict(leaf, (), 32))
    residual = np.zeros(len(actions))
    known = np.zeros(len(actions), dtype=bool)
    if base is not None and weight:
        for index, action in enumerate(actions):
            action_value = moments(kernel.predict(leaf, (action,), 32))
            if action_value is None:
                continue
            if prediction_width(action_value) * inflation > MAX_WIDTH:
                continue
            residual[index] = action_value[0] - base[0]
            known[index] = True
    adjusted = local.copy()
    if known.any():
        centered = residual[known] - residual[known].mean()
        adjusted[known] = local[known] + weight * centered / (centered.std() + 1e-6)
        if not known[int(np.argmax(adjusted))]:
            adjusted = local
    changed = int(np.argmax(adjusted)) != int(np.argmax(local))
    return actions, adjusted - np.logaddexp.reduce(adjusted), changed


def rollouts(bundle, ids, embeddings, encoder, kernel, inflation):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    for index in np.linspace(8, len(blocks) - 2, 4, dtype=int):
        block = blocks[index]
        prompt = block[:128].tolist()
        reference = block[128 + STEPS:128 + STEPS + 32]
        draws = np.random.default_rng(118 + int(index)).random(STEPS)
        episode = {"block": int(index)}
        for name, weight in (("local", 0.0), ("residual", 1.0)):
            ctrl, slow = start_episode(bundle, prompt)
            history, produced, changed = list(prompt), [], 0
            for draw in draws:
                actions, logp, active = choose(
                    ctrl, history, slow, embeddings, encoder, kernel, inflation, weight,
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
    embeddings = bundle.stage_model.feature_map.embeddings_
    print("ENCODE", flush=True)
    raw = encode(bundle, read_slice(CORPUS, 0, CALIBRATE[1]))
    raw = raw[:len(raw) // WIDTH * WIDTH]
    tables = readout_tables(raw[:1_000_000], bundle.vocab_size)
    print("FIT", flush=True)
    kernel = fit_kernel(raw[:FIT_CHARS], embeddings, stage["encoder"], stage["parent"], tables)
    inflation, calibration = calibrate(raw[CALIBRATE[0]:], embeddings, stage["encoder"], kernel, tables)
    print("CALIBRATION", json.dumps(calibration), flush=True)
    report = {"fit_chars": FIT_CHARS, "calibration": calibration, "max_interval_width": MAX_WIDTH,
              "development": {}}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = rollouts(bundle, ids, embeddings, stage["encoder"], kernel, inflation)
        local = np.asarray([row["local"]["repeated_trigrams"] for row in rows])
        residual = np.asarray([row["residual"]["repeated_trigrams"] for row in rows])
        local_nll = np.asarray([row["local"]["reference_tail_nll"] for row in rows])
        residual_nll = np.asarray([row["residual"]["reference_tail_nll"] for row in rows])
        report["development"][str(offset)] = {
            "repeated_trigrams": {"local": int(local.sum()), "residual": int(residual.sum())},
            "reference_tail_nll": {"local": float(local_nll.mean()), "residual": float(residual_nll.mean())},
            "changed_steps": int(sum(row["residual"]["changed_steps"] for row in rows)),
            "prompts": rows,
        }
    path = OUT / "residual_value.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
