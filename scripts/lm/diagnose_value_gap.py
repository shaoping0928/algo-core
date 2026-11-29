"""Compare the value used during a continuation with the return that actually followed.

Predicted value is the training mean for the current stage and first action.
The corpus truth is the mean log probability of the next 32 observed characters,
the same quantity stored at training time. A generated continuation is scored
with that same log probability after the fact. Unsupported actions stay unknown.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import decode, sample, start_episode
from diagnose_sibling_value import readout_tables
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from eval_supported_value_64m import PROMPTS, STEPS, TRAIN, WEIGHT, fit_kernel
from multiscale_stage_model import stage_descriptors

OUT = BASE / "multiscale_stage_16m/sibling_value"
HORIZON = 32


def future_return(tokens, start, tables):
    pair, totals, marginal = tables
    stop = min(len(tokens) - 1, start + HORIZON)
    if stop <= start:
        return None
    prev, nxt = tokens[start - 1:stop - 1], tokens[start:stop]
    valid = nxt > 0
    if not valid.any():
        return None
    score = np.log((pair[prev, nxt] + 16.0 * marginal[nxt]) / (totals[prev] + 16.0))
    return float(score[valid].mean())


def candidates(ctrl, history, slow, embeddings, encoder, kernel):
    actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
    actions = list(map(int, actions))
    local = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
    window = np.asarray(history[-32:], dtype=np.int64)
    _, _, features = stage_descriptors(embeddings[window][None], stride=8)
    leaf = int(encoder.encode(features)[0, 0])
    values = np.full(len(actions), np.nan)
    intervals = []
    for index, action in enumerate(actions):
        estimate = kernel.predict(leaf, (action,), HORIZON)
        if estimate.episodes > 0 and estimate.feedback_mass > 0:
            mean = float(estimate.feedback_sum / estimate.feedback_mass)
            second = float(estimate.feedback_square / estimate.feedback_mass)
            error = np.sqrt(max(0.0, second - mean * mean) / estimate.episodes)
            values[index] = mean
            intervals.append([mean - 1.96 * error, mean + 1.96 * error])
        else:
            intervals.append(None)
    known = np.isfinite(values)
    adjusted = local.copy()
    if known.any():
        centered = values[known] - values[known].mean()
        adjusted[known] = local[known] + WEIGHT * centered / (centered.std() + 1e-6)
        if not known[int(np.argmax(adjusted))]:
            adjusted = local.copy()
    return actions, local, adjusted, values, intervals


def trace_prompt(bundle, block, seed, embeddings, encoder, kernel, tables):
    prompt = block[:128].tolist()
    draws = np.random.default_rng(seed).random(STEPS)
    ctrl, slow = start_episode(bundle, prompt)
    history = list(prompt)
    steps = []
    for step, draw in enumerate(draws):
        actions, local, adjusted, values, intervals = candidates(
            ctrl, history, slow, embeddings, encoder, kernel,
        )
        local_choice = actions[int(np.argmax(local))]
        guided_choice = actions[int(np.argmax(adjusted))]
        taken, _ = sample(actions, np.exp(adjusted - np.logaddexp.reduce(adjusted)), draw)
        truth = int(block[128 + step])
        true_index = actions.index(truth) if truth in actions else None
        predicted_truth = None if true_index is None or not np.isfinite(values[true_index]) else float(values[true_index])
        realized = future_return(block, 128 + step, tables)
        taken_index = actions.index(taken)
        on_corpus = list(history[128:]) == list(block[128:128 + step])
        steps.append({
            "step": step,
            "on_corpus": on_corpus,
            "truth": decode(bundle, [truth]),
            "local": decode(bundle, [local_choice]),
            "guided": decode(bundle, [guided_choice]),
            "taken": decode(bundle, [taken]),
            "changed": guided_choice != local_choice,
            "predicted_truth": predicted_truth if on_corpus else None,
            "truth_interval": intervals[true_index] if on_corpus and true_index is not None else None,
            "realized_corpus": realized if on_corpus else None,
            "gap": None if not on_corpus or predicted_truth is None or realized is None else predicted_truth - realized,
            "predicted_taken": None if not np.isfinite(values[taken_index]) else float(values[taken_index]),
        })
        bundle.temp_memory.observe(taken, source="self")
        slow = bundle.class_policy.update_slow_state(slow, taken)
        history.append(taken)
    for step in steps:
        actual = future_return(np.asarray(history), 128 + step["step"], tables)
        step["realized_taken"] = actual
        step["taken_gap"] = None if step["predicted_taken"] is None or actual is None else step["predicted_taken"] - actual
    return history, steps


def summarize_steps(steps):
    comparable = [step for step in steps if step["gap"] is not None]
    taken = [step for step in steps if step["taken_gap"] is not None]
    gaps = np.asarray([step["gap"] for step in comparable], dtype=float)
    taken_gaps = np.asarray([step["taken_gap"] for step in taken], dtype=float)
    inside = [step for step in comparable if step["truth_interval"]
              and step["truth_interval"][0] <= step["realized_corpus"] <= step["truth_interval"][1]]
    return {
        "steps": len(steps),
        "changed": sum(step["changed"] for step in steps),
        "corpus_supported_steps": len(comparable),
        "mean_corpus_gap": float(gaps.mean()) if comparable else None,
        "mean_absolute_corpus_gap": float(np.abs(gaps).mean()) if comparable else None,
        "corpus_inside_interval": len(inside),
        "mean_taken_gap": float(taken_gaps.mean()) if taken else None,
        "mean_absolute_taken_gap": float(np.abs(taken_gaps).mean()) if taken else None,
        "mean_taken_gap_when_changed": float(np.mean([step["taken_gap"] for step in taken if step["changed"]]))
        if any(step["changed"] and step["taken_gap"] is not None for step in taken) else None,
        "mean_taken_gap_when_kept": float(np.mean([step["taken_gap"] for step in taken if not step["changed"]]))
        if any((not step["changed"]) and step["taken_gap"] is not None for step in taken) else None,
    }


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(BASE / "multiscale_stage_16m/stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    raw = encode(bundle, read_slice(CORPUS, 0, TRAIN))
    tables = readout_tables(raw[:1_000_000], bundle.vocab_size)
    print("FIT", flush=True)
    kernel = fit_kernel(raw[:len(raw) // WIDTH * WIDTH], embeddings, stage["encoder"], stage["parent"], tables)
    report = {"train_chars": TRAIN, "development": {}}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
        episodes = []
        for index in np.linspace(8, len(blocks) - 2, PROMPTS, dtype=int):
            history, steps = trace_prompt(
                bundle, blocks[index], 118 + int(index), embeddings, stage["encoder"], kernel, tables,
            )
            summary = summarize_steps(steps)
            summary["text"] = decode(bundle, history[128:])
            summary["examples"] = [step for step in steps if step["changed"] or (step["gap"] is not None and abs(step["gap"]) > 1.5)][:6]
            episodes.append(summary)
            print("TRACE", offset, json.dumps(summary, ensure_ascii=False), flush=True)
        pooled = [step for episode in episodes for step in episode["examples"]]
        report["development"][str(offset)] = {
            "prompts": [{key: value for key, value in episode.items() if key != "examples"} for episode in episodes],
        }
    path = OUT / "value_gap_64m.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
