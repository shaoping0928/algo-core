"""Compare frozen V4096 SSM checkpoints on the reserved evaluation and prompts."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle

from diagnose_rollout_context import decode, start_episode
from eval_future_observation_training import CHECKPOINT, ROOT, StructuralSubstrateBundle, np, read_slice, readout_states


OFFSET = 260_000_000
COUNT = 20_000
WARMUP = 384
SCORE = (5000, 11000)
PROMPTS = (("P1", 16367, 12), ("P2", 19122, 13))
PROMPT_LENGTH, GENERATED = 60, 100


def load_model(path):
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def score(model, ids, memory, start, stop, *, block=250):
    tokens = ids[:stop]
    known = tokens > 0
    chunks = memory.match_stream_chunks(tokens)
    # An unknown symbol breaks chunk matching and does not advance the live SSM.
    readouts = readout_states(model, tokens[None, known], chunks[None, known])[0]
    states = np.concatenate((np.zeros((1, model.hidden_dim), dtype=readouts.dtype), readouts))
    prior_count = np.cumsum(known) - known
    target = tokens[start:stop]
    blocks, loss_total, count = [], 0.0, 0
    hits1 = hits8 = 0
    for begin in range(0, len(target), block):
        end = min(begin + block, len(target))
        chosen = target[begin:end]
        valid = chosen > 0
        chosen = chosen[valid]
        logits = states[prior_count[start + begin:start + end][valid]] @ model.W_out_ + model.b_out_
        logits[:, 0] = -np.inf
        shifted = logits - logits.max(axis=1, keepdims=True)
        picked = shifted[np.arange(len(chosen)), chosen]
        loss = float((np.log(np.exp(shifted).sum(axis=1)) - picked).sum(dtype=np.float64))
        count += len(chosen)
        loss_total += loss
        top1 = int(np.count_nonzero(logits.argmax(axis=1) == chosen))
        top8_ids = np.argpartition(-logits, 7, axis=1)[:, :8]
        top8 = int(np.count_nonzero(np.any(top8_ids == chosen[:, None], axis=1)))
        hits1 += top1
        hits8 += top8
        blocks.append({"n": len(chosen), "loss": loss, "top8": top8})
    return {"n": count, "unk": stop - start - count, "nll": loss_total / count,
            "ppl": math.exp(loss_total / count), "top1": hits1 / count, "top8": hits8 / count,
            "blocks": blocks}


def rollout(bundle, model, prompt, rng_seed):
    bundle.stateful_policy = model
    bundle.temp_memory.attach_stateful_policy(model)
    ctrl, slow = start_episode(bundle, prompt, float(bundle.metadata["union_blend_alpha_dev"]))
    rng = np.random.RandomState(rng_seed)
    history = list(prompt)
    generated = []
    for _ in range(GENERATED):
        ids, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=8, depth=2, beam_width=5)
        mask = np.asarray(ids) > 0
        local = np.power(np.clip(probs[mask], 1e-12, 1.0), 1.0 / 0.65)
        token = int(rng.choice(np.asarray(ids)[mask], p=local / local.sum()))
        generated.append(token)
        history.append(token)
        bundle.temp_memory.observe(token, source="self")
        slow = bundle.class_policy.update_slow_state(slow, token)
    trigrams = Counter(zip(generated, generated[1:], generated[2:]))
    return {"text": decode(bundle, generated), "ids": generated, "unique": len(set(generated)),
            "repeated_trigrams": sum(n - 1 for n in trigrams.values()),
            "spaces": decode(bundle, generated).count(" ")}


def paired_metrics(reference, trial):
    n = np.asarray([item["n"] for item in reference["blocks"]])
    np.testing.assert_array_equal(n, [item["n"] for item in trial["blocks"]])
    draws = np.random.default_rng(602).integers(len(n), size=(5000, len(n)))
    output = {}
    for field in ("loss", "top8"):
        difference = (np.asarray([item[field] for item in trial["blocks"]])
                      - np.asarray([item[field] for item in reference["blocks"]]))
        values = difference[draws].sum(axis=1) / n[draws].sum(axis=1)
        output[field] = {"delta": float(difference.sum() / n.sum()),
                         "paired_block_bootstrap_95": np.quantile(values, (0.025, 0.975)).tolist()}
    return output


def verify_hash(path, expected):
    with path.open("rb") as blob:
        if hashlib.file_digest(blob, "sha256").hexdigest() != expected:
            raise RuntimeError(f"file changed after the evaluation was frozen: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("the one-time reserved report already exists")
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    verify_hash(Path(__file__), frozen["evaluator_sha256"])
    paths = {name: Path(spec["path"]) for name, spec in frozen["models"].items()}
    if set(paths) != {"160M", "256M"}:
        parser.error("the frozen comparison requires the 160M and 256M checkpoints")
    for name, path in paths.items():
        verify_hash(path, frozen["models"][name]["sha256"])
    verify_hash(CHECKPOINT, frozen["bundle_sha256"])
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    models = {name: load_model(path) for name, path in paths.items()}
    assert all(m.vocab_size == 4096 and m.chunk_vocab_size == bundle.chunk_memory.n_multi_chunks + 1 for m in models.values())
    text = read_slice(ROOT.parent / "data/wiki_zhihu/corpus.txt", OFFSET, COUNT)
    p3 = text.find("大上海时代广", 0, COUNT - 180)
    if p3 < 0:
        raise RuntimeError("historical P3 was not found in the reserved slice")
    ids = np.fromiter((bundle.vocab.get(char, 0) for char in text), dtype=np.int32)
    reports = {"frozen": frozen, "offset": OFFSET, "scored": SCORE, "warmup": WARMUP,
               "thresholds": {"ppl_below": 33.0, "top8_at_least": 0.63}, "ssm_only": {}, "rollout": {}}
    for name, model in models.items():
        result = score(model, ids[SCORE[0] - WARMUP:SCORE[1]], bundle.chunk_memory,
                       WARMUP, WARMUP + SCORE[1] - SCORE[0])
        reports["ssm_only"][name] = result
        print("SCORE", name, {key: value for key, value in result.items() if key != "blocks"}, flush=True)
    reference, final = (reports["ssm_only"][name] for name in ("160M", "256M"))
    reports["paired"] = paired_metrics(reference, final)
    reports["passes_thresholds"] = {"ppl": final["ppl"] < 33, "top8": final["top8"] >= 0.63}
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    for label, start, seed in (*PROMPTS, ("P3", p3, 14)):
        segment = ids[start:start + PROMPT_LENGTH + GENERATED]
        prompt = segment[:PROMPT_LENGTH].tolist()
        entry = {"offset": start, "seed": seed, "prompt": text[start:start + PROMPT_LENGTH],
                 "reference": text[start + PROMPT_LENGTH:start + PROMPT_LENGTH + GENERATED], "models": {}}
        for name, model in models.items():
            item = rollout(bundle, model, prompt, seed)
            item["reference_nll"] = score(model, segment, bundle.chunk_memory, PROMPT_LENGTH, len(segment))["nll"]
            entry["models"][name] = item
        reports["rollout"][label] = entry
        print("ROLLOUT", label, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".part")
    pending.write_text(json.dumps(reports, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    print("WROTE", args.output, flush=True)


if __name__ == "__main__":
    main()
