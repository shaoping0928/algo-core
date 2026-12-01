"""Shadow paired continuations for a learned structural next-symbol proposal."""

import argparse
import gzip
import json
import pickle
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / "core").rglob("*"):
    if directory.is_dir() and "__pycache__" not in str(directory):
        sys.path.insert(0, str(directory))

from diagnose_rollout_context import decode, sample
from eval_future_observation_training import CHECKPOINT, StructuralSubstrateBundle, encode
from eval_online_history_feedback import BASE, BLOCK, WARMUP


MODEL_DIR = BASE / "online_history_16m"
DEFAULT_OFFSET = 259_500_000
DEFAULT_MIX_WEIGHT = 0.10
DEFAULT_LENGTH = 64


def rollout(bundle, model, prompt, draws, *, use_proposal, mix_weight):
    policy = bundle.class_policy
    history = []
    slow = np.zeros_like(policy.feature_map.embeddings_[0], dtype=np.float32)
    model.reset_state()

    def commit(symbol):
        history.append(int(symbol))
        chunk_id = bundle.chunk_memory.committed_chunk_id(history[-6:])
        model.observe(int(symbol), chunk_id=chunk_id)
        if use_proposal:
            nonlocal slow
            slow = policy.update_slow_state(slow, int(symbol))

    for symbol in prompt:
        commit(symbol)

    suffix = []
    decision_trace = []
    for draw in draws:
        base_map = model.predict_symbol_map(k=model.vocab_size)
        probs = np.zeros(model.vocab_size, dtype=np.float64)
        for symbol, probability in base_map.items():
            probs[int(symbol)] = float(probability)
        proposal_symbols = []
        proposal_probs = np.zeros(0, dtype=np.float64)
        if use_proposal:
            proposal_symbols, proposal_probs = policy.propose_next_symbols(
                history[-policy.class_ctx_len:],
                slow_state=slow,
                k=32,
                top_c=12,
            )
            probs *= 1.0 - mix_weight
            for symbol, probability in zip(proposal_symbols, proposal_probs):
                probs[int(symbol)] += mix_weight * float(probability)
        acts = np.arange(model.vocab_size, dtype=np.int32)
        symbol, _ = sample(acts, probs, float(draw))
        if use_proposal:
            base_order = sorted(base_map, key=base_map.get, reverse=True)[:5]
            mix_order = np.argsort(-probs)[:5]
            proposal_order = np.argsort(-np.asarray(proposal_probs))[:5]
            decision_trace.append({
                "step": len(suffix),
                "draw": float(draw),
                "selected": bundle.itos[int(symbol)],
                "base_top5": [[bundle.itos[int(i)], float(base_map.get(int(i), 0.0))]
                              for i in base_order],
                "proposal_top5": [[bundle.itos[int(proposal_symbols[j])], float(proposal_probs[j])]
                                  for j in proposal_order],
                "mixed_top5": [[bundle.itos[int(i)], float(probs[int(i)])]
                               for i in mix_order],
            })
        suffix.append(symbol)
        commit(symbol)

    trigrams = list(zip(suffix, suffix[1:], suffix[2:]))
    result = {
        "text": decode(bundle, suffix),
        "repeat_trigrams": len(trigrams) - len(set(trigrams)),
    }
    if use_proposal:
        result["decision_trace"] = decision_trace
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    parser.add_argument("--model", type=Path, help="Frozen SSM pickle; defaults to --models/base.pkl.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=DEFAULT_OFFSET)
    parser.add_argument("--count-per-window", type=int, default=24)
    parser.add_argument("--length", type=int, default=DEFAULT_LENGTH)
    parser.add_argument("--mix-weight", type=float, default=DEFAULT_MIX_WEIGHT)
    args = parser.parse_args()
    if args.count_per_window < 1 or args.length < 1 or not 0.0 <= args.mix_weight <= 1.0 or args.out.exists():
        parser.error("Use positive rollout sizes, a valid mixture weight, and a fresh output path")

    bundle = StructuralSubstrateBundle.load(str(args.checkpoint))
    model_path = args.model or (args.models / "base.pkl.gz")
    with gzip.open(model_path, "rb") as stream:
        model = pickle.load(stream)
    expected = bundle.stateful_policy
    actual_shape = (model.vocab_size, model.chunk_vocab_size, model.hidden_dim,
                    model.num_layers, model.fw_heads)
    expected_shape = (expected.vocab_size, expected.chunk_vocab_size, expected.hidden_dim,
                      expected.num_layers, expected.fw_heads)
    if actual_shape != expected_shape or not model._fitted:
        raise ValueError(f"SSM model is incompatible with the structural bundle: {actual_shape} != {expected_shape}")
    report = {
        "mode": "paired shadow rollout; proposal mixture forced for comparison, adoption gate not applied by this runner",
        "offset": args.offset,
        "model": str(model_path),
        "mixture_weight": args.mix_weight,
        "sampling_temperature": 0.65,
        "characters_per_rollout": args.length,
        "paired_rollouts": [],
    }
    for block_index in range(args.count_per_window):
        start = args.offset + int(block_index) * BLOCK
        ids = encode(args.corpus, bundle, start, WARMUP + 1 + args.length)
        prompt, reference = ids[:-args.length], ids[-args.length:]
        draws = np.random.default_rng(start).random(args.length)
        base = rollout(bundle, model, prompt, draws, use_proposal=False, mix_weight=args.mix_weight)
        proposed = rollout(bundle, model, prompt, draws, use_proposal=True, mix_weight=args.mix_weight)
        report["paired_rollouts"].append({
            "offset": start,
            "prompt_tail": decode(bundle, prompt[-96:]),
            "reference": decode(bundle, reference),
            "base": base,
            "class_transition_mix": proposed,
            "same_text": base["text"] == proposed["text"],
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(".part")
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.out)
    print(json.dumps({
        "rollouts": len(report["paired_rollouts"]),
        "different_text": sum(not row["same_text"] for row in report["paired_rollouts"]),
        "base_repeat_trigrams": sum(row["base"]["repeat_trigrams"] for row in report["paired_rollouts"]),
        "proposal_repeat_trigrams": sum(row["class_transition_mix"]["repeat_trigrams"]
                                         for row in report["paired_rollouts"]),
        "out": str(args.out),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
