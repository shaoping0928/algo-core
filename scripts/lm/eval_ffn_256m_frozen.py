"""Freeze and evaluate the final residual-FFN SSM on the existing reserved protocol."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from check_v4096_scale_convergence import write_json
from eval_v4096_256m_frozen import (
    CHECKPOINT, COUNT, GENERATED, OFFSET, PROMPTS, PROMPT_LENGTH, ROOT, SCORE, WARMUP,
    StructuralSubstrateBundle, load_model, np, paired_metrics, read_slice, rollout, score, verify_hash,
)


BASE = ROOT / "results" / "ssm_training_check"
ARCHIVE = BASE / "s2_v4096" / "retrain_256m" / "ssm_covered_256m.pkl.gz"
PROTOCOL = {"offset": OFFSET, "count": COUNT, "score": list(SCORE), "warmup": WARMUP,
            "prompt_length": PROMPT_LENGTH, "generated": GENERATED,
            "prompt_offsets_and_seeds": [list(p) for p in PROMPTS], "p3_seed": 14,
            "temperature": 0.65, "candidate_count": 8, "depth": 2, "beam_width": 5,
            "ppl_below": 33.0, "top8_at_least": 0.63}
SOURCES = (
    "scripts/lm/eval_ffn_256m_frozen.py", "scripts/lm/eval_v4096_256m_frozen.py",
    "scripts/lm/eval_future_observation_training.py", "scripts/lm/diagnose_rollout_context.py",
    "scripts/lm/check_v4096_scale_convergence.py", "core/legacy/memory/learnable_ssm_policy.py",
    "core/legacy/planning/context_decision.py", "core/legacy/memory/temp_context.py", "core/legacy/memory/structural_memory.py",
)


def identify(path):
    path = Path(path).resolve()
    with path.open("rb") as source:
        return {"path": str(path), "sha256": hashlib.file_digest(source, "sha256").hexdigest()}


def create_manifest(summary_path, destination):
    if destination.exists():
        raise FileExistsError(destination)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg, final = summary["config"], summary["checkpoints"][-1]
    if (cfg["base_coverage"], cfg["extension"], final["added"], cfg["ffn_dim"]) != (
        64_000_000, 192_000_000, 192_000_000, 1024,
    ):
        raise ValueError("Expected the terminal 256M snapshot of the fixed 64M residual SwiGLU continuation")
    models = {"ffn_64m": Path(cfg["initial_model"]), "single_head_256m": ARCHIVE,
              "ffn_256m": summary_path.parent / "ssm_covered_256m.pkl.gz"}
    historical = json.loads((BASE / "s2_v4096" / "frozen_256m.json").read_text(encoding="utf-8"))
    verify_hash(ARCHIVE, historical["models"]["256M"]["sha256"])
    for name, positions in (("ffn_64m", cfg["base_bptt_positions"]),
                             ("ffn_256m", cfg["base_bptt_positions"] + final["train"]["added_bptt_positions"])):
        model = load_model(models[name])
        if model.ffn_dim != cfg["ffn_dim"] or model.total_tokens_trained != positions:
            raise ValueError(f"{name} does not match the recorded architecture and training progress")
    manifest = {
        "training_summary": identify(summary_path), "bundle": identify(CHECKPOINT),
        "models": {key: identify(path) for key, path in models.items()},
        "sources": [identify(ROOT / source) for source in SOURCES], "protocol": PROTOCOL,
    }
    write_json(destination, manifest)


def evaluate(manifest_path, destination):
    if destination.exists():
        raise FileExistsError(destination)
    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL:
        raise ValueError("The reserved protocol differs from the frozen config")
    for spec in (frozen["training_summary"], frozen["bundle"], *frozen["models"].values(), *frozen["sources"]):
        verify_hash(Path(spec["path"]), spec["sha256"])
    models = {name: load_model(Path(spec["path"])) for name, spec in frozen["models"].items()}
    bundle = StructuralSubstrateBundle.load(frozen["bundle"]["path"])
    if any(model.vocab_size != len(bundle.vocab) or model.chunk_vocab_size != bundle.chunk_memory.n_multi_chunks + 1
           for model in models.values()):
        raise ValueError("Model vocabulary or chunk indices do not match the frozen symbol bundle")

    text = read_slice(ROOT.parent / "data/wiki_zhihu/corpus.txt", OFFSET, COUNT)
    p3 = text.find("大上海时代广", 0, COUNT - 180)
    if p3 < 0:
        raise RuntimeError("Historical P3 was not found in the reserved slice")
    ids = np.fromiter((bundle.vocab.get(char, 0) for char in text), dtype=np.int32)
    scores = {}
    for name, model in models.items():
        scores[name] = score(model, ids[SCORE[0] - WARMUP:SCORE[1]], bundle.chunk_memory,
                             WARMUP, WARMUP + SCORE[1] - SCORE[0])
        print(name, {k: v for k, v in scores[name].items() if k != "blocks"}, flush=True)

    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    continuations = {}
    for label, start, seed in (*PROMPTS, ("P3", p3, 14)):
        segment = ids[start:start + PROMPT_LENGTH + GENERATED]
        prompt = segment[:PROMPT_LENGTH].tolist()
        entry = {"offset": start, "seed": seed, "prompt": text[start:start + PROMPT_LENGTH],
                 "reference": text[start + PROMPT_LENGTH:start + PROMPT_LENGTH + GENERATED], "models": {}}
        for name, model in models.items():
            item = rollout(bundle, model, prompt, seed)
            item["longest_space_run"] = max((len(match[0]) for match in re.finditer(r" +", item["text"])), default=0)
            item["reference_nll"] = score(model, segment, bundle.chunk_memory, PROMPT_LENGTH, len(segment))["nll"]
            entry["models"][name] = item
        continuations[label] = entry
        print("ROLLOUT", label, flush=True)

    trial = scores["ffn_256m"]
    report = {"frozen": frozen, "ssm_only": scores, "rollout": continuations,
              "paired": {name: paired_metrics(scores[name], trial) for name in ("ffn_64m", "single_head_256m")},
              "passes_thresholds": {"ppl": trial["ppl"] < PROTOCOL["ppl_below"],
                                    "top8": trial["top8"] >= PROTOCOL["top8_at_least"]}}
    write_json(destination, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", type=Path, help="Training summary of the final 256M run")
    action.add_argument("--evaluate", type=Path, help="Existing frozen manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.freeze:
        create_manifest(args.freeze, args.output)
    else:
        evaluate(args.evaluate, args.output)


if __name__ == "__main__":
    main()
