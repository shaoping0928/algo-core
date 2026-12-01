"""Compare matched 32M baseline, distilled SSM, and online proposal continuations."""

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
sys.path.insert(0, str(ROOT / "scripts/lm"))

from eval_future_observation_training import CHECKPOINT, StructuralSubstrateBundle, encode
from eval_online_history_feedback import BLOCK, WARMUP
from eval_structural_proposal_rollouts import rollout


CORPUS = ROOT.parent / "data/wiki_zhihu/corpus.txt"
BASELINE_MODEL = ROOT / "results/ssm_training_check/structural_distill_32m/baseline_32m.pkl.gz"
DISTILLED_MODEL = ROOT / "results/ssm_training_check/structural_distill_32m/proposal_distill_32m.pkl.gz"
OFFSETS = (259_500_000, 259_550_000, 254_900_000)
COUNT_PER_WINDOW = 24
LENGTH = 64
MIX_WEIGHT = 0.05
TEMPERATURE = 0.65
OUT = ROOT / "results/ssm_training_check/structural_distill_32m/rollouts.json"


def load_model(path):
    with gzip.open(path, "rb") as stream:
        model = pickle.load(stream)
    if not model._fitted:
        raise ValueError(f"Unfitted model: {path}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--count-per-window", type=int, default=COUNT_PER_WINDOW)
    args = parser.parse_args()
    if args.out.exists() or args.count_per_window < 1:
        parser.error("Use a fresh output path and a positive count")

    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    models = {
        "baseline_32m": load_model(BASELINE_MODEL),
        "distilled_ssm": load_model(DISTILLED_MODEL),
    }
    entries = []
    for window_offset in OFFSETS:
        for block_index in range(args.count_per_window):
            start = window_offset + block_index * BLOCK
            ids = encode(CORPUS, bundle, start, WARMUP + 1 + LENGTH)
            prompt, reference = ids[:-LENGTH], ids[-LENGTH:]
            draws = np.random.default_rng(start).random(LENGTH)
            outputs = {}
            outputs["baseline_32m"] = rollout(
                bundle, models["baseline_32m"], prompt, draws,
                use_proposal=False, mix_weight=0.0,
            )
            outputs["distilled_ssm"] = rollout(
                bundle, models["distilled_ssm"], prompt, draws,
                use_proposal=False, mix_weight=0.0,
            )
            outputs["distilled_plus_online_proposal"] = rollout(
                bundle, models["distilled_ssm"], prompt, draws,
                use_proposal=True, mix_weight=MIX_WEIGHT,
            )
            entries.append({
                "offset": start,
                "window_offset": window_offset,
                "prompt_tail": "".join(bundle.itos[int(i)] for i in prompt[-96:]),
                "reference": "".join(bundle.itos[int(i)] for i in reference),
                "outputs": outputs,
            })
        print(json.dumps({"window": window_offset, "completed": args.count_per_window}), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": "matched shadow rollout; only distilled_plus_online_proposal uses inference-time mixture",
        "initial_checkpoint": str(CHECKPOINT),
        "training_summary": str(ROOT / "results/ssm_training_check/structural_distill_32m/summary.json"),
        "proposal_weight": MIX_WEIGHT,
        "sampling_temperature": TEMPERATURE,
        "characters_per_rollout": LENGTH,
        "paired_rollouts": entries,
    }
    pending = args.out.with_suffix(args.out.suffix + ".part")
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.out)

    modes = ("baseline_32m", "distilled_ssm", "distilled_plus_online_proposal")
    summary = {}
    for mode in modes:
        repeat = [r["outputs"][mode]["repeat_trigrams"] for r in entries]
        summary[mode] = {"repeat_trigrams": int(sum(repeat)), "mean_per_rollout": float(np.mean(repeat))}
    summary["n"] = len(entries)
    summary["out"] = str(args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
