"""One memory-task run with the online stage memory (for parallel sweeps)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from evaluator import run_seed  # noqa: E402

CHAIN = dict(
    decision="chained",
    chain_chunk_size=2,
    chain_hops=3,
    chain_beam_width=4,
    chain_max_hops=5,
    chain_wide_beam_width=6,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="memory")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--worlds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=120)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--outcome-weight", type=float, default=0.0)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    chain = dict(CHAIN)
    if int(args.beam) > 0:
        chain["chain_beam_width"] = int(args.beam)
        chain["chain_wide_beam_width"] = int(args.beam)

    row = run_seed(dict(
        env=args.env,
        seed=int(args.seed),
        steps=int(args.steps),
        epochs=5,
        max_nodes=5000,
        coverage=0.1,
        cap=int(args.cap),
        lag=0,
        live_memory_nodes=int(args.nodes),
        live_memory_threshold=float(args.threshold),
        outcome_weight=float(args.outcome_weight),
        eval_seeds=list(range(200, 200 + int(args.worlds))),
        eval_episodes=1,
        **chain,
    ))
    passes = [int(item["passes"]) for item in row["evals"]]
    summary = dict(
        env=args.env, seed=int(args.seed), nodes=int(args.nodes),
        threshold=float(args.threshold), outcome_weight=float(args.outcome_weight),
        beam=int(args.beam), passes=passes,
        mean=float(np.mean(passes)),
    )
    print(json.dumps(summary))
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
