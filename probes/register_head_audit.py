"""Freeze the memory policy and isolate shared Q fitting from bootstrap targets."""
import argparse
import json
from pathlib import Path

from probes.register_lineage import frozen, run
from probes.register_shared import pattern_split


def audit(m, rows, offset, patterns, delay, rule, seed, out):
    head = m.value
    projected = head.state_map.reinterpret(rows)
    _, test = pattern_split(seed)
    held = [i for i, p in enumerate(patterns) if (test == p).all(axis=1).any()]

    def score():
        f = frozen(m, offset, patterns, delay)
        return {str(i): [f["targets"][i], f["decisions"][i],
                         round(f["margins"][i], 6), f["input_ids"][i]] for i in held}

    results = {"active": score()}
    saved = vars(head).copy()
    try:
        for name, batch, gamma in (
            ("replay", projected, head.gamma),
            ("no_bootstrap", projected, 0.),
            ("terminal_only", [r for r in projected if r.signal.done], head.gamma),
        ):
            head.gamma = gamma
            head.weights = head.target_weights = head.pain_weights = None
            head.fit(batch)
            results[name] = score()
            assert all(row[3] == results["active"][i][3] for i, row in results[name].items())
    finally:
        vars(head).update(saved)
    assert results["active"] == score() == results["replay"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print({k: sum(y == a for y, a, *_ in v.values()) for k, v in results.items()})
    # The common collector also reports the result of changing its gate.
    # Neither alternative operating policy was run here.
    return dict(merged=None, raw=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rule", choices=("first", "last", "xor", "majority"), required=True)
    parser.add_argument("--delay", type=int, default=16)
    parser.add_argument("--cue-offset", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.cue_offset <= args.delay - 5:
        parser.error("all five observations must arrive before the decision")
    run(("credit", args.seed, "serial", args.rule, args.delay, args.out),
        credit_probe=audit, credit_mode="history", holdout=True, followup_episodes=96,
        cue_offset=args.cue_offset,
        register_options=dict(explore_pairs=True, accumulate=True,
                              validate_accumulation=True, rolling_validation=True,
                              eviction_min_episodes=8, eviction_min_contexts=4))
