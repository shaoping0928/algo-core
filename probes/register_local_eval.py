"""Factor local readout and spare pair reads over one factual training run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
import json
from pathlib import Path

from probes.register_lineage import frozen, run
from probes.register_shared import pattern_split


def compare(m, rows, offset, patterns, delay, rule, seed, out):
    head = m.value
    reg = head.state_map
    _, test = pattern_split(seed)
    held = [i for i, p in enumerate(patterns) if (test == p).all(axis=1).any()]
    saved = vars(head).copy()
    capacity = head.local_value_capacity

    def score():
        trace = []
        f = frozen(m, offset, patterns, delay, trace=trace)
        last = trace[delay::delay+1]
        return dict(
            wins=f["wins"], ceiling=f["design_ceiling"], ops=f["operations"],
            held=sum(f["decisions"][i] == f["targets"][i] for i in held),
            double=sum(bool(last[i].second_read) for i in held),
            reads=[f["last_read"][i] for i in held],
            kept=[f["kept"][i] for i in held],
            inputs=[f["input_ids"][i] for i in held],
            actions=[f["decisions"][i] for i in held],
            margins=[f["margins"][i] for i in held],
            forecast=[last[i].pair_forecast for i in held],
            support=[last[i].forecast_support for i in held],
        )

    result = dict(seed=seed, rule=rule, held_indices=held,
                  accumulation=reg.accumulation_enabled,
                  targets=[int(m.env_factory(offset+i).answer()) for i in held])
    try:
        result["both"] = score()
        head.local_value_capacity = 0
        result["pair"] = score()
        control = copy(reg.active_policy)
        control.value_graph = reg.value_graph
        control.config = replace(control.config, predictive_pairs=False)
        head.state_map = control
        head.weights = head.target_weights = head.pain_weights = None
        head.local_value_capacity = capacity
        head.fit(control.reinterpret(rows))
        result["local"] = score()
        head.local_value_capacity = 0
        result["base"] = score()
        for a, b in (("both", "pair"), ("local", "base")):
            assert result[a]["inputs"] == result[b]["inputs"]
            assert result[a]["ops"] == result[b]["ops"]
    finally:
        vars(head).update(saved)
    assert result["both"] == score()
    return result


def trial(job):
    seed, rule, args = job
    return run(("credit", seed, "serial", rule, args.delay, args.out),
               credit_probe=compare, credit_mode="history", holdout=True,
               followup_episodes=96, cue_offset=args.cue_offset,
               local_value_capacity=args.capacity,
               register_options=dict(explore_pairs=True, accumulate=True,
                                     validate_accumulation=True, rolling_validation=True,
                                     eviction_min_episodes=8, eviction_min_contexts=4,
                                     predictive_pairs=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--delay", type=int, default=16)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--cue-offset", type=int, default=0)
    p.add_argument("--capacity", type=int, default=256)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    if not 0 <= args.cue_offset <= args.delay - 5:
        p.error("all five observations must arrive before the decision")
    rules = ("first", "last", "xor", "majority")
    jobs = [(args.start + i*1000, rule, args) for i in range(args.seeds) for rule in rules]
    arms = ("base", "local", "pair", "both")
    with ProcessPoolExecutor(args.jobs) as pool:
        records = list(pool.map(trial, jobs))
    summary = {}
    for rule in rules:
        group = [r for r in records if r["rule"] == rule]
        summary[rule] = {a: {k: sum(r[a][k] for r in group)
                             for k in ("held", "wins", "ceiling", "double", "ops")} for a in arms}
        print(rule, summary[rule])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(delay=args.delay, cue_offset=args.cue_offset,
                                        capacity=args.capacity, records=records, summary=summary),
                                   indent=2, allow_nan=False))
