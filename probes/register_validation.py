"""One factual fit per seed. Evaluate both write policies with frozen and matched Q."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from probes.register_lineage import frozen, run
from probes.register_shared import pattern_split


def compare(m, rows, offset, patterns, delay, rule, seed, out, *, holdout):
    reg = m.value.state_map
    _, test = pattern_split(seed)
    held = [i for i, p in enumerate(patterns) if holdout and (test == p).all(axis=1).any()]

    def score(projected=None):
        events = []
        record = frozen(m, offset, patterns, delay, trace=events)
        hits = [a == y for a, y in zip(record["decisions"], record["targets"])]
        result = dict(wins=sum(hits), ceiling=record["design_ceiling"], actions=record["decisions"])
        if reg.config.rolling_validation:
            result.update(reads=record["last_read"], kept=record["kept"])
        if holdout:
            result["held"] = sum(hits[i] for i in held)
        if reg.config.eviction_min_episodes:
            blocks = [events[i:i+delay+1] for i in range(0, len(events), delay+1)]
            stable = (reg.active_policy or reg).redundant_at
            result.update(
                operations=record["operations"],
                redundant_inputs=sum(e.redundant_input for e in events),
                evictions=sum(e.evicted_redundant for e in events),
                writes=[[i for i, e in enumerate(b) if e.written] for b in blocks],
                fixed_kept=[sum(stable.get(i) == b[i].payload for i in b[-2].retained)
                            for b in blocks])
            if reg.config.eviction_min_contexts:
                # Diagnose identical inputs that got different scores after
                # a head refit. Only factual feedback on executed actions.
                if projected is None:
                    projected = m.value.state_map.reinterpret(rows)
                seen = {}
                for row in projected:
                    if not row.signal.done:
                        continue
                    x = m.value.state_map.transform(row.state)
                    key = sha256(x.tobytes()).hexdigest()[:16]
                    by_action = seen.setdefault(key, {})
                    pair = by_action.setdefault(int(row.action), [0., 0])
                    pair[0] += float(m.value._reward(row.signal))
                    pair[1] += 1
                result.update(
                    terminal_support=seen,
                    margins=record["margins"],
                    final_inputs=record["input_ids"],
                    matched_blocks=sum(e.redundant_input and i not in stable
                                       for b in blocks for i, e in enumerate(b)),
                    matched_evictions=sum(e.evicted_redundant and e.evicted not in stable
                                          for e in events))
        return result

    # Only the opposite policy needs a refit. Neither diagnostic fit updates
    # the original operating policy, world or factual action value estimates.
    selected = score()
    other = copy(reg.active_policy or reg)
    other.value_graph = reg.value_graph
    other.config = replace(reg.config, validate_accumulation=False,
                           rolling_validation=False,
                           accumulate=not reg.accumulation_enabled)
    value = m.value
    saved = vars(value).copy()
    controls = {}
    try:
        value.state_map = other
        fixed = score()
        value.weights = value.target_weights = value.pain_weights = None
        projected = other.reinterpret(rows)
        value.fit(projected)
        matched = score(projected)
        if reg.config.eviction_min_episodes:
            # Same facts, same selected reduction setting. Remove only
            # eviction, then give that operating policy a matching Q.
            control = copy(other)
            control.config = replace(other.config, accumulate=reg.accumulation_enabled,
                                     eviction_min_contexts=0)
            value.state_map = control
            if reg.config.eviction_min_contexts:
                controls["evidence"] = {t: dict(contexts=e.contexts, protected=e.protected)
                                        for t, e in control.matched_evidence.items()}
                # Diagnostic only. Does credit protect useful variants or
                # retain irrelevant ones? Never change the active tables.
                shadow = copy(control)
                shadow.config = replace(control.config,
                                        eviction_min_contexts=reg.config.eviction_min_contexts)
                shadow.matched_evidence = {t: replace(e, protected=False)
                                           for t, e in control.matched_evidence.items()}
                value.state_map = shadow
                value.weights = value.target_weights = value.pain_weights = None
                projected = shadow.reinterpret(rows)
                value.fit(projected)
                controls["unprotected"] = score(projected)
                value.state_map = control
                value.weights = value.target_weights = value.pain_weights = None
                projected = control.reinterpret(rows)
                value.fit(projected)
                controls["fixed_only"] = score(projected)
            control.config = replace(control.config, eviction_min_episodes=0)
            value.weights = value.target_weights = value.pain_weights = None
            projected = control.reinterpret(rows)
            value.fit(projected)
            controls["without_eviction"] = score(projected)
    finally:
        vars(value).update(saved)
    assert selected == score()
    return dict(seed=seed, rule=rule, validation=asdict(reg.accumulation_report),
                held_indices=held, selected=selected, other_frozen=fixed,
                raw=matched if reg.accumulation_enabled else selected,
                merged=selected if reg.accumulation_enabled else matched, **controls)


def trial(job):
    seed, rule, delay, out, holdout, followup, eviction, cue_offset, contexts = job
    return run(("credit", seed, "serial", rule, delay, out),
               credit_probe=partial(compare, holdout=holdout),
               credit_mode="history", holdout=holdout, followup_episodes=followup,
               cue_offset=cue_offset,
               register_options=dict(explore_pairs=True, accumulate=True,
                                     eviction_min_episodes=eviction,
                                     eviction_min_contexts=contexts,
                                     validate_accumulation=True, rolling_validation=bool(followup)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=9210001)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--delay", type=int, default=64)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--followup", type=int, default=0)
    p.add_argument("--eviction-min-episodes", type=int, default=0)
    p.add_argument("--eviction-min-contexts", type=int, default=0)
    p.add_argument("--cue-offset", type=int, default=0)
    args = p.parse_args()
    if args.followup and args.followup < 2:
        p.error("followup validation needs at least two complete episodes")
    if not 0 <= args.cue_offset <= args.delay - 5:
        p.error("all five observations must arrive before the decision")
    rules = ("first", "last", "xor", "majority")
    jobs = [(args.start + 1000*i, rule, args.delay, args.out, args.holdout, args.followup,
             args.eviction_min_episodes, args.cue_offset, args.eviction_min_contexts)
            for i in range(args.seeds) for rule in rules]
    records = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for r in pool.map(trial, jobs):
            records.append(r)
            print(r["seed"], r["rule"], r["validation"]["accepted"], r["selected"]["wins"], flush=True)
    summary = {}
    fields = ("wins", "held", "ceiling") if args.holdout else ("wins", "ceiling")
    arms = ["raw", "merged", "selected", "other_frozen"]
    if args.followup:
        arms.append("unchanged_gate")
    if args.eviction_min_episodes:
        arms.append("without_eviction")
    if args.eviction_min_contexts:
        arms.extend(("fixed_only", "unprotected"))
    for rule in rules:
        group = [r for r in records if r["rule"] == rule]
        summary[rule] = {key: {field: sum(r[key][field] for r in group)
                               for field in fields}
                         for key in arms}
        print(rule, summary[rule])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(holdout=args.holdout, delay=args.delay, followup=args.followup,
                                        eviction_min_episodes=args.eviction_min_episodes, cue_offset=args.cue_offset,
                                        eviction_min_contexts=args.eviction_min_contexts,
                                        summary=summary, records=records), indent=2))
