"""Diagnostic only. Compare internal operations using a single factual fit.

python -m probes.register_arch_audit --out results/register_arch_audit --jobs 8
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from probes.register_lineage import frozen, run


def ceiling(blocks, labels, cut):
    # Give the decoder even the unseen suffix. A collision here cannot be
    # undone by later observations. Keep slot order, write time and type.
    counts = {}
    for block, label in zip(blocks, labels):
        slots = tuple((s, block[s].payload) for s in block[cut].retained)
        suffix = tuple(e.query for e in block[cut+1:])
        counts.setdefault((slots, suffix), [0, 0])[label] += 1
    return sum(max(c) for c in counts.values())


def evaluate(m, offset, patterns, delay, *, reference=None, capture=False):
    reg = m.value.state_map
    events, controlled = [], []
    original = m.policy.act
    calls = 0

    def act(state, history=None):
        nonlocal calls
        i, t = divmod(calls, delay + 1)
        calls += 1
        if t == delay and reference is not None:
            old = reference[i][-1]
            fixed = replace(state, info=dict(state.info, register_read=old.read,
                                             register_second_read=old.second_read))
            controlled.append(int(np.argmax(m.value.q_values(fixed, history))))
        return original(state, history=history)

    with patch.object(m.policy, "act", act):
        result = frozen(m, offset, patterns, delay, trace=events)
    blocks = [events[i:i+delay+1] for i in range(0, len(events), delay+1)]
    labels = result["targets"]
    final = [b[-1] for b in blocks]
    merges = [e for e in events if e.derived]
    summary = dict(
        wins=result["wins"], actions=result["decisions"], design=result["design_ceiling"],
        ceilings=[ceiling(blocks, labels, t) for t in (1, 2, 3, 4, delay-1)],
        reads=sum(bool(e.read) for e in final), double=sum(bool(e.second_read) for e in final),
        paired=sum(e.pair_effect > reg.config.min_effect for e in final),
        merges=len(merges), negative=sum(e.write_gain < 0 for e in merges),
        below_margin=sum(e.write_gain <= reg.config.min_effect for e in merges),
        final_merge=sum(bool(e.derived) for e in final),
        unknown_query=sum(e.query not in reg.queries for e in final),
        final_varying=sum(reg.varying(e.query) for e in final))
    if reference is not None:
        summary["fixed_reads_wins"] = sum(y == a for y, a in zip(labels, controlled))
        summary["read_changed"] = sum((b[-1].read, b[-1].second_read) != (e.read, e.second_read)
                                      for b, e in zip(reference, final))
    if capture:
        summary["traces"] = []
        for block, pattern, y, a in zip(blocks, patterns.tolist(), labels, result["decisions"]):
            updates = []
            for e in block:
                if not e.derived:
                    continue
                updates.append(dict(step=e.before[1], source=e.source, old=reg.effect(e.read),
                                    incoming=reg.effect(e.query), merged=e.write_effect, gain=e.write_gain,
                                    payload=e.payload, retained=e.retained))
            last = block[-1]
            summary["traces"].append(dict(pattern=pattern, target=y, action=a, updates=updates,
                                          kept=[block[s].payload for s in block[-2].retained],
                                          first=last.source, second=last.second_source,
                                          first_score=last.read_effect, second_score=last.second_effect,
                                          pair_score=last.pair_effect))
    return summary, blocks


def audit(m, rows, offset, patterns, delay, rule, seed, out, *, previous, contest=False):
    reg = m.value.state_map
    mode = "both" if reg.config.accumulate else "pairs"
    name = f"{rule}_{delay}_{seed}_{mode}.json"
    test = partial(evaluate, m, offset, patterns, delay)
    normal, blocks = test(capture=True)
    if previous:
        saved = json.loads((previous/name).read_text())
        assert normal["actions"] == saved["decisions"]
        assert normal["design"] == saved["design_ceiling"]
        assert [[b[-1].source, b[-1].second_source] for b in blocks] == saved["last_read"]
    record = dict(rule=rule, seed=seed, mode=mode, normal=normal)
    # Remove only the pair lookup. Preserve the discovery of useful contents,
    # single-read effects, second_effects, external head and world model.
    if not contest:
        with patch.object(reg.delayed, "pair_access", {}):
            record["no_pair_lookup"], _ = test(reference=blocks)

    factory = m.env_factory

    def perturb(i):
        env = factory(i)
        obs = env.obs

        def changed():
            x = obs()
            if env.phase == delay:
                assert x[1] == 0.
                x[1] = 1e-6
            return x
        env.obs = changed
        return env

    if not contest:
        with patch.object(m, "env_factory", perturb):
            record["shift"], shifted = test(reference=blocks)
            for a, b in zip(blocks, shifted):
                assert a[:-1] == b[:-1] and a[-1].query != b[-1].query
    if reg.config.accumulate:
        reduce = reg.reduce

        def screened(read, query):
            # Veto after paying for the operand read. An empty proposal
            # resumes normal admission, not a forced replacement.
            derived = reduce(read, query)
            return derived if derived and reg.effect(derived) > reg.effect(read)+reg.config.min_effect else ()

        def compete(read, query):
            # Same margin for every decision. Release the write to ordinary
            # admission if the raw observation beats both operand and sum.
            derived = reduce(read, query)
            if derived and reg.effect(query) > max(reg.effect(read), reg.effect(derived))+reg.config.min_effect:
                return ()
            return derived

        interventions = (
                ("screen", patch.object(reg, "reduce", screened)),
                ("raw", patch.object(reg, "config", replace(reg.config, accumulate=False))))
        if contest:
            interventions = (("contest", patch.object(reg, "reduce", compete)),)
        for key, context in interventions:
            with context, patch.object(m.value, "weights", m.value.weights), \
                    patch.object(m.value, "target_weights", m.value.target_weights):
                record[key+"_frozen"], _ = test(reference=blocks)
                m.value.weights = m.value.target_weights = None
                m.value.fit(reg.reinterpret(rows))
                record[key+"_refit"], _ = test()
    # No changes made to the collection or operation-credit tables.
    repeated, _ = test()
    assert dict(repeated, traces=normal["traces"]) == normal
    if contest:
        name = "contest_"+name
    (out/name).write_text(json.dumps(record, indent=2, allow_nan=False))
    return name, {k: v["wins"] for k, v in record.items() if isinstance(v, dict)}


def lineage(m, rows, offset, patterns, delay, rule, seed, out):
    """Walk actual operand links only. A table lookup describes shared
    binding credit, not a new settlement for an individual observation."""
    reg = m.value.state_map
    stats = Counter()
    traces = []
    for start in range(0, len(rows), delay+1):
        block = rows[start:start+delay+1]
        assert len(block) == delay+1 and block[-1].signal.done
        events = [r.state.info["register_step"] for r in block]
        final = events[-1]
        for source in (final.source, final.second_source):
            if source is None or not events[source].derived:
                continue
            chain = []
            consumer = delay
            while events[source].derived:
                e = events[source]
                use = events[consumer]
                assert e.payload in (use.read, use.second_read)
                stat = reg.delayed.storage.get((use.query, e.payload))
                chain.append(dict(
                    write=source, operand=e.source, consumed=consumer, payload=e.payload,
                    feedback=m.value._reward(block[consumer].signal),
                    key_support=stat.support if stat else 0,
                    key_gain=stat.gain if stat else None,
                    write_credit=reg.delayed.writes.get(e.payload, 0.),
                    potential=reg.delayed.potential.get(e.payload, 0.),
                    score=reg.effect(e.payload)))
                consumer, source = source, e.source
            if len(chain) < 2:
                continue
            stats["recursive_reads"] += 1
            for i, event in enumerate(chain):
                kind = "inner" if i else "last"
                stats[kind] += 1
                for field in ("key_support", "key_gain", "write_credit", "potential"):
                    stats[kind+"_"+field] += int(bool(event[field]))
            if len(traces) < 4 and chain[0]["write_credit"]:
                traces.append(dict(episode=block[0].episode, action=block[-1].action, chain=chain))
    result = dict(stats=stats, examples=traces, stage_bridge=m.stage_bridge is not None,
                  tree=m.experience_tree is not None, deployed_roots=len(reg.value_graph.roots)
                  if reg.value_graph else 0, fitted_predictions=reg.feedback.settled)
    (out/f"lineage_{rule}_{seed}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return rule, stats


def trial(job, *, contest=False):
    rule, seed, mode, out, previous = job
    return run(("credit", seed, "serial", rule, 64, out),
               credit_probe=partial(audit, previous=previous, contest=contest), credit_mode="history",
               register_options=dict(explore_pairs=True, accumulate=mode == "both"))


def report(jobs, out, *, contest=False):
    prefix = "contest_" if contest else ""
    groups = {}
    for rule, seed, mode, _, _ in jobs:
        data = json.loads((out/f"{prefix}{rule}_64_{seed}_{mode}.json").read_text())
        group = groups.setdefault(f"{rule}_{mode}", {})
        for key, values in data.items():
            if not isinstance(values, dict):
                continue
            sums = group.setdefault(key, Counter())
            sums.update({k:v for k,v in values.items() if isinstance(v, int)})
            sums.update({f"ceiling_{t}":v for t,v in zip((1,2,3,4,63),values["ceilings"])})
            sums["changed"] += sum(x != y for x,y in zip(values["actions"],data["normal"]["actions"]))
            for trace in values.get("traces", []):
                for e in trace["updates"]:
                    sums[f"negative_{e['step']}"] += int(e["gain"] < 0.)
                    sums[f"raw_better_{e['step']}"] += int(e["incoming"] > max(e["merged"],e["old"])+.01)
    (out/(prefix+"summary.json")).write_text(json.dumps(groups, indent=2))
    for name, group in groups.items():
        print(name, {k: v["wins"] for k,v in group.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--start", type=int, default=8810001)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--contest", action="store_true")
    parser.add_argument("--lineage", action="store_true", help="audit operand chains for one seed")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.lineage:
        task = partial(run, credit_probe=lineage, credit_mode="history",
                       register_options=dict(explore_pairs=True, accumulate=True))
        with ProcessPoolExecutor(args.jobs) as pool:
            for item in pool.map(task, [("credit", args.start, "serial", r, 64, args.out)
                                       for r in ("majority","last","xor","first")]):
                print(item, flush=True)
        raise SystemExit
    jobs = [(r, args.start+1000*i, mode, args.out, args.previous)
            for i in range(args.seeds) for r in ("last","majority","xor","first")
            for mode in (("both",) if args.contest else ("both","pairs"))]
    if not args.summary:
        with ProcessPoolExecutor(args.jobs) as pool:
            for item in pool.map(partial(trial, contest=args.contest), jobs):
                print(item, flush=True)
    report(jobs, args.out, contest=args.contest)
