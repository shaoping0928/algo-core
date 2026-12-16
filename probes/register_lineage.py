"""Trace deployed columns, memory reads and generalization with frozen decisions.

python -m probes.register_lineage --out results/register_lineage --part concepts
python -m probes.register_lineage --out results/register_lineage --part recursive
python -m probes.register_lineage --out results/register_lineage/details --part delay
python -m probes.register_lineage --out results/register_lineage --part summary
"""
import argparse
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

from core.arch import RegisterConfig, SystemConfig, Signal
from core.arch.factory import build_reference_q_system
from probes.register_shared import pattern_split
from probes.register_transfer import CueControl


def describe(graph, previous, width):
    if not graph:
        return []
    former = set(previous.roots) if previous else set()
    text, depth = {}, {}
    for key, node in graph.nodes.items():
        op, val, args = node["op"], node["value"], node["children"]
        if op == "input":
            text[key] = f"x[t-{val//width},{val%width}]"
        elif op == "const":
            text[key] = repr(val)
        elif op == "action":
            text[key] = f"(action={val})"
        else:
            text[key] = op + "(" + ", ".join(text[k] for k in args) + ")"
        depth[key] = 1 + max((depth[c] for c in args), default=-1)
    return [dict(key=k, expr=text[k], depth=depth[k], retained=k in former,
                 reused_inside=sorted(former.intersection(
                     rev for rev, _ in graph.snapshot([k])["nodes"] if rev != k)))
            for k in graph.roots]


def frozen(m, first, patterns, delay, *, trace=None):
    """Collect the deployed design before each final action, no replay learning."""
    events, design, raw, values = [], [], [], []
    reg = m.value.state_map
    original = m.policy.act

    def capture(state, history=None):
        if events[-1].before[1] == delay:
            design.append(reg.transform(state))
            values.append(m.value.q_values(state))
            raw.append(state.as_array().copy())
        return original(state, history=history)

    m.policy.act = capture
    try:
        result = m.evaluate(len(patterns), first, details=True, register_trace=events.append)
    finally:
        m.policy.act = original
    assert len(events) == (delay+1)*len(patterns)
    assert all(e.operations <= 2 and not e.exploring for e in events)
    if trace is not None:
        trace.extend(events)
    last = events[delay::delay+1]
    x = np.stack(design)
    w = np.asarray(m.value.weights).T
    labels = np.asarray([int(m.env_factory(first+i).answer()) for i in range(len(patterns))])
    assert all(np.array_equal(m.env_factory(first+i).cue, p) for i, p in enumerate(patterns))
    estimates = np.stack(values)
    action = estimates.argmax(axis=1)
    np.testing.assert_array_equal(action == labels, result["world_returns"])
    roots = reg.value_graph.roots if reg.value_graph else []
    n = len(roots)
    cols = x[:, -1-n:-1]
    inputs = m.world.concept_inputs(np.stack(raw))
    if n:
        np.testing.assert_allclose(cols, reg.value_graph.columns(inputs))
    # Average over all *different* donor histories. Hold the other channel
    # and the trained coefficients fixed. This is a sensitivity diagnostic.
    def mismatch(component):
        if m.value.local_value_capacity:
            # Swapping only linear contributions is not a valid intervention
            # on a readout indexed by the complete joint design.
            return None
        delta = component.sum(axis=1, keepdims=True)
        margin = x @ (w[:, 1]-w[:, 0])
        changes = margin[:, None] - delta + delta.T
        correct = (changes > 0) == labels[:, None]
        return float(correct[~np.eye(len(x), dtype=bool)].mean())

    contribution = cols * (w[-1-n:-1, 1]-w[-1-n:-1, 0])
    reads = x[:, :x.shape[1]-n-1] * (w[:-n-1, 1]-w[:-n-1, 0])
    # All final observations are identical. Variation in other columns can
    # only come from committed register reads.
    assert np.all(inputs[:, :m.encoder.dim] == inputs[0, :m.encoder.dim])
    def ceiling(v):
        groups = {}
        for row, label in zip(v, labels):
            groups.setdefault(tuple(row), [0, 0])[label] += 1
        return sum(max(c) for c in groups.values())
    fifth = events[4::delay+1]
    # Write scores refer to immutable recorded bindings. Recover the cost
    # of the proposed eviction even when the incoming item was rejected.
    margins = []
    for j, event in enumerate(fifth):
        before = events[j*(delay+1)+3].retained
        cutoff = min(events[j*(delay+1)+pos].write_effect for pos in before)
        margins.append(float(event.write_effect-cutoff-reg.config.min_effect))
    return dict(wins=int(sum(result["world_returns"])), n=len(patterns),
                margins=(estimates[:, 1]-estimates[:, 0]).tolist(),
                input_ids=[sha256(row.tobytes()).hexdigest()[:16] for row in x],
                decisions=action.tolist(), targets=labels.tolist(),
                after_fifth=[list(e.retained) for e in events[4::delay+1]],
                fifth_score=[float(e.write_effect) for e in events[4::delay+1]],
                fifth_margin=margins,
                evicted_at=[next((e.before[1] for e in events[j:j+delay] if e.evicted == 4), None)
                            for j in range(0, len(events), delay+1)],
                last_read=[[e.source, e.second_source] for e in last],
                kept=[list(e.retained) for e in events[delay-1::delay+1]],
                operations=sum(e.operations for e in events),
                windows=int(len(np.unique(inputs, axis=0))), patterns=patterns.tolist(),
                distinct_columns=len(np.unique(cols, axis=0)) if n else 1,
                variable_roots=int(sum(np.ptp(cols, axis=0)>0)),
                column_values=cols.tolist(), signed_weights=(w[-1-n:-1,1]-w[-1-n:-1,0]).tolist(),
                column_ceiling=ceiling(cols), design_ceiling=ceiling(x),
                other_columns_mismatched=mismatch(reads), concepts_mismatched=mismatch(contribution))


def run(job, *, credit_probe=None, credit_mode="delayed", register_options=None,
        holdout=False, followup_episodes=0, cue_offset=0, local_value_capacity=0):
    part, seed, layout, rule, delay, out = job
    concepts = part in ("concepts", "recursive")
    train, test = pattern_split(seed)
    all_patterns = np.array(list(product((0, 1), repeat=5)))
    offset = seed + 300000

    class History(CueControl):
        def obs(self):
            x = super().obs()
            if cue_offset:
                x[:self.cues] = 0.
                i = self.phase - cue_offset
                if 0 <= i < self.cues:
                    x[0] = self.cue[i]
            return x

        def reset(self):
            super().reset()
            if self.seed >= offset:
                self.cue = all_patterns[self.seed-offset].copy()
            elif concepts or holdout:
                self.cue = train[(self.seed-seed) % len(train)].copy()
            return self.obs()

        def answer(self):
            if rule == "majority":
                return self.cue.sum() >= 3
            if rule == "xor":
                return self.cue[0] ^ self.cue[-1]
            return self.cue[0 if rule == "first" else -1]

        def step(self, action):
            if self.phase < delay:
                self.phase += 1
                return self.obs(), Signal(), False
            self.side = 1 if int(action) else -1
            self.phase += 1
            hit = int(action) == self.answer()
            return self.obs(), Signal(dopamine=float(hit), pain=float(not hit), done=True), True

    cfg = RegisterConfig(second="adaptive", scope="adaptive", reinterpret=True,
                         feedback=credit_mode if credit_probe else "observe",
                         concept_lag=5, value_concepts=4,
                         recursive_value=part == "recursive", **(register_options or {}))
    m = build_reference_q_system(lambda i: History(i, layout, rule), SystemConfig(
        seed=seed, epsilon=1., max_episode_steps=delay+1), registers=cfg,
        local_value_capacity=local_value_capacity)
    reg = m.value.state_map
    rows, rounds = [], []
    old_value = old_world = None
    held = [i for i, p in enumerate(all_patterns) if (test == p).all(axis=1).any()]
    for iteration in range(3 if concepts else 1):
        rows.extend(m.collect_round(512*(delay+1)))
        encoded = m.fit(rows)
        if credit_probe:
            if followup_episodes:
                initial = reg.accumulation_report
                first = frozen(m, offset, all_patterns, delay)
                del encoded
                rows.extend(m.collect_round(followup_episodes*(delay+1)))
                encoded = m.fit(rows)
                record = credit_probe(m, encoded, offset, all_patterns, delay, rule, seed, out)
                record["initial_accept"] = initial.accepted
                record["initial_actions"] = first["decisions"]
                record["initial_reads"] = first["last_read"]
                record["initial_kept"] = first["kept"]
                if "merged" in record and "raw" in record:
                    record["unchanged_gate"] = record["merged" if initial.accepted else "raw"]
                return record
            return credit_probe(m, encoded, offset, all_patterns, delay, rule, seed, out)
        record = frozen(m, offset, all_patterns, delay)
        final_reads = [row.info["register_step"] for row in rows if row.step == delay]
        record.update(train_final_first=sum(e.source == 4 for e in final_reads),
                      train_final_solo=sum(e.source == 4 and e.second_source is None for e in final_reads),
                      train_final_any=sum(4 in (e.source, e.second_source) for e in final_reads))
        if concepts:
            digest = sha256()
            for row in rows[-512*(delay+1):]:
                event = row.info["register_step"]
                digest.update(row.obs.tobytes())
                digest.update(row.next_obs.tobytes())
                digest.update(repr((row.action, row.signal, event.source, event.second_source,
                                    event.written, event.retained)).encode())
            record.update(experience=digest.hexdigest(),
                          world_fit=sha256(np.asarray(m.world.weights).tobytes()).hexdigest(),
                          credit_fit=sha256(np.asarray(m._register_evidence.weights).tobytes()).hexdigest())
            correct = np.equal(record["decisions"], record["targets"])
            record.update(held=held, unseen=int(correct[held].sum()),
                          seen=int(correct.sum()-correct[held].sum()))
        record.update(value=describe(reg.value_graph, old_value, m.encoder.dim),
                      world=describe(m.world.concepts, old_world, m.encoder.dim),
                      report=reg.value_report)
        old_value, old_world = reg.value_graph, m.world.concepts
        rounds.append(record)
    file = out / f"{part}_{layout}_{rule}_{delay}_{seed}.json"
    file.write_text(json.dumps(rounds, indent=2, allow_nan=False))
    return file.name, [r["wins"] for r in rounds]


def paired_recursion(out, layout):
    """Verify matched factual trajectories and summarize each training round."""
    pairs = []
    for path in sorted(out.glob(f"concepts_{layout}_*.json")):
        alt = path.with_name(path.name.replace("concepts_", "recursive_", 1))
        base, recursive = (json.loads(f.read_text()) for f in (path, alt))
        for a, b in zip(base, recursive, strict=True):
            for field in ("held", "targets", "patterns", "experience", "world", "world_fit",
                          "credit_fit", "last_read", "kept", "operations", "after_fifth"):
                if a[field] != b[field]:
                    raise ValueError(f"unmatched {field} in {path}")
            assert a["report"]["proposed"] == b["report"]["proposed"]
            for r in (a, b):
                assert r["report"]["scored"] <= r["report"]["proposed"] + 4
        assert base[0]["decisions"] == recursive[0]["decisions"]
        pairs.append((base, recursive))
    if not pairs:
        raise ValueError("missing baseline records")
    results = []
    for i in range(len(pairs[0][0])):
        rows = [(base[i], alt[i]) for base, alt in pairs]
        metrics = {"seeds": len(rows)}
        for field in ("seen", "unseen", "design_ceiling", "column_ceiling", "wins"):
            scores = np.array([[a[field], b[field]] for a,b in rows])
            diff = scores[:,1]-scores[:,0]
            count = {"seen": 24, "unseen": 8}.get(field, 32)
            draws = np.random.default_rng(98).choice(diff, (20000, len(rows))).mean(axis=1)
            metrics[field] = dict(totals=scores.sum(axis=0).tolist(), n=len(rows)*count,
                                  win_tie_loss=[int(sum(np.sign(diff) == v)) for v in (1, 0, -1)],
                                  ci_pp=np.quantile(draws*100/count, [.025, .975]).tolist())
        correct = np.array([[np.equal(r["decisions"], r["targets"])[r["held"]]
                             for r in pair] for pair in rows])
        a, b = correct[:, 0], correct[:, 1]
        metrics["unseen"].update(fixed=int(np.sum(~a & b)), lost=int(np.sum(a & ~b)))
        roots = [node for _, r in rows for node in r["value"]]
        active = [node for node in roots if not node["retained"] and node["reused_inside"]]
        metrics["value"] = dict(total=len(roots), retained=sum(n["retained"] for n in roots),
                                reused=len(active), max_depth=max((n["depth"] for n in roots), default=0))
        metrics["scored"] = [sum(pair[j]["report"]["scored"] for pair in rows) for j in (0, 1)]
        metrics["proposed_recursive"] = sum(b["report"].get("recursive_proposed", 0) for _, b in rows)
        metrics["accepted_recursive"] = sum(len(b["report"].get("recursive_selected", []))
                                            for _, b in rows if b["report"]["accepted"])
        # Inspect the deployed columns on all frozen patterns, never during
        # selection. A new expression can encode a combination of old signals
        # without adding a linearly independent direction at the decision.
        independent = constant = 0
        for _, run in pairs:
            current = run[i]
            if not i or not current["report"]["accepted"]:
                continue
            prior = np.array(run[i-1]["column_values"])
            basis = np.column_stack((np.ones(len(prior)), prior))
            for j, node in enumerate(current["value"]):
                if node["key"] not in current["report"].get("recursive_selected", []):
                    continue
                col = np.array(current["column_values"])[:, j]
                constant += int(np.ptp(col) == 0)
                weights = np.linalg.lstsq(basis, col, rcond=None)[0]
                independent += int(np.linalg.norm(col-basis @ weights) > 1.e-8)
        metrics.update(outside_old_span=independent, constant_at_choice=constant)
        results.append(metrics)
    return results


def summarize(out):
    """Count unique input patterns per training seed, not repeated episodes."""
    summary = {}
    for layout in ("serial", "separate"):
        if any(out.glob(f"recursive_{layout}_*.json")):
            summary[f"{layout}_paired"] = paired_recursion(out, layout)
        runs = [json.loads(p.read_text()) for p in sorted(out.glob(f"concepts_{layout}_*.json"))]
        for i, rounds in enumerate(zip(*runs, strict=True), 1):
            stats = dict(seeds=len(rounds), seen=sum(r["seen"] for r in rounds),
                         unseen=sum(r["unseen"] for r in rounds),
                         accepted=sum(r["report"]["accepted"] for r in rounds))
            for name in ("value", "world"):
                roots = [node for r in rounds for node in r[name]]
                stats[name] = dict(total=len(roots), retained=sum(n["retained"] for n in roots),
                                   new_with_previous_child=sum(not n["retained"] and bool(n["reused_inside"])
                                                               for n in roots))
            dependencies = [0]*6
            for r in rounds:
                # Patterns are in lexicographic order. Flip each bit while
                # keeping the other four fixed and inspect final activations.
                cols = np.asarray(r["column_values"])
                if not cols.shape[1]:
                    continue
                tensor = cols.reshape((2,)*5 + (cols.shape[1],))
                mask = np.stack([(np.diff(tensor, axis=j) != 0).reshape(16, -1).any(axis=0)
                                 for j in range(5)])
                for count in mask.sum(axis=0):
                    dependencies[count] += 1
            stats["root_dependencies_0_to_5"] = dependencies
            summary[f"{layout}_r{i}"] = stats
    for rule in ("first", "last", "majority"):
        for delay in (5, 16, 32, 64):
            runs = [json.loads(p.read_text())[0] for p in sorted(
                (out/"details").glob(f"delay_serial_{rule}_{delay}_*.json"))]
            if not runs:
                continue
            if delay > 5:
                assert all(r["windows"] == 1 and r["variable_roots"] == 0 for r in runs)
            stats = {k:sum(r[k] for r in runs) for k in ("n", "wins", "design_ceiling", "operations")}
            for k in ("after_fifth", "kept", "last_read"):
                stats[k] = [sum(pos in row for r in runs for row in r[k]) for pos in range(5)]
            stats["evictions"] = sum(t is not None for r in runs for t in r["evicted_at"])
            assert stats["after_fifth"][4] - stats["evictions"] == stats["kept"][4]
            stats["other_columns_mismatched"] = float(np.mean([r["other_columns_mismatched"] for r in runs]))
            stats["by_seed"] = [r["wins"] for r in runs]
            if rule == "majority":
                stats["copies_one_bit"] = sum(bool(np.any(
                    np.all(np.array(r["patterns"]) == np.array(r["decisions"])[:, None], axis=0)))
                    for r in runs)
            if rule == "last":
                paths = sorted((out/"details").glob(f"evidence_serial_last_{delay}_*.json"))
                if paths:
                    repeats = [json.loads(f.read_text())[0] for f in paths]
                    for x, ref in zip(repeats, runs, strict=True):
                        assert all(x[k] == v for k, v in ref.items())
                    for key in ("train_final_any", "train_final_solo"):
                        stats[key] = sum(r[key] for r in repeats)
                    for key in ("fifth_score", "fifth_margin"):
                        stats[key+"_median"] = float(np.median([r[key] for r in repeats]))
            summary[f"{rule}_{delay}"] = stats
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["concepts", "recursive", "delay", "evidence", "summary"], required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int)
    p.add_argument("--start", type=int, default=4700001, help="first seed for the concept comparison")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.part == "summary":
        return summarize(args.out)
    if args.part in ("concepts", "recursive"):
        jobs = [(args.part, args.start+1000*i, layout, "majority", 5, args.out)
                for i in range(args.seeds or 12) for layout in ("serial", "separate")]
    else:
        jobs = [(args.part, 4550001+1000*i, "serial", rule, d, args.out)
                for i in range(args.seeds or 12) for d in (64, 32, 16, 5)
                for rule in (("last",) if args.part == "evidence" else ("majority", "last", "first"))]
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(run, jobs):
            print(result, flush=True)


if __name__ == "__main__":
    main()
