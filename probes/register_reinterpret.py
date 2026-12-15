"""Evaluate frozen historical reinterpretation with identical factual training rows."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, State, SystemConfig
from core.arch.factory import build_reference_q_system
from core.arch.toy import MultiCueWalk, LineWalk
from probes.decision_registers import MovingCue


def group_stats(rows):
    """Measure conflicting terminal feedback at identical decision inputs."""
    groups = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        if row.signal.done:
            info = row.state.info
            reads = tuple(sorted((info["register_read"], info["register_second_read"])))
            groups[tuple(row.state.vector), reads][row.action][row.signal.dopamine] += 1
    return dict(groups=len(groups), both_actions=sum(len(g) == 2 for g in groups.values()),
                conflict_rows=sum(sum(c.values()) for g in groups.values()
                                  for c in g.values() if len(c) > 1),
                terminals=sum(sum(c.values()) for g in groups.values() for c in g.values()))


def run(job):
    seed, task, online = job
    moving = task == "moving"
    walk = task == "walk"
    length = 8 if moving else 12 if walk else 4
    parent = MovingCue if moving else MultiCueWalk

    class Task(parent):
        def obs(self):
            x = super().obs()
            return x[::-1].copy() if task == "reverse" else x

    def factory(i):
        if walk:
            return LineWalk(length=7, seed=i)
        return Task(i, 7) if moving else Task(i)

    def build(active):
        return build_reference_q_system(
            factory, SystemConfig(seed=seed, epsilon=1., max_episode_steps=length,
                                  experience_tree=True),
            registers=RegisterConfig(second="adaptive", reinterpret=active))

    def collect(m):
        rows = m.collect_round(384 * length)
        m.fit(rows)
        m.behavior.epsilon = .2
        rows.extend(m.collect_round(128 * length))
        return rows

    base = build(False)
    rows = collect(base)
    view = deepcopy(base)
    mapping = view.value.state_map
    mapping.config = replace(mapping.config, reinterpret=True)
    encoded = base.fit(rows)
    actual = view.fit(rows)
    projected = mapping.reinterpret(actual)
    # Control for the clean Q initialization used when the representation changes.
    reset = deepcopy(base)
    reset.value.weights = reset.value.target_weights = None
    reset.value.fit(encoded)
    assert mapping.relevance == base.value.state_map.relevance
    assert mapping.second_effects == base.value.state_map.second_effects
    models = dict(actual=base, reset=reset, view=view)
    if online:
        live = build(True)
        live_encoded = live.fit(collect(live))
        models["online"] = live
    start = seed + 300000
    result = dict(seed=seed, task=task, start=start, original=group_stats(encoded),
                  reconstructed=group_stats(projected))
    examples = {}
    for name, model in models.items():
        trace = []
        metrics = model.evaluate(256, start, details=True, register_trace=trace.append)
        assert len(model.experience_tree.frames) == len(rows)
        scores = np.array(metrics["world_returns"])
        if name == "actual":
            baseline = scores
            reference = trace
        report = dict(wins=int(scores.sum()), operations=sum(t.operations for t in trace),
                      fixed=int((scores > baseline).sum()), lost=int((scores < baseline).sum()))
        result[name] = report
        # These two cue tasks ignore earlier actions. Compare both heads at
        # the same observed final state and the actual baseline action only.
        if walk:
            continue
        assert len(trace) == len(reference) == 256 * length
        if name == "online":
            report["lost_same_reads"] = sum(
                sorted((a.read, a.second_read)) == sorted((b.read, b.second_read))
                for a, b, lost in zip(reference[length-1::length], trace[length-1::length],
                                      scores < baseline) if lost)
            for i in np.flatnonzero(scores < baseline):
                a, b = reference[(i+1)*length-1], trace[(i+1)*length-1]

                def explain(model, step, path):
                    x = State([v for _, _, v in step.query], info={
                        "register_read": step.read, "register_second_read": step.second_read})
                    return dict(sources=[step.source, step.second_source],
                                retained=path[(i+1)*length-2].retained,
                                second_effect=step.second_effect,
                                q=model.value.q_values(x).tolist())
                # Inspect only the training prefixes with the same final
                # readout. Cue bits here are offline annotations, never inputs.
                feedback = defaultdict(lambda: defaultdict(Counter))
                projected_live = model.value.state_map.reinterpret(live_encoded)
                for row in projected_live[length-1::length]:
                    t = row.state.info["register_view"]
                    if (t.query == b.query and sorted((t.read, t.second_read))
                            == sorted((b.read, b.second_read))):
                        cue = factory(seed + row.episode).cue
                        key = str(cue) if moving else "".join(map(str, cue))
                        feedback[key][row.action][int(row.signal.dopamine)] += 1
                examples["online_loss"] = dict(
                    world=int(start+i), original=explain(base, a, reference),
                    online=explain(model, b, trace),
                    feedback_by_prefix_action_reward=dict(feedback),
                    prefix=[t.query for t in trace[i*length:(i+1)*length]])
                break
            continue
        assert all((a.query, a.source, a.second_source, a.retained) ==
                   (b.query, b.source, b.second_source, b.retained)
                   for a, b in zip(reference, trace))
        errors = []
        for i, t in enumerate(trace[length-1::length]):
            x = State([v for _, _, v in t.query],
                      info=dict(register_read=t.read, register_second_read=t.second_read))
            old = base.value.q_values(x)
            new = model.value.q_values(x)
            errors.append((new[old.argmax()] - baseline[i])**2)
            if name == "view":
                kind = "fixed" if scores[i] > baseline[i] else (
                    "lost" if scores[i] < baseline[i] else "both_wrong" if not scores[i] else "both_right")
                if kind not in examples:
                    examples[kind] = dict(world=start+i, source=t.source, second=t.second_source,
                                          retained=trace[(i+1)*length-2].retained,
                                          before=old.tolist(), after=new.tolist(),
                                          prefix=[step.query for step in trace[i*length:(i+1)*length]])
        report["baseline_action_mse"] = float(np.mean(errors))
    result["examples"] = examples
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=405001)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--tasks", nargs="+", choices=("multi", "reverse", "moving", "walk"),
                        default=["multi", "reverse", "moving", "walk"])
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for task in args.tasks:
            jobs = [(args.start + i*1000, task, args.online) for i in range(args.seeds)]
            reports = list(pool.map(run, jobs))
            for d in reports:
                (args.output/f"{task}_{d['seed']}.json").write_text(json.dumps(d, indent=2))
            result = {}
            for key in ("original", "reconstructed", "actual", "reset", "view", "online"):
                if key not in reports[0]:
                    continue
                totals = Counter()
                for d in reports:
                    totals.update(d[key])
                if "baseline_action_mse" in totals:
                    totals["baseline_action_mse"] /= args.seeds
                if "wins" in totals:
                    totals["by_seed"] = [d[key]["wins"] for d in reports]
                    diff = np.array([d[key]["wins"] - d["actual"]["wins"] for d in reports])
                    samples = np.random.default_rng(2015).choice(diff, (20000, len(diff)))
                    totals["paired_success_delta_ci"] = np.percentile(
                        samples.mean(axis=1)/256, [2.5, 97.5]).tolist()
                result[key] = dict(totals)
            summary[task] = result
            print(task, result, flush=True)
            (args.output/"summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
