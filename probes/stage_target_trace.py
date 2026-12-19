"""Trace which stage goals reach real actions and how timing affects their review.

All observers are read only. No synthetic label for a different action, no
training on the frozen rollout and no task-dependent input to the planner.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from unittest.mock import patch

import numpy as np

from core.arch import stage_bridge
from core.arch.stage_progress import approach, deficits
from probes.stage_guidance_transfer import FACTORIES, ROOT, build_transfer_system


def origin(bridge, condition):
    if condition is None:
        return "boundary"
    if any(i >= bridge._condition_width for i in condition.members):
        return "shared"
    if condition.extra:
        return "conjunction"
    return "projection" if condition.column >= bridge._obs_dim else "raw"


def expression(graph, root):
    node = graph.nodes[root]
    if node["op"] == "input":
        return f"x{node['value']}"
    if node["op"] == "const":
        return str(node["value"])
    return "{}({})".format(node["op"], ",".join(expression(graph, k) for k in node["children"]))


def inspect_fit(bridge, incoming, alternatives):
    edges = []
    for graph in (bridge._stage_edges, bridge._continuations):
        for links in graph.values():
            for e in links:
                key = (e.src_stage, e.dst_stage)
                fallback = e.condition is None and e.dst_stage in bridge._boundary_goals
                edges.append(dict(source=key[0], target=key[1], safe=e.safe_support,
                                  total=e.source_support, first=bridge._edge_gain(e, first=True),
                                  later=bridge._edge_gain(e, first=False),
                                  origin=origin(bridge, e.condition) if e.condition or fallback else "link",
                                  terms=e.condition.terms if e.condition else (),
                                  validated=[r.terms for r in alternatives.get(key, ())]))
    shared = bridge._shared
    partition = bridge.partition_memory
    challenger = partition.candidate
    return dict(schema=bridge.cut_schema(), split=bridge._regime_pred, admitted=sorted(bridge.admitted),
                challenger=sorted(challenger.admitted) if challenger else None,
                partition=dict(partition.report),
                width=bridge._condition_width, incoming=incoming, edges=edges,
                shared=[expression(shared, r) for r in shared.roots] if shared else [],
                projection=bridge._lead_proj.tolist() if bridge._lead_proj is not None else None)


def contrasts(rows, group_key):
    """Same high/low action estimand as ProgressEvidence, plus timing and V."""
    groups = defaultdict(lambda: defaultdict(list))
    fields = ("predicted", "realized", "step", "value", "baseline", "residual", "net")
    for row in rows:
        groups[group_key(row)][row["action"]].append(row)
    for key, by_action in groups.items():
        means = {a: np.mean([[r[f] for f in fields] for r in samples], axis=0)
                 for a, samples in by_action.items()}
        lo, hi = min(x[0] for x in means.values()), max(x[0] for x in means.values())
        if hi - lo <= 1e-8:
            continue
        low, high = ([a for a, x in means.items() if x[0] == v] for v in (lo, hi))
        delta = np.mean([means[a] for a in high], axis=0) - np.mean([means[a] for a in low], axis=0)
        yield dict(group=key, high=high, low=low, **dict(zip(fields, delta)),
                   indices=[r["index"] for samples in by_action.values() for r in samples])


def trace_routes(routes, rows, frames):
    by_route = defaultdict(list)
    for row in rows:
        sample = row.copy()
        key = sample.pop("key")
        by_route[key].append(sample)
    reports = []
    for stats in routes:
        key = (stats["route"], stats["horizon"], stats["gamma"])
        samples = sorted(by_route.pop(key, []), key=lambda r: r["index"])
        for sample in samples:
            i = sample["index"]
            frame = frames[i]
            after = sample.pop("after")
            assert frame.action == sample["action"] and frame.after == after
            sample.update(episode=frame.episode, step=frame.step, before=frame.before)
        pairs = list(contrasts(samples, lambda r: r["episode"]))
        assert len(pairs) == stats["episodes"]
        if pairs:
            for field in ("realized", "residual", "net"):
                np.testing.assert_allclose(np.mean([p[field] for p in pairs]), stats[field], atol=1e-10)

        # Across episodes, match only attributes known before choosing. An
        # identical action prefix also fixes the entire pending action queue.
        def prefix(row):
            i, step = row["index"], row["step"]
            earlier = frames[i-step:i]
            assert len(earlier) == step and all(f.episode == row["episode"] for f in earlier)
            return row["fit"], step, tuple(f.action for f in earlier)

        same_step = list(contrasts(samples, lambda r: (r["fit"], r["step"])))
        same_prefix = list(contrasts(samples, prefix))
        reports.append(dict(**stats, samples=samples, pairs=pairs, same_step=same_step,
                            same_prefix=same_prefix))
    assert not by_route
    return reports


def inspect_passages(bridge, frames, start, fit):
    """Score the previous fit before the new observations enter any fit.

    Use recorded online cuts. The last, unfinished passage has no label.
    Lead positions measured retrospectively are never planner inputs.
    """
    result = []
    source, entry = "start", start
    for index in range(start, len(frames)):
        frame = frames[index]
        if frame.step == 0:
            source, entry = "start", index
        if not (frame.cut or frame.done):
            continue
        target = frame.cut or "terminal"
        x = bridge._condition_inputs(np.array([f.before for f in frames[entry:index+1]]))
        for edge in bridge._stage_edges.get(source, []):
            rule = edge.condition
            if rule is None:
                continue
            dest = edge.dst_stage
            result.append(dict(fit=fit, entry=entry, last=index, source=source, target=dest,
                               observed=target, origin=origin(bridge, rule), terms=rule.terms,
                               prior=bridge.exit_distribution(source)[dest],
                               present=rule.present_rate, absent=rule.absent_rate,
                               held=rule.match(x).astype(int).tolist()))
        source, entry = target, index+1
    return result


def brier(prob, target):
    return 1. + sum(p*p for p in prob.values()) - 2*prob.get(target, 0.)


def entry_scores(system, start, fit):
    """Read the frozen trial that was trained at entry, before the next fit."""
    bridge, tree = system.stage_bridge, system.experience_tree
    trial = system.stage_entry_shadow.pending
    assert trial.stop == start and trial.detector.cut_schema() == bridge.cut_schema()
    batch = trial.subsequent(tree, start, len(tree.frames))
    rows = []
    for i, (index, source, target) in enumerate(zip(batch.indices, batch.sources, batch.exits)):
        obs = tree.frames[index].before
        prior = brier(bridge.exit_distribution(source), target)
        endpoint = brier(bridge.exit_distribution(source, obs), target)
        model = trial.forecasts.get(source)
        losses, cols = {}, {}
        for name in ("current", "history", "expanded"):
            if model is None:
                losses[name] = prior
                continue
            rule = getattr(model, name)
            branch = rule.branch(batch.columns[i:i+1])[0]
            losses[name] = brier(dict(zip(model.labels, rule.rates[branch])), target)
            cols[name] = rule.column
        rows.append(dict(fit=fit, entry=index, source=source, target=target, known=model is not None,
                         prior=prior, endpoint=endpoint, columns=cols, **losses))
    return rows


def entry_expressions(trial):
    """Report the expression behind the compacted slot in the entry model."""
    raw_width = 4 * trial.detector._obs_dim
    result = {}
    for src, model in trial.forecasts.items():
        col = model.expanded.column
        if col >= raw_width:
            block, offset = divmod(col - raw_width, len(trial.graph.roots))
            result[src] = dict(previous_passage=bool(block), column=col,
                               expression=expression(trial.graph, trial.graph.roots[offset]))
    return result


def randomized_starts(bridge, frames, start, planned, starts, fit, horizon=6, window=32):
    """Epsilon draws at step zero after fitting. Never filter on survival."""
    if not 1 <= horizon <= window:
        raise ValueError("expected a positive horizon within the outcome window")
    rows = []
    for i in range(start, len(frames)-window+1):
        if frames[i].step or i in planned:
            continue
        path = []
        for frame in frames[i:i+window]:
            assert frame.episode == frames[i].episode
            path.append(frame)
            if frame.done:
                break
        demand = starts[i]
        closure = None
        if demand is not None:
            initial = deficits(bridge, demand, np.array([frames[i].before]))[0]
            rows_after = np.asarray([f.after for f in path[:horizon]])
            gaps = deficits(bridge, demand, rows_after)
            closure = 0.
            for j, f in enumerate(path[:horizon]):
                if f.done or (f.cut and (demand.pre_exit or f.cut != demand.stage_signal or f.pain > .5)):
                    break
                if not gaps[j].any():
                    closure = 1.
                    break
                if f.cut:
                    break
                if j+1 == horizon:
                    closure = float(approach(initial, gaps[-1:])[0])
        rows.append(dict(index=i, fit=fit, action=frames[i].action, closure=closure,
                         origin=origin(bridge, demand.condition) if demand else None,
                         factor=demand.factor_id if demand else None,
                         net=sum(.99**j * (f.reward-f.pain) for j, f in enumerate(path)),
                         terminal=path[-1].done))
    return rows


def collect(job):
    task, seed, worlds, decay, rounds = job
    system = build_transfer_system(task, seed, "review", stage_value_mode="validated")
    bridge = system.stage_bridge
    frames = system.experience_tree.frames
    passages, frozen_states, starts, planned = [], [], {}, set()
    entries, random = [], []
    observe_step = bridge.observe_step

    def observe(obs, next_obs, signal, done, **kwargs):
        if bridge.read_only:
            frozen_states[-1].append(next_obs.tolist())
        elif not bridge._step_index and fits:
            starts[len(frames)] = bridge.demand
        return observe_step(obs, next_obs, signal, done, **kwargs)
    progress = bridge.progress
    finish, act = progress._finish, system.policy.act
    fits, samples, training, switches = [], [], [], []
    digest = sha256()
    decisions = defaultdict(Counter)

    def observe_end(owner):
        # The final transition has not yet been appended to the tree.
        start = len(frames) + 1 - len(progress._episode)
        returns = {f.gamma: (0., 0.) for f, *_ in progress._episode if f}
        for i in reversed(range(len(progress._episode))):
            f, after, _, reward, pain = progress._episode[i]
            for gamma, (value, net) in returns.items():
                returns[gamma] = reward + gamma * value, reward - pain + gamma * net
            if f and f.kind == "approach":
                outcome, realized = progress._actual(owner, i, f)
                value, net = returns[f.gamma]
                samples.append(dict(key=f.key, index=start+i, fit=len(fits), action=f.action,
                                    after=after.tolist(), initial=f.initial.tolist(), predicted=f.fraction,
                                    outcome=outcome, realized=realized, baseline=f.baseline,
                                    value=value, residual=value-f.baseline, net=net))
        finish(owner)

    def choose(state, history):
        action = act(state, history=history)
        d = bridge.demand
        name = origin(bridge, d.condition) if d else "none"
        mode = "frozen" if bridge.read_only else "training"
        if not bridge.read_only:
            planned.add(len(frames))
        counts = decisions[mode + "_" + name]
        counts["planned"] += 1
        scores = system.policy.last_plan.components
        counts["priced"] += int(bridge.demand_price() > 0.)
        counts["bonus"] += int(scores["stage_bonus"] > 0.)
        if action != scores["local_action"]:
            counts["switches"] += 1
            switches.append(dict(mode=mode, fit=len(fits), origin=name, route=bridge.return_key(),
                                 index=len(frames) if not bridge.read_only else None,
                                 step=bridge._step_index, action=action, local=scores["local_action"],
                                 terms=d.condition.terms if d and d.condition else ()))
        return action

    with patch.object(progress, "_finish", observe_end), patch.object(system.policy, "act", choose), \
            patch.object(bridge, "observe_step", observe):
        for r_index in range(rounds):
            system.begin_training_round()
            if decay and r_index:
                cfg = system.config
                system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**r_index)
            rows = system.collect_round()
            if fits:
                passages.extend(inspect_passages(bridge, frames, len(training), len(fits)))
                entries.extend(entry_scores(system, len(training), len(fits)))
                random.extend(randomized_starts(bridge, frames, len(training), planned, starts, len(fits)))
            for r in rows:
                digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
            training.extend(rows)
            with patch.object(stage_bridge, "observable_concepts", wraps=stage_bridge.observable_concepts) as share, \
                    patch.object(stage_bridge, "exit_conditions", wraps=stage_bridge.exit_conditions) as exits:
                system.fit(training)
                graph = share.call_args.args[0]
                fit = inspect_fit(bridge, len(graph.roots) if graph else 0,
                                  exits.call_args.kwargs["alternatives"] or {})
                fit["epsilon"] = system.behavior.epsilon
                fit["proposed"] = system.stage_entry_shadow.report["proposed"]
                fit["entry_expressions"] = entry_expressions(system.stage_entry_shadow.pending)
                fits.append(fit)
        routes = trace_routes(progress.diagnostics()["routes"], samples, frames)
        frozen = []
        for i in range(worlds):
            frozen_states.append([])
            frozen.append(system.evaluate(1, seed_base=4_000_000+seed+i)["mean_net_return"])
    history = [dict(episode=f.episode, step=f.step, action=f.action, after=f.after,
                    cut=f.cut, done=f.done, reward=f.reward, pain=f.pain, planned=i in planned)
               for i, f in enumerate(frames)]
    return dict(task=task, seed=seed, decay=decay, digest=digest.hexdigest(), fits=fits, timeline=history,
                decisions=decisions, switches=switches, routes=routes, frozen=frozen,
                random=random, entries=entries, passages=passages, frozen_states=frozen_states)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=tuple(FACTORIES), default=["DelayedCartPole", "Flappy"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7301, 12101, 12301])
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--decay", action="store_true", help="use the standard round-wise epsilon schedule")
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.rounds < 1 or args.worlds < 0:
        parser.error("expected positive training rounds and nonnegative evaluation worlds")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        data = list(pool.map(collect, product(args.tasks, args.seeds, [args.worlds], [args.decay], [args.rounds])))
    ROOT.mkdir(parents=True, exist_ok=True)
    filename = args.out or ("stage_target_decay.json" if args.decay else "stage_target_trace.json")
    (ROOT / filename).write_text(json.dumps(data, allow_nan=False, default=lambda x: x.item()), encoding="utf8")
    for task in args.tasks:
        selected = [r for r in data if r["task"] == task]
        print(task, len(selected), "training seeds",
              sum(len(t["pairs"]) for r in selected for t in r["routes"]), "within episode",
              sum(len(t["same_prefix"]) for r in selected for t in r["routes"]), "matched prefix")
