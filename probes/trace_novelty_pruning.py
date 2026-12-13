"""Follow the two eventual winners through intermediate beam pruning at the first fork."""
import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path

import numpy as np

from core.arch.sequence_planner import SequenceSearchPlanner
from probes.architecture_learning_trace import trace_system
from probes.trace_input_novelty import reference


def beam(planner, weight, state, world, value, objective, actions, history, *, rebinned):
    view = copy(planner)
    view.stage_bridge = copy(planner.stage_bridge)
    view.stage_bridge.read_only = True
    view.score_policy = copy(planner.score_policy)
    view.curiosity_weight = weight
    score, prune = view.score_policy.score, view._prune_indices
    paths, levels, winners = [()], [], []
    view.selected_path_sink = winners.append

    def scored(*args, **kwargs):
        nonlocal paths
        paths = [p+(a,) for p in paths for a in actions]
        assert len(paths) == len(args[0]), "unexpected extra search"
        return score(*args, **kwargs)

    def pruned(cost, first, controls):
        nonlocal paths
        keep = prune(cost, first, controls)
        assert [p[0] for p in paths] == list(first)
        levels.append((dict(zip(paths, cost.tolist())), set(paths[j] for j in keep)))
        paths = [paths[j] for j in keep]
        return keep

    view.score_policy.score, view._prune_indices = scored, pruned
    plan = SequenceSearchPlanner.plan(view, state, world, value.shadow_readout(),
                                      objective, actions, history)
    assert len(winners) == 1
    n = planner.novelty_model
    path = winners[0]
    fine = min(view.max_horizon, max(view.max_history, getattr(world, "history_dim", 0), 1))
    assert view.fine_steps is None
    ix = list(range(min(fine, len(path)))) + list(range(fine, len(path), view.step_stride))
    winner = tuple(path[t][0] for t in ix)
    assert winner in levels[-1][1]
    novelty = [n.score(state.as_array()[:n.feature_dim])]
    novelty.extend(n.score(x[:n.feature_dim]) for _, x, _ in path)
    events = []
    for scores, kept in levels:
        length = len(next(iter(scores)))
        frame = min(len(path), fine + (length-fine)*view.step_stride) if length > fine else length
        key = tuple(n._quantized(path[frame-1][1][:n.feature_dim])[0])
        events.append(dict(length=length, frame=frame, novelty=novelty[frame],
                           stored=n.counts.get(key, 0), current=rebinned.get(key, 0),
                           cost=scores[winner[:length]]))
    return dict(actions=winner, initial=novelty[0], cost=plan.cost, stages=events), levels


def trace(root, seed, index=None):
    ref = reference(root, seed)
    raw = json.loads((root/"raw"/str(seed)/"report.json").read_bytes())
    acts = lambda d: [a for b in d["rounds"] for a in b["actions"]]
    name = "pruning.json" if index is None else f"pruning_{index}.json"
    if index is None:
        index = next(i for i, (a, b) in enumerate(zip(acts(ref), acts(raw))) if a != b)
    # Replaying an earlier historical fork is valid only on the same prefix.
    assert acts(ref)[:index] == acts(raw)[:index] and index < len(acts(raw))
    system = trace_system(ref["task"], seed, joint=True)
    cfg, planner = system.config, system.planner
    plan = planner.plan
    result = dict(seed=seed, index=index)
    observed = []
    observe = system.novelty.observe

    def log(x):
        observed.append(np.asarray(x).copy())
        return observe(x)

    system.novelty.observe = log

    def compare(*args):
        if len(system.experience_tree.frames) == index:
            n = system.novelty
            assert n._count == len(observed)
            keys = Counter(map(tuple, n._quantized(np.stack(observed))))
            base, base_sets = beam(planner, 0., *args, rebinned=keys)
            trial, trial_sets = beam(planner, raw["weight"], *args, rebinned=keys)
            aligned = copy(planner)
            aligned.novelty_model = copy(n)
            aligned.novelty_model.counts = keys
            result["rebinned"], _ = beam(aligned, raw["weight"], *args, rebinned=keys)
            assert base["actions"][0] == acts(ref)[index] and trial["actions"][0] == acts(raw)[index]
            for own, other in ((base, trial_sets), (trial, base_sets)):
                for e, (costs, kept) in zip(own["stages"], other):
                    path = own["actions"][:e["length"]]
                    e.update(other_cost=costs.get(path), kept_in_other=path in kept)
            result.update(base=base, trial=trial)
        return plan(*args)

    planner.plan = compare
    rows = []
    for i, b in enumerate(ref["rounds"]):
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        batch = system.collect_round(min(cfg.steps_per_round, index+1-len(system.experience_tree.frames)))
        assert [int(t.action) for t in batch] == b["actions"][:len(batch)]
        if "base" in result:
            break
        rows = (rows+batch)[-cfg.replay_size:]
        system.fit(rows)
    assert "trial" in result
    (root/"raw"/str(seed)/name).write_text(
        json.dumps(result, indent=2, allow_nan=False, default=lambda x: x.item()), encoding="utf8")
    print(seed, index, result["base"]["actions"][0], result["trial"]["actions"][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=18021)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    trace(args.root, args.seed, args.index)
