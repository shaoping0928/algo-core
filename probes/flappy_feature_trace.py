"""Trace the first different action on shared factual prefixes.

Pass one finds the common prefixes. Pass two only instruments the selected
real decisions. No synthetic action is committed or given feedback.
"""
from argparse import ArgumentParser
from copy import copy, deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np

from core.arch.forest_field import _leaf_node_ids
from probes.stage_guidance_transfer import ROOT, build_transfer_system


ARMS = ("both", "edges", "tail", "neither")
SEEDS = (18701, 22101)
PREFIX = ROOT / "flappy_feature_prefixes.json"
OUTPUT = ROOT / "flappy_feature_trace.json"


def names(provider):
    """Mirror the fitted readout layout, including its second copy of the present."""
    assert not provider.max_regions and provider.rbf is None and not provider.normalize
    nodes = [n.name for n in provider.feature_nodes]
    edges = ("related", "energy", "product", "mismatch", "incoming", "cross", "incoming_energy")
    result = []
    for name in nodes:
        result.append("raw." + name)
        if provider.include_edges:
            result.extend(f"edge.{op}.{name}" for op in edges)
    if provider.include_edges and provider.include_input_edges:
        for node in provider.input_nodes:
            result.extend(f"edge.{op}.{node.name}" for op in edges)
    if provider.circuit_features:
        result.extend(f"rc.{op}.{name}" for name in nodes for op in ("cap", "int", "diff", "out"))
    result.extend("concept." + str(i) for i in range(provider.node_bank.concept_capacity))
    result.append("bias")
    assert len(result) == provider.dim
    return result


def training_support(system, encoded):
    """Count distinct recorded arrivals in each fitted leaf, before tree bootstrap resampling."""
    field, provider = system.value.field, system.value.feature_provider
    # Match readout._transitions exactly. A batched dot product can move a
    # training row on the threshold by one ULP and change its leaf.
    raw = np.stack([provider.transform(r.next_state) for r in encoded])
    x = field.features.transform(raw)
    assert field.features.augment_abs and not field.features.augment_quadratic
    assert len(field._snapshots) == 1 and field._pre_packed is None
    supports = {}
    for name, forest in (("risk", field._pain_packed), ("value", field._val_packed)):
        ids = _leaf_node_ids(forest, x)
        count = np.bincount(ids.ravel(), minlength=len(forest[1]))
        positive = np.bincount(ids[[r.signal.pain > .5 for r in encoded]].ravel(),
                               minlength=len(forest[1]))
        supports[name] = np.column_stack([count, positive])
    return supports


def split_trace(field, columns, forest, x, support, head, depth):
    """For each tree, find the first predicate separating the two action paths."""
    roots, fs, thresholds, left, right, values, _ = forest
    keep = field.keep_cols
    leaves = _leaf_node_ids(forest, x)
    estimates = values[leaves]
    splits = []
    for tree, root in enumerate(roots):
        if estimates[0, tree] == estimates[1, tree]:
            continue
        node = int(root)
        while left[node] != right[node]:
            col = int(fs[node])
            branch = x[:, col] <= thresholds[node]
            if branch[0] != branch[1]:
                raw = keep[col % len(keep)]
                splits.append(dict(head=head, depth=depth, tree=tree, node=node, column=int(raw),
                                   feature=columns[raw], absolute=bool(col >= len(keep)),
                                   threshold=float(thresholds[node]), inputs=x[:, col].tolist(),
                                   leaves=leaves[:, tree].tolist(), estimates=estimates[:, tree].tolist(),
                                   support_and_pain=support[leaves[:, tree]].tolist()))
                break
            node = int(left[node] if branch[0] else right[node])
        else:
            raise AssertionError("different leaves without a separating predicate")
    return estimates.mean(axis=1), splits


def trace_layers(system, layers, support):
    """Follow the best surviving path for each root action through every prune."""
    value, planner = system.value, system.planner
    policy, field = planner.score_policy, value.field
    columns = names(value.feature_provider)
    assert system.action_space == (0, 1) and len(layers) == 6 and planner.step_stride == 1
    paths, gaps = [""], []
    for layer in layers:
        branches = [x+str(a) for x in paths for a in system.action_space]
        layer["paths"] = branches
        paths = [branches[k] for k in layer["keep"]]
        best = [next(k for k in layer["keep"] if branches[k].startswith(str(a))) for a in (0, 1)]
        layer["best"] = best
        gaps.append(float(np.diff(layer["cost"][best])[0]))
    pair = [layers[-1]["paths"][i] for i in layers[-1]["best"]]
    final = layers[-1]
    best = final["best"]
    report = dict(paths=pair, gaps=gaps, cost=final["cost"][best].tolist(),
                  risk=final["risk"][best].tolist(), value=final["value"][best].tolist(),
                  bonus=(final["local"]-final["cost"])[best].tolist())
    observed, splits = [], []
    for depth, layer in enumerate(layers, 1):
        idx = [layer["paths"].index(p[:depth]) for p in pair]
        states, circuits = layer["states"][idx], layer["circuits"][idx]
        x = field.features.transform(value._states(states, circuits))
        item = dict(depth=depth, predicted=states[:, :6].tolist())
        for name, forest, output in (("risk", field._pain_packed, "p"),
                                     ("value", field._val_packed, "v")):
            result, tests = split_trace(field, columns, forest, x, support[name], name, depth)
            np.testing.assert_allclose(result, layer[output][idx], atol=1e-9, rtol=1e-9)
            item[name] = result.tolist()
            splits.extend(tests)
        observed.append(item)
    score = (np.array(report["risk"])*policy.risk_weight
             - np.array(report["value"])*policy.value_weight - report["bonus"])
    np.testing.assert_allclose(score, report["cost"], atol=1e-10, rtol=1e-10)
    report.update(steps=observed, tests=splits)
    return report


def shadow_test(view, state, history, predicate=None, side=0):
    """Clamp one split in one tree and redo the entire search, never step a world."""
    field = copy(view.value.field)
    readout = copy(view.value)
    readout.field = field
    if predicate:
        snapshot = list(field._snapshots[0])
        index = 1 if predicate["head"] == "risk" else 3
        packed = list(snapshot[index])
        packed[2] = packed[2].copy()
        packed[2][predicate["node"]] = np.inf if side == 0 else -np.inf
        snapshot[index] = tuple(packed)
        field._snapshots = [tuple(snapshot)]
    planner = copy(view.planner)
    planner.score_policy = copy(planner.score_policy)
    planner.stage_bridge = deepcopy(planner.stage_bridge)
    result = planner.plan(state, view.world, readout, view.objective, view.action_space, history)
    return int(result.first_action), float(result.cost)


def capture(system, state, history, act, details, key, support):
    """Instrument the original planner only, excluding any internal control replay."""
    planner, bank = system.planner, system.value
    policy = planner.score_policy
    view = system._stage_review_view(planning_only=True)
    view.planner.stage_bridge = deepcopy(planner.stage_bridge)
    root = deepcopy(state)
    layers = []
    prune = type(planner)._prune_indices
    decide = type(bank).decision_batch
    score = type(policy).score

    def inputs(instance, states, **kwargs):
        result = decide(instance, states, **kwargs)
        if instance is bank:
            layers.append(dict(states=states.copy(), circuits=kwargs["circuits"].copy(),
                               p=result[0].copy(), v=result[1].copy()))
        return result

    def prices(instance, *args, **kwargs):
        result = score(instance, *args, **kwargs)
        if instance is policy and layers and "cost" not in layers[-1]:
            layers[-1].update(zip(("cost", "local", "risk", "value"), (v.copy() for v in result)))
        return result

    def retain(instance, cost, first_action, actions, **kwargs):
        keep = prune(instance, cost, first_action, actions, **kwargs)
        if instance is planner:
            np.testing.assert_array_equal(layers[-1]["cost"], cost)
            layers[-1]["keep"] = keep
        return keep

    with (patch.object(type(bank), "decision_batch", inputs),
          patch.object(type(policy), "score", prices),
          patch.object(type(planner), "_prune_indices", retain)):
        action = int(act(state, history=history))
    plan = system.policy.last_plan
    assert plan and plan.first_action == action
    trace = trace_layers(system, layers, support)
    assert np.isclose(trace["cost"][action], plan.cost, rtol=1e-9, atol=1e-10)
    trace.update(action=action, local=int(plan.components["local_action"]), obs=root.as_array().tolist(),
                 history=history.tolist(), circuit=root.info["circuit"].tolist(),
                 stage=planner.stage_bridge.demand.stage_signal if planner.stage_bridge.demand else None)
    same, same_cost = shadow_test(view, root, history)
    assert same == action and abs(same_cost-plan.cost) < 1e-9
    tests = {}
    for t in trace["tests"]:
        tests[t["head"], t["node"]] = t
    sensitivity = []
    for t in tests.values():
        change = [shadow_test(view, root, history, t, side) for side in (0, 1)]
        sensitivity.append(dict(head=t["head"], node=t["node"], feature=t["feature"],
                                actions=[m[0] for m in change], cost=[m[1] for m in change]))
    trace["clamps"] = sensitivity
    details[key] = trace
    return action


def make_system(seed, arm):
    return build_transfer_system(
        "Flappy", seed, "review", stage_value_mode="validated",
        stage_event_horizons=(6, 16, 32, 64), node_include_edges=arm in ("both", "edges"),
        value_td_truncated="bootstrap" if arm in ("both", "tail") else "mc")


def run(job):
    seed, arm, targets = job
    system = make_system(seed, arm)
    cfg = system.config
    data, episodes, details = [], [], {}
    chosen = set(targets)
    digest = sha256()
    support = None
    for i in range(6):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        act = system.behavior.act

        def train(state, history):
            key = f"train/{len(system.experience_tree.frames)}"
            if key in chosen:
                return capture(system, state, history, act, details, key, support)
            return act(state, history=history)

        with patch.object(system.behavior, "act", train):
            rows = system.collect_round()
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
            key = f"train/{len(data)}"
            if key in details:
                details[key].update(episode=r.episode, step=r.step)
            data.append(r)
        encoded = system.fit(data)
        if targets and i in (0, 5):
            support = training_support(system, encoded)

    act = system.policy.act
    for world in range(9_300_000+seed, 9_300_000+seed+24):
        actions = []

        def evaluate(state, history):
            key = f"{world}/{len(actions)}"
            action = (capture(system, state, history, act, details, key, support) if key in chosen
                      else act(state, history=history))
            actions.append(int(action))
            return action

        with patch.object(system.policy, "act", evaluate):
            metrics = system.evaluate(1, seed_base=world)
        assert metrics["mean_steps"] == len(actions)
        episodes.append(actions)
    assert chosen == details.keys()
    return dict(seed=seed, arm=arm, train=[r.action for r in data], digest=digest.hexdigest(),
                worlds=episodes, details=details)


def first_difference(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    if len(a) != len(b):
        raise AssertionError("same actions led to different episode lengths")
    return None


def compare(runs):
    reports = []
    for seed in SEEDS:
        models = {r["arm"]: r for r in runs if r["seed"] == seed}
        current = models["both"]
        for arm in ARMS[1:]:
            other = models[arm]
            train = first_difference(current["train"], other["train"])
            worlds = []
            for i, (a, b) in enumerate(zip(current["worlds"], other["worlds"], strict=True)):
                step = first_difference(a, b)
                worlds.append(dict(world=9_300_000+seed+i, step=step, steps=[len(a), len(b)],
                                   actions=None if step is None else [a[step:step+8], b[step:step+8]]))
            reports.append(dict(seed=seed, other=arm, train=train, worlds=worlds))
    return reports


def targets_for(reports, seed, arm):
    keys = set()
    for case in reports:
        if case["seed"] != seed or arm not in ("both", case["other"]):
            continue
        if case["train"] is not None:
            keys.add("train/" + str(case["train"]))
        for w in case["worlds"]:
            if w["step"] is not None:
                keys.add(str(w["world"]) + "/" + str(w["step"]))
    return sorted(keys)


def verify(runs):
    paired = ROOT/"architecture_repair_ablation.json"
    if paired.is_file():
        expected = json.loads(paired.read_text(encoding="utf8"))
        for r in runs:
            edges, tail = r["arm"] in ("both", "edges"), r["arm"] in ("both", "tail")
            row, = [x for x in expected if x["task"] == "Flappy" and x["seed"] == r["seed"]
                    and x["edges"] == edges and x["bootstrap"] == tail]
            assert row["steps"] == [len(w) for w in r["worlds"]]


def assemble(reports, runs):
    details = {f"{r['seed']}/{r['arm']}": r["details"] for r in runs}
    for comparison in reports:
        seed, arm = comparison["seed"], comparison["other"]
        for key in targets_for([comparison], seed, arm):
            a, b = [details[f"{seed}/{label}"][key] for label in ("both", arm)]
            assert a["action"] != b["action"]
            for field in ("obs", "history"):
                np.testing.assert_array_equal(a[field], b[field])
            if key.startswith("train/"):
                np.testing.assert_array_equal(a["circuit"], b["circuit"])
    OUTPUT.write_text(json.dumps(dict(comparisons=reports, traces=details), allow_nan=False,
                                 default=lambda x: x.item()), encoding="utf8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--prefixes-only", action="store_true")
    parser.add_argument("--reuse-prefixes", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.reuse_prefixes:
            first = json.loads(PREFIX.read_text(encoding="utf8"))
        else:
            first = list(pool.map(run, [(s, a, []) for s in SEEDS for a in ARMS]))
            verify(first)
            PREFIX.write_text(json.dumps(first), encoding="utf8")
        reports = compare(first)
        for r in reports:
            print(r["seed"], r["other"], r["train"], [w["step"] for w in r["worlds"]], flush=True)
        if args.prefixes_only:
            return
        runs = list(pool.map(run, [(s, a, targets_for(reports, s, a)) for s in SEEDS for a in ARMS]))
    verify(runs)
    for a, b in zip(first, runs, strict=True):
        assert a == dict(b, details={})
    assemble(reports, runs)


if __name__ == "__main__":
    main()
