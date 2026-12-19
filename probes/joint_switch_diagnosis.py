"""One-factor retraining and paired frozen checks of the joint R6 recipe.

Never select a policy from these diagnostic worlds. Full and recent were
already tested there. No review or trial permissions are granted here.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from probes import joint_quality as joint

ROOT = joint.ROOT / "joint_switches"
# Each name groups compatible switches with the same role. A plus arm starts
# from the integrated reference. A minus arm starts from the joint model.
BLOCKS = {
    "world": ("world_residual", "transition_patches", "online_transition"),
    "fast": ("fast_value", "fast_value_gate", "fast_risk"),
    "path": ("path_tie_break", "beam_tie_reserve", "hop_steps"),
    "boundary": ("use_boundary_rules",),
    "explore": ("curiosity_weight",),
    "inputs": ("local_error_correction", "node_min_next_corr", "node_max_next_cols"),
    "stage": ("stage_prefer_validated_factor", "stage_guard_return", "stage_split_credit",
              "stage_risk_guard", "stage_cooldown_steps", "virtual_bridge", "virtual_bridge_weight",
              "stage_transfer_shadow"),
}
SINGLE = {name: (name,) for items in BLOCKS.values() for name in items}
SCREEN = (*BLOCKS, "stage_guard_return", "virtual_bridge_weight")


def system(task, seed, variant):
    config = {"local_error_correction": True, "stage_transfer_shadow": True, "curiosity_weight": .5}
    options = dict(joint.JOINT, use_boundary_rules=True, transition_patches=True,
                   online_transition=True, path_tie_break=True, beam_tie_reserve=1)
    base = joint.build_search_system
    selected = set()
    if variant not in ("recent", "full", "integrated"):
        for item in variant[1:].split(","):
            selected.update((SINGLE | BLOCKS)[item])
        if variant[0] not in "+-":
            raise ValueError("prefix a switch with + or -")
    add = variant.startswith("+")

    def constructor(factory, cfg, **kw):
        for key in selected:
            if key in config:
                setattr(cfg, key, config[key] if add else getattr(joint.SystemConfig(), key))
            elif add:
                kw[key] = options[key]
            else:
                kw.pop(key)
        # Skip read-only diagnostics. Check both end points against the
        # complete original training hashes and held-out trajectories.
        for key in ("event_rule_shadow", "event_inquiry_shadow", "event_scene_shadow",
                    "dyadic_shadow", "stage_forecasts"):
            kw.pop(key, None)
        return base(factory, cfg, **kw)

    arm = ("integrated" if add else "full") if selected else variant
    with patch.object(joint, "build_search_system", constructor):
        return joint.build(task, seed, arm, 6)[0]


def reference(task, seed, arm):
    group = ("joint_quality_connected_r6" if arm == "full" else
             "joint_quality_extra_r6" if seed >= 830000 else "joint_quality_r6")
    path = joint.ROOT / group / f"{task}_{seed}_{arm}.json"
    return json.loads(path.read_text(encoding="utf8"))


def run(job):
    task, seed, variant, worlds = job
    start = perf_counter()
    s = system(task, seed, variant)
    rows, rounds = [], []
    h = sha256()
    for i in range(6):
        s.begin_training_round()
        cfg = s.config
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        batch = s.collect_round()
        rows.extend(batch)
        for r in batch:
            h.update(repr((r.episode, r.step, tuple(r.obs), r.action,
                           tuple(r.next_obs), r.signal)).encode())
        s.fit(rows)
        b = s.stage_bridge
        rounds.append(dict(digest=h.hexdigest(), terminal=sum(int(r.signal.done) for r in batch),
                           moves=[int(r.action) for r in batch],
                           support={k: (n, avg, b._low_return(k)) for k, (n, avg) in b._arrival_stats.items()},
                           entry={k: [e.dst_stage for e in b._entry_edges(k, None)]
                                  for k in set(b._stage_edges) | set(b._continuations)},
                           cuts=sum(int(f.cut is not None) for f in s.experience_tree.frames[-len(batch):]),
                           registered=len(s.node_bank.derived_nodes)))
    assert len(rows) == 2304
    assert not s.stage_bridge.progress.control and not s.world.rule_bank.control.allowed()
    s.config.max_episode_steps = 500 if task == "DelayedCartPole" else 2000
    lock = joint.training_state(s)
    evaluation = joint.evaluate(s, 9300000+seed, worlds)
    assert lock == joint.training_state(s)
    full = reference(task, seed, "full")
    recent = reference(task, seed, "recent")
    matches = {}
    for key, ref in (("full", full), ("recent", recent)):
        matches[key] = [a["digest"] == b["digest"] for a, b in zip(rounds, ref["train"])]
        assert matches[key][0]
        if variant == key:
            assert all(matches[key])
            assert evaluation["world_steps"] == ref["evaluation"]["world_steps"][:worlds]
    result = dict(task=task, seed=seed, variant=variant, rounds=rounds, matches=matches,
                  evaluation=evaluation, time=perf_counter()-start)
    file = ROOT / f"{task}_{seed}_{variant}_{worlds}.json"
    file.write_text(json.dumps(result, default=joint.encode, allow_nan=False), encoding="utf8")
    return file.name, round(evaluation["mean_steps"], 1), evaluation["counts"]["requests"]


def paired(task, seeds, baseline, alternative, worlds):
    """Compare the same ordered evaluation worlds, keeping training seeds explicit."""
    def load(seed, arm):
        if arm == "integrated" and seed < 830000:
            record = reference(task, seed, arm)
        elif arm in ("recent", "full") and worlds == 24:
            record = reference(task, seed, arm)
        else:
            file = ROOT / f"{task}_{seed}_{arm}_{worlds}.json"
            record = json.loads(file.read_text(encoding="utf8"))
        assert (record["task"], record["seed"]) == (task, seed)
        return record.get("train", record.get("rounds")), record["evaluation"]

    records, differences = [], []
    for seed in seeds:
        ltrain, left = load(seed, baseline)
        rtrain, right = load(seed, alternative)
        assert ltrain[0]["digest"] == rtrain[0]["digest"]
        a, b = left["world_steps"], right["world_steps"]
        assert len(a) == len(b) == worlds
        differences.extend(y-x for x, y in zip(a, b))
        records.append(dict(seed=seed, before=mean(a), after=mean(b),
                            same_training=ltrain[-1]["digest"] == rtrain[-1]["digest"],
                            requests=right["counts"]["requests"], bonus=right["counts"]["bonus"],
                            changed=right["counts"]["changed"]))
    return dict(before=mean(r["before"] for r in records), after=mean(r["after"] for r in records),
                delta=mean(differences), longer=sum(x > 0 for x in differences),
                same=differences.count(0), shorter=sum(x < 0 for x in differences), seeds=records)


def summarize():
    pilot = (18701, 21101)
    seeds = (*pilot, 848701, 851101)
    cart = "DelayedCartPole"
    variants = ("recent", *("-"+k for k in SCREEN))
    data = dict(
        screening={task: {arm: paired(task, pilot, "full", arm, 12) for arm in variants}
                   for task in (cart, "Flappy")},
        risk={a+" to "+b: paired(cart, seeds, a, b, 24) for a, b in (
            ("full", "-fast_risk"), ("integrated", "+fast_risk"), ("recent", "integrated"))})
    (ROOT / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summarize", action="store_true", help="Aggregate the completed R6 experiments")
    p.add_argument("--tasks", nargs="+", default=["DelayedCartPole", "Flappy"])
    p.add_argument("--seeds", type=int, nargs="+", default=[18701, 21101])
    p.add_argument("--variants", nargs="+", default=["full", "recent", *("drop:"+k for k in SCREEN)],
                   help="Use drop:NAME to remove from full, +NAME to add to integrated")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--worlds", type=int, default=12, choices=range(1, 25))
    args = p.parse_args()
    if args.summarize:
        summarize()
        raise SystemExit
    ROOT.mkdir(parents=True, exist_ok=True)
    jobs = [(t, seed, v.replace("drop:", "-"), args.worlds) for v in args.variants
            for t in args.tasks for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        fs = [pool.submit(run, job) for job in jobs]
        for f in as_completed(fs):
            print(*f.result(), flush=True)
