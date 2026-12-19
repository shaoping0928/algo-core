"""Compare complete training runs on the same worlds. No labels from held-out
episodes or unexecuted branches are passed to discovery or parameter fitting.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, is_dataclass
from hashlib import sha256
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np

from core.arch import SystemConfig, WindowMemory, build_search_system
from core.arch.fuzzy_pointer import FuzzyPointerConfig
from core.arch.rule_features import RuleFeatureConfig
from core.arch.search_monitor import SearchMonitorConfig
from core.arch.stage_forecast import StageForecastConfig
from core.arch.stage_recall import StageRecallConfig
from probes.architecture_learning_trace import JOINT
from probes.rule_retention_audit import FACTORIES
from probes.transition_shadow_ab import CASES, ROOT

ARMS = ("plain", "recent", "integrated", "full")


def build(task, seed, arm, rounds):
    factory = FACTORIES[task]
    opts = dict(node_circuit_gpu=False, n_trees=4, min_leaf=2, step_stride=1,
                beam_width=6, ensemble_rounds=1)
    cfg = SystemConfig(rounds=rounds, steps_per_round=384, max_episode_steps=240,
                       max_history=5, epsilon=.4, horizon=6, seed=seed, experience_tree=True)
    if arm != "plain":
        opts.update(residual_rules=True, world_rule_review=True, world_rule_affine=True,
                    world_rule_sharing=True, world_rule_properties=True, world_rule_quick_screen=True,
                    stage_search=True, concept_growth=True, shared_concept_slots=12,
                    stage_partition_memory=True, stage_rule_memory=True, stage_demand_review=True,
                    stage_value_mode="validated", stage_event_horizons=(6, 16, 32, 64),
                    event_rule_shadow=True, dyadic_shadow=True, event_inquiry_shadow=True,
                    event_scene_shadow=True)
    if arm in ("integrated", "full"):
        opts.update(world_rule_specialization=True, stage_action_contrast=True,
                    search_monitor=SearchMonitorConfig(reflection=True, reflection_incremental=True),
                    stage_recall=StageRecallConfig(near_radius=1., fuzzy=FuzzyPointerConfig()),
                    stage_forecasts=StageForecastConfig(feature_search=RuleFeatureConfig()))
    if arm == "full":
        cfg.local_error_correction = cfg.stage_transfer_shadow = True
        cfg.curiosity_weight = .5
        opts.update(JOINT)
        opts.update(use_boundary_rules=True, transition_patches=True, online_transition=True,
                    path_tie_break=True, beam_tie_reserve=1)
    system = build_search_system(factory, cfg, memory=WindowMemory(factory(seed).obs_dim, 2), **opts)
    return system, dict(config=asdict(system.config), options=opts, window=2)


def training_state(s):
    bank = getattr(s.world, "rule_bank", None)
    monitor = getattr(s.planner, "search_monitor", None)
    return dict(frames=len(s.experience_tree.frames),
                registered=len(s.node_bank.derived_nodes),
                associations=len(s.edge_bank.edges_of(kind="association")),
                rules=sum(len(x.active()) for x in bank.learners) if bank else 0,
                clocks=[x.clock for x in bank.learners] if bank else [],
                settled=monitor.settled if monitor else 0,
                reflection=monitor.reflection.settled if monitor else 0)


def evaluate(s, seed, worlds, *, trial=False):
    counts, examples = Counter(), []
    act = s.policy.act
    bank = getattr(s.world, "rule_bank", None)
    bridge = s.stage_bridge
    def choose(state, history):
        if bank:
            bank.control.intervened = False
        action = act(state, history=history)
        c = s.policy.last_plan.components
        changed = int(c["local_action"]) != int(action)
        counts.update(plans=1, requests=int(bridge is not None and bridge.demand is not None),
                      bonus=int(c["stage_bonus"] != 0), changed=int(changed),
                      progress=int("stage_progress" in c),
                      progress_applied=int(c.get("stage_progress_applied", 0)),
                      progress_changed=int(c.get("stage_progress_change", 0)),
                      continuation_changed=int(c["continuation_change"]),
                      monitor=int(c.get("monitor_controlled", 0)),
                      world=int(bool(bank and bank.control.intervened)),
                      forecasts=int(bool(c.get("stage_event_horizons"))))
        if changed and len(examples) < 3:
            examples.append(dict(index=counts["plans"]-1, action=int(action),
                                 local=int(c["local_action"]), bonus=float(c["stage_bonus"]),
                                 gap=float(c["local_cost_gap"])))
        return action

    with ExitStack() as stack:
        if not trial and bank and bank.control.allowed():
            # Enable the existing intervention counter only when this
            # exact version already has the right to modify forecasts.
            stack.enter_context(patch.object(bank.control, "trial_version", bank.control.version))
        if trial:
            # Stress test on a frozen policy only. Do not approve a version,
            # create unverified rules, or write back any trial results.
            stack.enter_context(patch.object(bridge.progress, "trial", True))
            stack.enter_context(patch.object(bank.control, "trial_version", bank.control.version))
            stack.enter_context(patch.object(s.planner.search_monitor.reflection,
                                              "trial_version", s.world.signal_version))
        stack.enter_context(patch.object(s.policy, "act", choose))
        result = s.evaluate(worlds, seed_base=seed, details=True)
    assert sum(result["world_steps"]) == counts["plans"]
    events = result.pop("stage_events", [])
    counts["recall_traces"] = sum(bool(x.get("stage_recall")) for x in events)
    shadow = result.pop("transition_shadow", None)
    if shadow:
        result["scene_queries"] = shadow["scenes"]["queries"]
    return dict(result, counts=counts, examples=examples)


def run(job):
    task, seed, arm, args = job
    start = perf_counter()
    s, settings = build(task, seed, arm, args.rounds)
    if args.no_associations and arm == "full":
        s.edge_bank.record_association = False
    data, trace = [], []
    digest = sha256()
    for i in range(args.rounds):
        s.begin_training_round()
        s.behavior.epsilon = max(s.config.min_epsilon, s.config.epsilon * s.config.epsilon_decay**i)
        rows = s.collect_round()
        data.extend(rows)
        if any(e.mean_delta is not None and not np.isfinite(e.mean_delta).all()
               for e in s.edge_bank.edges.values()):
            raise ValueError("non-finite transition edge")
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action,
                                tuple(r.next_obs), r.signal)).encode())
        s.fit(data)
        trace.append(dict(training_state(s), digest=digest.hexdigest(),
                          terminals=sum(int(r.signal.done) for r in rows),
                          net=sum(float(r.signal.dopamine-r.signal.pain) for r in rows)))
        print(task, seed, arm, i+1, round(perf_counter()-start, 2), flush=True)
    locked = training_state(s)
    assert locked["frames"] == len(data) == args.rounds*s.config.steps_per_round
    trained = perf_counter()
    # Only the training cap is 240. Let each native environment end for the
    # two-window control review and final quality measurement.
    s.config.max_episode_steps = min(args.cap, {"DelayedCartPole": 500, "Flappy": 2000}.get(task, 30))
    settings["evaluation_cap"] = s.config.max_episode_steps
    reviews = {}
    if arm in ("integrated", "full"):
        methods = [s.review_stage_progress_control, s.review_world_rule_control, s.review_search_control]
        if s.value.fast_risk_control_review and s.value.fast_risk_head is not None:
            methods.append(s.review_fast_risk_control)
        for i, method in enumerate(methods):
            check = method(seed_base=args.review_base + 100_000*i + seed,
                           pairs_per_window=args.pairs)
            reviews[method.__name__] = {k: v for k, v in check.items() if k != "active"}
            assert training_state(s) == locked
            print(task, seed, arm, method.__name__, check["approved"], flush=True)
    reviewed = perf_counter()
    test = evaluate(s, args.test_base+seed, args.worlds)
    assert training_state(s) == locked
    stress = None
    if args.trial and arm == "full":
        stress = evaluate(s, args.test_base+seed, args.worlds, trial=True)
        assert training_state(s) == locked
    return dict(task=task, seed=seed, arm=arm, settings=settings, train=trace, reviews=reviews,
                evaluation=test, stress=stress, train_seconds=trained-start,
                review_seconds=reviewed-trained, total_seconds=perf_counter()-start)


def encode(obj):
    return asdict(obj) if is_dataclass(obj) else obj.item()


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--tasks", nargs="+", choices=list(FACTORIES))
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--worlds", type=int, default=24)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--cap", type=int, default=2000)
    p.add_argument("--review-base", type=int, default=15_000_000)
    p.add_argument("--test-base", type=int, default=9_300_000)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--trial", action="store_true")
    p.add_argument("--no-associations", action="store_true",
                   help="Reproduce the full arm before co-change recording was restored")
    p.add_argument("--out", default="joint_quality")
    args = p.parse_args()
    cases = [(t, seed + args.offset) for t, seed in CASES if not args.tasks or t in args.tasks]
    jobs = [(t, seed, arm, args) for t, seed in cases for arm in args.arms]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for f in as_completed(futures):
            row = f.result()
            row["protocol"] = vars(args)
            path = out / "{task}_{seed}_{arm}.json".format(**row)
            path.write_text(json.dumps(row, indent=2, allow_nan=False, default=encode), encoding="utf8")
            print(path, row["evaluation"]["mean_steps"], row["evaluation"]["mean_net_return"], flush=True)


if __name__ == "__main__":
    main()
