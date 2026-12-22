"""Paired pointer evaluation on existing binding and numeric transfer probes.

python -m probes.pointer_evaluation_transfer [--discovery] [--stage]
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from core.arch import InternalControlConfig, PointerSearchConfig, ReferenceRuleController
from core.arch.rule_discovery import DiscoveryConfig
from probes import feature_relay_probe as relay
from probes.mechanism_diag_l1_binding import eval_pointer_search


MODES = ("individual", "incremental", "conditional")
NOISE = (0.0, 0.15, 0.25)
SEEDS = (7, 17, 27)
COUNT = 128


def settings(mode):
    if mode == "control":
        return dict(evaluation="incremental", discovery=DiscoveryConfig(control=InternalControlConfig()))
    if mode == "discovery":
        return dict(evaluation="incremental", discovery=DiscoveryConfig())
    return dict(evaluation=mode)


def composition(seed, *, control=None):
    """Controlled capability test: unseen results, new keys and a changed relation."""
    rng = Random(seed)
    examples = []
    for i in range(6 + COUNT):
        x, y, z = rng.randrange(200, 500), rng.randrange(5000, 10000), rng.randrange(5, 98)
        a, b = (seed, i, 0), (seed, i, 1)
        target = y + z if i < 3 else x * (y + z)
        assert target not in (x, y, z)
        examples.append(([(a, x), (b, y)], (a, b, z), target))

    arms = {}
    for depth in (0, 1, 2):
        discovery = DiscoveryConfig(
            operators=("add", "sub", "mul", "div") if depth else (), depth=max(1, depth),
            control=control)
        ctrl = ReferenceRuleController(path_search=PointerSearchConfig(
            max_hops=1, evaluation="incremental", discovery=discovery))
        trace = []
        held = Counter(correct=0, wrong=0, abstain=0)
        for step, (records, ctx, actual) in enumerate(examples):
            ctrl.begin_episode()
            ctrl.focus(ctrl.group([ctrl.remember_leaf(row) for row in records]))
            result = ctrl.forecast(ctx, baseline=-1, learn=step < 6)
            if step < 6:
                outcome = ctrl.observe_result(ctx, actual, prediction=result.value, rule=result.path)
                trace.append(dict(predicted=result.value, actual=actual,
                                  proposed=[asdict(p) for p in outcome.proposed],
                                  verified=[asdict(p) for p in ctrl.rules.evidence
                                            if ctrl.rules.verified(p)]))
            else:
                held["abstain" if result.path is None else
                     "correct" if result.value == actual else "wrong"] += 1
        arms[str(depth)] = dict(train=trace, held=held, discovery=ctrl.rules.discovery_stats)
        if control:
            arms[str(depth)]["operations"] = dict(ctrl.rules.internal_control.stats)
    return dict(seed=seed, arms=arms)


def binding(job, *, modes=MODES):
    """Use the original growth settings and fixed data/noise seeds for every arm."""
    level, noise = job
    options = dict(n_train=350 if noise else 250, max_rules=48 if noise else 32,
                   min_conf=4 if noise else 2, train_noise_rate=noise,
                   min_precision=0.65 if noise else 0.75, reliability_arbitration=True,
                   max_guards_per_hop=3, balanced_frontier=True, context_priority=True,
                   evidence_capacity=512)
    arms = {mode: eval_pointer_search(level, **settings(mode), **options) for mode in modes}
    return dict(level=level, options=options, arms=arms)


def feature_relay(seed, *, modes=MODES):
    """The recursive arm of feature_relay_probe.run, sharing all four batches."""
    rng = Random(seed)
    permutation = rng.sample(range(5), 5)
    first, second, held_a, held_b = [
        [relay.example(rng, permutation, transfer) for _ in range(n)]
        for n in (6, COUNT) for transfer in (False, True)]
    reference = relay.controller().rules
    arms = {}
    for mode in modes:
        model = ReferenceRuleController(max_rules=reference.max_rules,
                                        path_search=replace(reference.config, **settings(mode)))
        a = relay.train(model, first)
        prior = set(model.rules.concepts.roots)
        # Keep all held-out mounts, including scratch memory, out of phase B.
        before = relay.evaluate(deepcopy(model), held_a)
        b = relay.train(model, second)
        discovery_stats = dict(getattr(model.rules, "discovery_stats", {}))
        after = relay.evaluate(model, held_b, prior)
        arms[mode] = dict(
            online_correct=[sum(x["predicted"] == x["actual"] for x in phase) for phase in (a, b)],
            discovery_stats=discovery_stats,
            first=before["scores"], transfer=after["scores"],
            retention=relay.evaluate(model, held_a)["scores"],
            expressions=[r["trace"]["expression"] if r["trace"] else None for r in (before, after)],
            checks=relay.interventions(model, held_b, permutation.index(4)))
    return dict(seed=seed, permutation=permutation, arms=arms)


def stage_recall(job):
    """Optional R5 stage_forecasts active arm. Shadow reads cannot choose actions."""
    from core.arch import StageForecastConfig, StageRecallConfig
    from probes.architecture_learning_trace import trace_system

    task, mode = job
    options = StageForecastConfig()
    recall = StageRecallConfig(search=PointerSearchConfig(**settings(mode)),
                               near_radius=options.radius, shadow_only=True)
    system = trace_system(task, 301, stage_recall=recall, stage_forecasts=options)
    cfg = system.config
    counts = Counter(steps=0, demand=0, queries=0, proposed=0, tested=0,
                     baseline_misses=0, opportunities=0, fixed=0, broken=0)
    digest, replay = sha256(), []
    for r in range(5):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**r)
        batch = system.collect_round()
        for frame, row in zip(system.experience_tree.frames[-len(batch):], batch, strict=True):
            # Compare the data seen by the recall mechanisms, not their diagnostics.
            event = (frame.episode, frame.step, frame.before, frame.action, frame.after,
                     frame.reward, frame.pain, frame.done, frame.demand, frame.factor, frame.prediction)
            digest.update(json.dumps(event).encode())
            counts["steps"] += 1
            counts["demand"] += frame.demand is not None
            audit = row.info.get("stage_recall_audit")
            if audit and "correct" in audit:
                counts["queries"] += 1
                counts["proposed"] += audit["proposed"]
                counts["tested"] += audit["tested"]
                counts["baseline_misses"] += not audit["baseline_hit"]
                counts["opportunities"] += audit["visible"] and not audit["baseline_hit"]
                counts["fixed"] += audit["correct"] and not audit["baseline_hit"]
                counts["broken"] += not audit["correct"] and audit["baseline_hit"]
        replay = (replay + batch)[-cfg.replay_size:]
        system.fit(replay)
    rules = system.planner.stage_recall.rules
    verified = sum(rules.verified(p) for p in rules.evidence)
    # Stage recall always has a factual comparator. Count paths authorized
    # in at least one scope at the end, not how often a read was performed.
    admitted = verified if mode == "individual" else len({
        path for (path, _), review in rules.usage_review(unopposed=False).items() if review.admitted})
    return dict(task=task, seed=301, rounds=5, mode=mode, trajectory=digest.hexdigest(),
                discovery_stats=dict(getattr(rules, "discovery_stats", {})),
                counts=counts, verified=verified, admitted_paths=admitted)


def summarize(bindings, relays):
    summary = {}
    for mode in bindings[0]["arms"]:
        totals = {}
        for name in ("first", "transfer", "retention", "checks"):
            counts = Counter()
            for row in relays:
                counts.update(row["arms"][mode][name])
            totals[name] = counts
        # Existing probe rounds accuracy to 3 decimals. At n=150 the original
        # integer counts are unique (maximum reconstruction error 0.075).
        splits = {}
        for split in ("seen", "unseen"):
            scores = [row["arms"][mode][split] for row in bindings]
            correct = sum(round(s["acc"] * 150) for s in scores)
            abstain = sum(round(s["abstain"] * 150) for s in scores)
            total = 150 * len(scores)
            splits[split] = dict(total=total, correct=correct, abstain=abstain,
                                 wrong=total - correct - abstain)
        summary[mode] = dict(binding=splits, feature_relay=totals)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", action="store_true", help="Also run three R5 control tasks in shadow mode")
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--discovery", action="store_true",
                        help="Compare incremental evaluation with and without discovery")
    compare.add_argument("--control", action="store_true",
                         help="Compare discovery with and without learned operation control")
    parser.add_argument("--out", "--output", type=Path)
    args = parser.parse_args()
    modes = ("incremental", "discovery") if args.discovery else MODES
    if args.control:
        modes = ("discovery", "control")
    if args.out is None:
        name = "discovery" if args.discovery else "evaluation"
        args.out = Path(f"results/structured_text/pointer_{'control' if args.control else name}_transfer.json")
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(level, noise) for noise in NOISE for level in "abcd"]
        bindings = list(pool.map(partial(binding, modes=modes), jobs))
        relays = list(pool.map(partial(feature_relay, modes=modes), SEEDS))
        report = dict(summary=summarize(bindings, relays), binding=bindings,
                      binding_seeds=dict(train=1, noise=778, seen=3, unseen=4),
                      feature_relay=relays, relay_count_per_seed=COUNT)
        if args.discovery or args.control:
            report["evaluation"] = "incremental"
            report["discovery_config"] = asdict(DiscoveryConfig())
            report["composition"] = [composition(seed) for seed in SEEDS]
        if args.control:
            config = InternalControlConfig()
            report["control_config"] = asdict(config)
            report["composition_control"] = [composition(seed, control=config) for seed in SEEDS]
        if args.stage:
            tasks = ("flappy", "pendulum", "cartpole_lag2")
            jobs = [(task, mode) for task in tasks for mode in modes]
            stages = list(pool.map(stage_recall, jobs))
            for task in tasks:
                if len({row["trajectory"] for row in stages if row["task"] == task}) != 1:
                    raise RuntimeError(f"Unpaired stage trajectories for {task}")
            report["stage_recall_shadow"] = stages
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
