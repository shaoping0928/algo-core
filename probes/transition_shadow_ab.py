"""Matched runs of the event and jump diagnostics. Each policy acts only once."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from probes.stage_guidance_transfer import build_transfer_system


CASES = (("Flappy", 18701), ("Flappy", 22101), ("Flappy", 21101),
         ("DelayedCartPole", 18701), ("DelayedCartPole", 21101),
         ("RegimePointMass", 18301), ("PointMassGoal", 21501))
ROOT = Path("results/feedback_integrity/rule_context")


def run(job):
    task, seed, enabled, rounds, worlds, inquiry, scenes = job
    s = build_transfer_system(
        task, seed, "review", stage_value_mode="validated",
        stage_event_horizons=(6, 16, 32, 64), world_rule_quick_screen=True,
        event_rule_shadow=enabled or inquiry or scenes, dyadic_shadow=enabled or inquiry or scenes,
        event_inquiry_shadow=(enabled and inquiry) or scenes,
        event_scene_shadow=enabled and scenes)
    cfg = s.config
    data, training = [], []
    start = perf_counter()
    digest = sha256()
    for i in range(rounds):
        s.begin_training_round()
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows = s.collect_round()
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action,
                                tuple(r.next_obs), r.signal)).encode())
        data.extend(rows)
        s.fit(data)
        training.append(digest.hexdigest())
    trained = perf_counter()
    shadow = s.transition_shadow.report() if enabled else None
    checkpoint = json.dumps(shadow, sort_keys=True, allow_nan=False)
    frozen = sha256()
    act, step = s.policy.act, s.stage_bridge.observe_step

    def choose(state, history):
        a = act(state, history=history)
        frozen.update(repr(int(a)).encode())
        return a

    def record(obs, after, signal, done, **kwargs):
        frozen.update(repr((tuple(obs), tuple(after), signal, done)).encode())
        return step(obs, after, signal, done, **kwargs)

    with patch.object(s.policy, "act", choose), patch.object(s.stage_bridge, "observe_step", record):
        evaluation = s.evaluate(worlds, seed_base=9_300_000 + seed, details=True)
    if enabled:
        assert checkpoint == json.dumps(s.transition_shadow.report(), sort_keys=True, allow_nan=False)
    evaluation.pop("stage_events", None)
    return dict(task=task, seed=seed, enabled=enabled, training=training, frozen=frozen.hexdigest(),
                train_seconds=trained-start, eval_seconds=perf_counter()-trained,
                shadow=shadow, evaluation=evaluation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--worlds", type=int, default=24)
    switches = parser.add_mutually_exclusive_group()
    switches.add_argument("--inquiry", action="store_true",
                          help="Keep both original observers on and toggle only rule inquiry")
    switches.add_argument("--scenes", action="store_true",
                          help="Keep inquiry on and toggle only conditional discovery")
    parser.add_argument("--seed-offset", type=int, default=0,
                        help="Shift both training and frozen worlds to a disjoint block")
    parser.add_argument("--tasks", nargs="+", choices=sorted({t for t, _ in CASES}))
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="Explicit training seeds for a single named task")
    parser.add_argument("--output", type=Path, default=ROOT/"transition_shadow_ab.json")
    args = parser.parse_args()
    if min(args.jobs, args.worlds, args.rounds) <= 0:
        parser.error("jobs, worlds and rounds must be positive")
    cases = [(task, seed + args.seed_offset) for task, seed in CASES
             if not args.tasks or task in args.tasks]
    if args.seeds:
        if not args.tasks or len(args.tasks) != 1 or args.seed_offset:
            parser.error("--seeds requires exactly one task and no offset")
        cases = [(args.tasks[0], seed) for seed in dict.fromkeys(args.seeds)]
    runs = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = [pool.submit(run, (t, s, enabled, args.rounds, args.worlds, args.inquiry, args.scenes))
                   for t, s in cases for enabled in (True, False)]
        for f in as_completed(pending):
            row = f.result()
            key = (row["task"], row["seed"], row["enabled"])
            runs[key] = row
            print(key, row["evaluation"]["mean_steps"], flush=True)
    comparisons = []
    for task, seed in cases:
        old, new = [runs[task, seed, enabled] for enabled in (False, True)]
        comparisons.append(dict(task=task, seed=seed,
                                training=old["training"] == new["training"],
                                frozen=old["frozen"] == new["frozen"],
                                same_returns=old["evaluation"]["world_net_returns"]
                                == new["evaluation"]["world_net_returns"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(inquiry=args.inquiry, scenes=args.scenes, comparisons=comparisons,
                                           runs=[runs[k] for k in sorted(runs)]),
                                      indent=2, allow_nan=False), encoding="utf-8")
    if not all(r["training"] and r["frozen"] and r["same_returns"] for r in comparisons):
        raise RuntimeError("A shadow changed a factual trajectory")


if __name__ == "__main__":
    main()
