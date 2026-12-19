"""Isolate the two changes that alter the value learner's training rows."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

from probes.stage_guidance_transfer import ROOT, build_transfer_system


def run(job):
    (task, seed), edges, bootstrap, worlds = job
    system = build_transfer_system(
        task, seed, "review", stage_value_mode="validated", stage_event_horizons=(6, 16, 32, 64),
        node_include_edges=edges, value_td_truncated="bootstrap" if bootstrap else "mc")
    cfg = system.config
    rows = []
    for i in range(6):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows.extend(system.collect_round())
        system.fit(rows)
    metrics = system.evaluate(worlds, seed_base=9_300_000+seed, details=True)
    return dict(task=task, seed=seed, edges=edges, bootstrap=bootstrap,
                steps=metrics["world_steps"], net=metrics["world_net_returns"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--confirm", action="store_true",
                        help="Run the remaining archived paired worlds without selecting a variant.")
    args = parser.parse_args()
    cases = [("Flappy", 18701), ("Flappy", 22101), ("DelayedCartPole", 18701),
             ("DelayedCartPole", 21101)]
    jobs = product(cases, (False, True), (False, True), (args.worlds,))
    filename = "architecture_repair_ablation.json"
    if args.confirm:
        paired = json.loads((ROOT/"stage_trends_control_recheck.json").read_text(encoding="utf8"))
        jobs = [((r["task"], r["seed"]), True, True, len(r["worlds"])) for r in paired
                if r["worlds"] and (r["task"], r["seed"]) not in cases]
        filename = "architecture_repair_confirm.json"
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, jobs))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/filename).write_text(
        json.dumps(runs, indent=2, allow_nan=False), encoding="utf8")
    for r in runs:
        print(r["task"], r["seed"], r["edges"], r["bootstrap"], sum(r["steps"])/len(r["steps"]))
