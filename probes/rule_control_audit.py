"""Verify control permission separately from learning a transition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import pickle
from statistics import mean

from core.arch.property_library import PropertyLibrary
from probes.rule_retention_audit import FACTORIES, make_system


def run(job):
    name, seed, pairs, worlds, specialize, share, properties, snapshot = job
    system = make_system(name, seed, 4, 384, review=True, affine=True, specialize=specialize,
                         share=share, properties=properties)
    bank = system.world.rule_bank
    if snapshot is not None:
        bank.import_properties(PropertyLibrary.restore(snapshot))
    training = []
    for _ in range(4):
        system.begin_training_round()
        training.extend(system.collect_round())
        system.fit(training)
    initial = pickle.dumps((bank.learners, bank.properties))
    base = 200_000_000 + seed * 1000
    test_base = base + 4*pairs

    def evaluate():
        return system.evaluate(worlds, test_base, details=True)["world_net_returns"]

    assert not bank.control.allowed()
    before = evaluate()
    review = system.review_world_rule_control(seed_base=base, pairs_per_window=pairs)
    assert bank.control.allowed() == review["approved"]
    after = evaluate()
    if initial != pickle.dumps((bank.learners, bank.properties)):
        raise AssertionError("validation changed factual evidence")
    if not review["approved"] and before != after:
        raise AssertionError("unapproved rules changed frozen evaluation")
    recalls = [s["recall"] for r in training
               for s in r.info.get("rule_feedback", {}).get("selected", {}).values()
               if "recall" in s]
    return dict(task=name, seed=seed, test_base=test_base, before=before, after=after,
                specialize=specialize, share=share, properties=properties,
                property_uses=sum("property" in s for r in training
                                  for s in r.info.get("rule_feedback", {}).get("selected", {}).values()),
                shared_uses=sum("source_target" in origin for origin in recalls),
                tree_uses=sum("source_frame" in origin for origin in recalls),
                specialized_steps=sum(any("specialization" in s for s in
                                          r.info.get("rule_feedback", {}).get("selected", {}).values())
                                      for r in training),
                net_change=mean(after) - mean(before), review=review,
                selected_steps=sum(bool(r.info.get("rule_feedback", {}).get("selected")) for r in training))


def summarize(group):
    return dict(models=len(group), reviewed=sum(bool(r["review"]["windows"]) for r in group),
                approved=sum(r["review"]["approved"] for r in group),
                property_uses=sum(r["property_uses"] for r in group),
                shared_uses=sum(r["shared_uses"] for r in group),
                tree_uses=sum(r["tree_uses"] for r in group),
                selected_steps=sum(r["selected_steps"] for r in group),
                review_episodes=sum(len(r["review"]["ledger"]) for r in group),
                held_out_delta=mean(r["net_change"] for r in group),
                by_seed=[r["net_change"] for r in group])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--specialize", action="store_true")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--properties", action="store_true")
    parser.add_argument("--property-library", type=Path,
                        help="JSON snapshot or property_transfer_audit report (implies --properties)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[5101, 5301, 5501, 5701, 5901])
    parser.add_argument("--out", type=Path, default=Path("results/feedback_integrity/rule_control_audit.json"))
    args = parser.parse_args()
    snapshot = None
    if args.property_library is not None:
        report = json.loads(args.property_library.read_text(encoding="utf8"))
        snapshot = report["source"]["snapshot"] if "source" in report else report
        args.properties = True
    jobs = [(name, seed, args.pairs, args.worlds, args.specialize, args.share,
             args.properties, snapshot)
            for name, seed in product(FACTORIES, args.seeds)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    summary = {task: summarize([r for r in rows if r["task"] == task]) for task in FACTORIES}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(rows=rows, summary=summary), allow_nan=False, indent=2),
                        encoding="utf-8")
    print(json.dumps(summary, indent=2))
