"""Replay the old donor and trajectories on the current property learner.

Run after property_budget_audit, property_gate_audit and property_edge_audit.
Keep those reference reports unchanged. This compares metrics, never requiring
the upgraded predictor to reproduce the old predictions or the trial counts.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from probes.property_budget_audit import replay
from probes.property_edge_audit import archive, tied_slots
from probes.property_transfer_audit import ROOT, START, STOP, TOL


def load(root, name):
    return json.loads((root / f"property_{name}.json").read_text(encoding="utf8"))


def jobs(root, prior):
    folders = {(r["task"], r["seed"]): root / (
        "new_transfer_facts" if r["cohort"] == "initial" else "property_fresh")
        for r in prior["rows"]}
    snapshot = prior["source"]["snapshot"]
    for group in ("budget_point", "budget_other"):
        reference = load(root, group)
        if reference["source"]["snapshot"] != snapshot:
            raise ValueError(f"different donor in {group}")
        for row in reference["rows"]:
            task, seed = row["task"], row["seed"]
            before = {k: v["transfer"] for k, v in row["totals"].items()
                      if k in ("late", "later", "all")}
            yield (task, seed, folders[task, seed], snapshot, ("transfer",), row["facts"]), False, before
    for row in load(root, "gate")["rows"]:
        if row["background"] == "known_child":
            # The old stress report only measured steps 97–256 and did not
            # record trials. Do not fill missing reference costs with zeros.
            task, seed, counts = row["task"], row["seed"], row["counts"]
            before = dict(late=dict(n=counts["n"], exact=counts["regular"],
                                    squared=counts["regular_err"]))
            yield (task, seed, folders[task, seed], snapshot, ("transfer",), STOP), True, before


def run(job):
    args, known, before = job
    current = replay(args, known_child=known)
    after = {k: current["totals"][k]["transfer"] for k in before}
    if any(after[k]["n"] != old["n"] for k, old in before.items()):
        raise ValueError("incompatible reference length")
    return dict(task=current["task"], seed=current["seed"],
                background="known_child" if known else "recorded", before=before, after=after,
                first=current["first_property"].get("transfer"), peak=current["peak"]["transfer"],
                cost=current["totals"]["all"]["transfer"])


def summarize(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["task"] + "/" + row["background"], {})
        for phase in row["before"]:
            paired = group.setdefault(phase, dict(before=Counter(), after=Counter(), seeds=Counter()))
            for key in ("before", "after"):
                paired[key].update(row[key][phase])
            delta = row["after"][phase]["exact"] - row["before"][phase]["exact"]
            paired["seeds"]["more" if delta > 0 else "less" if delta < 0 else "equal"] += 1
    for group in groups.values():
        for stats in group.values():
            for key in ("before", "after"):
                counts = stats[key]
                counts["mse"] = counts["squared"]/counts["n"]
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    prior = load(args.root, "transfer_final")
    if prior["late"] != [START, STOP] or prior["tolerance"] != TOL:
        parser.error("incompatible evaluation window or tolerance")
    edges = load(args.root, "edges")
    current = dict(regular=tied_slots(False), reserve_one=tied_slots(True),
                   archived={kind: archive(kind) for kind in edges["archived"]})
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, jobs(args.root, prior)))
    summary = summarize(rows)
    for name, group in summary.items():
        late = group["late"]
        print(name, late["before"]["exact"], "->", late["after"]["exact"],
              "of", late["after"]["n"], dict(late["seeds"]))
    for version in (edges, current):
        print("stress", version["regular"]["mse_193_608"],
              {k: v["recovered"] for k, v in version["archived"].items()})
    data = dict(source=prior["source"], late=prior["late"], tolerance=TOL,
                summary=summary, rows=rows, edges=dict(before=edges, after=current))
    (args.root/"property_upgrade.json").write_text(
        json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
