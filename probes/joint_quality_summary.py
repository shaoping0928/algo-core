"""Summarize the paired recent/full held-out results across training seeds."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from statistics import mean, median

from probes.transition_shadow_ab import ROOT


def index(paths, arm):
    rows = {}
    for path in paths:
        for file in (ROOT / path).glob(f"*_{arm}.json"):
            r = json.loads(file.read_text(encoding="utf-8"))
            key = r["task"], r["seed"]
            if key in rows or arm != r["arm"]:
                raise ValueError(f"ambiguous run for {key}")
            rows[key] = r
    return rows


def describe(sessions, field):
    values = [v for s in sessions for v in s[field]]
    return dict(mean=mean(values), median=median(values), best=max(values),
                net=mean(s["mean_net_return"] for s in sessions),
                success=mean(s["success_rate"] for s in sessions),
                counts=dict(sum((Counter(s["counts"]) for s in sessions), Counter())))


def compare(ref, full):
    if not ref or ref.keys() != full.keys():
        raise ValueError(f"unmatched runs {ref.keys() ^ full.keys()}")
    groups = defaultdict(list)
    for task, seed in sorted(ref):
        a, b = ref[task, seed], full[task, seed]
        for key in ("test_base", "rounds", "worlds"):
            if a["protocol"][key] != b["protocol"][key]:
                raise ValueError(f"mismatched {key}")
        if a["settings"]["evaluation_cap"] != b["settings"]["evaluation_cap"]:
            raise ValueError("mismatched caps")
        if a["train"][0]["digest"] != b["train"][0]["digest"]:
            raise ValueError(f"different first training round: {task} {seed}")
        if a["train"][-1]["frames"] != b["train"][-1]["frames"]:
            raise ValueError("different training budgets")
        field = "world_steps" if task in ("Flappy", "DelayedCartPole") else "world_net_returns"
        sessions = [a["evaluation"], b["evaluation"], b["stress"]]
        if any(s is None or len(s[field]) != a["protocol"]["worlds"] for s in sessions):
            raise ValueError("expected complete held-out and stress-test runs")
        groups[task].append((seed, field, sessions, b))
    result = {}
    for task, items in groups.items():
        _, field, _, sample = items[0]
        grants = Counter()
        seed_rows = []
        differences = []
        for seed, _, sessions, b in items:
            approvals = [name for name, r in b["reviews"].items() if r["approved"]]
            grants.update(approvals)
            current, joint, forced = [s[field] for s in sessions]
            differences.extend(y-x for x, y in zip(current, joint, strict=True))
            seed_rows.append(dict(seed=seed, reference=mean(current), joint=mean(joint), forced=mean(forced),
                                  delta=mean(joint)-mean(current), approved=approvals,
                                  training=b["train"][-1], counts=b["evaluation"]["counts"]))
        results = [describe([s[i] for _, _, s, _ in items], field) for i in range(3)]
        result[task] = dict(field=field, cap=sample["settings"]["evaluation_cap"],
                            worlds=len(differences), delta=mean(differences),
                            wins=sum(d > 0 for d in differences), ties=differences.count(0),
                            losses=sum(d < 0 for d in differences), grants=dict(grants),
                            recent=results[0], full=results[1], trial=results[2], seeds=seed_rows)
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--recent", nargs="+", default=["joint_quality_r6", "joint_quality_extra_r6"])
    p.add_argument("--full", nargs="+", default=["joint_quality_connected_r6"])
    p.add_argument("--out", default="joint_quality_summary.json")
    args = p.parse_args()
    report = compare(index(args.recent, "recent"), index(args.full, "full"))
    (ROOT / args.out).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for name, row in report.items():
        print(name, row["worlds"], *(round(row[k]["mean"], 3) for k in ("recent", "full", "trial")),
              row["wins"], row["ties"], row["losses"])
