"""Review a checkpoint in time order without rerunning the environment."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from core.arch import ExperienceTree
from core.arch.passage_detail import apply_trial


def growth_review(tree):
    """Only score future uses of the retained leader, including losses."""
    tree.learn_details()
    rows = [dict(index=i, episode=p.episode, actual=p.tail_net, live=p.expected_tail, **p.growth)
            for i, p in enumerate(tree.passages)
            if p.growth and p.tail_end in ("terminal", "horizon")]
    stats = {k: sum(r[k] for r in tree.growth) for k in ("screened", "born", "promoted", "retired", "retried")}
    rules = [rule for route in tree.growth for rule in route["rules"]]
    stats.update(active=len(rules), kept=sum(r["kept"] for r in rules),
                 removed=stats["born"] - len(rules), uses=len(rows),
                 gate_pass=sum(r["gate_pass"] for r in rows),
                 inherited_uses=sum(r["inherited"] for r in rows))
    if rows:
        stats["mae"] = {k: mean(abs(r[k] - r["actual"]) for r in rows)
                        for k in ("live", "single", "prediction", "gated")}
    return dict(current_routes=stats, rows=rows)


def trial_review(tree):
    """Compare each frozen split to its own frozen mean and the live prior."""
    tree.learn_details()
    scores = {}
    checks = []
    routes = defaultdict(list)
    assigned = defaultdict(list)
    for p in tree.passages:
        if p.tail_end in ("terminal", "horizon"):
            routes[p.schema, p.source, p.target].append(p)
            if p.trial:
                assigned[p.trial["trial"]].append(p)
    # Hold out the next three distinct episodes after selection. A one-sided
    # series can improve the mean without ever testing the partition.
    for idx, t in enumerate(tree.trials):
        if len(t["votes"]) != 3:
            continue
        for kind in ("single", "pair"):
            if not t[kind] or not all(v["gains"][kind] > 0 for v in t["votes"]):
                continue
            seen = {p.trial[kind] for p in assigned[idx]}
            route = routes[t["schema"], t["source"], t["target"]]
            start = bisect_right(route, t["votes"][-1]["episode"], key=lambda p: p.episode)
            follow = []
            episodes = set()
            for j in range(start, len(route)):
                p = route[j]
                episodes.add(p.episode)
                if len(episodes) > 3:
                    break
                follow.append(dict(episode=p.episode, actual=p.tail_net, live=p.expected_tail,
                                   prediction=apply_trial(tree, p, t)[kind]))
            checks.append(dict(trial=idx, kind=kind, both_sides=len(seen) == 2, follow=follow))
    for kind in ("single", "pair"):
        rows = [p for p in tree.passages if p.trial and kind in p.trial
                and p.tail_end in ("terminal", "horizon")]
        votes = [v["gains"][kind] for t in tree.trials if t[kind] for v in t["votes"]]
        completed = [t for t in tree.trials if t[kind] and len(t["votes"]) == 3]
        if rows:
            scores[kind] = dict(
                n=len(rows), live_mae=mean(abs(p.expected_tail - p.tail_net) for p in rows),
                parent_mae=mean(abs(p.trial["parent"] - p.tail_net) for p in rows),
                split_mae=mean(abs(p.trial[kind] - p.tail_net) for p in rows),
                votes=len(votes), mean_gain=mean(votes) if votes else None,
                completed=len(completed),
                positive=sum(sum(v["gains"][kind] for v in t["votes"]) > 0 for t in completed),
                consistent=sum(all(v["gains"][kind] > 0 for v in t["votes"]) for t in completed))
    return dict(scores=scores, checks=checks, trials=tree.trials)


def detail_review(tree):
    """Chronological predictions only. Unsupported proposals keep the prior."""
    tree.learn_details()
    rows = []
    for i, p in enumerate(tree.passages):
        if p.expected_tail is None or p.tail_end not in ("terminal", "horizon"):
            continue
        row = dict(index=i, episode=p.episode, source=p.source, target=p.target,
                   actual=p.tail_net, prior=p.expected_tail, support=p.detail["support"])
        for kind in ("single", "pair"):
            proposal = p.detail[kind]
            row[kind] = proposal["prediction"] if proposal else p.expected_tail
            row[kind + "_feature"] = proposal["feature"] if proposal else None
        rows.append(row)

    def metrics(group):
        scores = {}
        for kind in ("prior", "single", "pair"):
            errors = [r[kind] - r["actual"] for r in group]
            if errors:
                scores[kind] = dict(mae=sum(map(abs, errors)) / len(errors),
                                    mse=sum(e*e for e in errors) / len(errors))
        return dict(n=len(group), scores=scores)

    paired = [r for r in rows if r["single_feature"] and r["pair_feature"]]
    return dict(all=metrics(rows), paired=metrics(paired), rows=rows)


def review(tree):
    overall = defaultdict(Counter)
    conditional = defaultdict(Counter)
    hits = []
    errors = []
    for passage in tree.passages:
        if passage.target is None:
            continue
        counts = conditional[passage.schema, passage.source]
        prior = overall[passage.schema]
        expected = max(counts, key=counts.get) if counts else None
        if expected != passage.forecast or sum(counts.values()) != passage.forecast_support:
            raise ValueError("stored forecast disagrees with preceding closed passages")
        if expected is not None:
            hits.append((passage.source == "start", expected == passage.target,
                         max(prior, key=prior.get) == passage.target))
        prior[passage.target] += 1
        counts[passage.target] += 1
        if passage.expected_tail is not None and passage.tail_end in ("terminal", "horizon"):
            errors.append(abs(passage.expected_tail - passage.tail_net))

    def measure(rows):
        return dict(n=len(rows), by_source=sum(x[1] for x in rows),
                    by_schema=sum(x[2] for x in rows))

    return dict(
        all=measure(hits), after_cut=measure([row for row in hits if not row[0]]),
        initial=measure([row for row in hits if row[0]]),
        episodes=len(tree.episodes), frames=len(tree.frames), passages=len(tree.passages),
        truncated=sum(x.end == "truncated" for x in tree.passages),
        settled=sum(x.tail_end in ("terminal", "horizon") for x in tree.passages),
        forecast_tails=len(errors), tail_mae=sum(errors) / len(errors) if errors else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--details", action="store_true",
                        help="compare single and paired features on realized continuation return")
    mode.add_argument("--trials", action="store_true", help="validate fixed splits across episodes")
    mode.add_argument("--growth", action="store_true", help="review retained combinations")
    args = parser.parse_args()
    tree = ExperienceTree.load(args.checkpoint)
    report = growth_review if args.growth else trial_review if args.trials else detail_review if args.details else review
    print(json.dumps(report(tree), indent=2))
