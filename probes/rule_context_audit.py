"""Fit a threshold on two completed factual windows, then freeze it on the next two.

One independent record per candidate and coordinate. Trial windows overlap, so
these are descriptive comparisons, not independent samples of policy return.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import numpy as np

from core.arch.world_rules import _numeric
from probes.rule_retention_audit import make_system


def collect(task, seed):
    system = make_system(task, seed, 4, 384, review=True, affine=True)
    bank = system.world.rule_bank
    settle = bank.settle
    facts, versions, training, attempts, episodes = [], [], [], {}, []

    def observe(y):
        facts.append((tuple(bank.learners[0].pending[0].values()), bank.baseline.copy(), y.copy()))
        versions.append(bank.control.version)
        finishing = []
        for i, learner in enumerate(bank.learners):
            for rule, _, value, _ in learner.pending[5]:
                if rule.status != "candidate":
                    continue
                key = (i, rule.rule_id, rule.version)
                if key not in attempts:
                    attempts[key] = dict(coord=i, rule=rule.rule_id, version=rule.version,
                                         born=rule.metadata["born"], term=learner.expressions[rule.rule_id],
                                         expression=rule.metadata["expression"], window=learner.window,
                                         issued=[])
                entry = attempts[key]
                entry["issued"].append(value)
                assert entry["born"] + len(entry["issued"]) == len(facts)
                if len(entry["issued"]) == 2*learner.window:
                    finishing.append((rule, entry))
        feedback = settle(y)
        for rule, entry in finishing:
            entry["status"] = rule.status
        return feedback

    for _ in range(4):
        system.begin_training_round()
        with patch.object(bank, "settle", observe):
            rows = system.collect_round()
        training.extend(rows)
        episodes.extend((int(r.episode), int(r.step)) for r in rows if "rule_feedback" in r.info)
        assert len(episodes) == len(facts) == bank.learners[0].clock
        system.fit(training)
    assert len(attempts) <= sum(r.serial for r in bank.learners)
    return list(attempts.values()), tuple(map(np.asarray, zip(*facts))), versions, episodes


def fit(x, gain):
    """Try both orientations at unique boundaries using only past observations."""
    n = len(gain)//2
    first = np.arange(2*n) < n
    order = x.argsort(axis=0, kind="stable")
    ranked = np.take_along_axis(x, order, axis=0)
    cuts = ranked[:-1] < ranked[1:]
    a = first[order]
    scored = gain[order]
    left = [np.cumsum(np.where(part, scored, 0.), axis=0)[:-1] for part in (a, ~a)]
    right = [np.cumsum(np.where(part, scored, 0.)[::-1], axis=0)[::-1][1:] for part in (a, ~a)]
    # Both sides need at least three real positions in each discovery window.
    for part in (a, ~a):
        count = part.cumsum(axis=0)[:-1]
        cuts &= (count >= 3) & (n-count >= 3)
    # Each window must benefit over both the original rule and the background.
    valid = np.stack([cuts & (u[0] > 0) & (u[1] > 0) & (v[0] < 0) & (v[1] < 0)
                      for u, v in ((left, right), (right, left))])
    if not valid.any():
        return None
    scores = np.where(valid, np.stack([sum(left), sum(right)]), -np.inf)
    side, i, j = map(int, np.unravel_index(scores.argmax(), scores.shape))
    lo, hi = ranked[i:i+2, j]
    cut = lo*.5 + hi*.5
    return dict(column=j, orientation="le" if side == 0 else "gt",
                cut=float(cut if lo <= cut < hi else lo))


def compare(entry, facts, versions, episodes):
    start, n, c = entry["born"], entry["window"], entry["coord"]
    split, end = start + 2*n, start + 4*n
    term, issued = entry.pop("term"), entry.pop("issued")
    if "status" not in entry:
        entry["status"] = "pending"
        return
    if end > len(versions) or versions[start] != versions[end-1]:
        return
    fresh = split
    while fresh < len(episodes) and episodes[fresh][0] == episodes[split-1][0]:
        fresh += 1
    cross_episode = fresh + 2*n <= len(versions) and versions[fresh+2*n-1] == versions[start]
    last = fresh + 2*n if cross_episode else end
    x, b, y = facts
    x, b, y = x[start:last], b[start:last, c], y[start:last, c]
    raw = _numeric(term, tuple(x.T), b)
    np.testing.assert_allclose(raw[:2*n], issued, rtol=1e-9, atol=1e-14)
    gain = (y-b)**2 - (y-raw)**2
    gate = fit(x[:2*n], gain[:2*n])
    entry.update(background_version=versions[start], gate=gate)
    if gate is None:
        return
    use = x[:, gate["column"]] <= gate["cut"]
    if gate["orientation"] == "gt":
        use = ~use
    gated = np.where(use, raw, b)

    def window(offset):
        sl = slice(offset, offset+n)
        mse = [float(np.mean((y[sl]-pred[sl])**2)) for pred in (b, raw, gated)]
        return dict(tick=start+offset+1, count=n, selected=int(use[sl].sum()),
                    mse=mse, vs_base=mse[0]-mse[2], vs_rule=mse[1]-mse[2])

    entry.update(fit=[window(0), window(n)], test=[window(2*n), window(3*n)])
    if cross_episode:
        entry["new_episode"] = [window(fresh-start), window(fresh-start+n)]
    entry["witness"] = []
    for side in (True, False):
        for k in range(2*n, 4*n):
            if use[k] == side and raw[k] != b[k]:
                ep, step = episodes[start+k]
                entry["witness"].append(dict(tick=start+k+1, episode=ep, step=step,
                                             operand=float(x[k, gate["column"]]), selected=side,
                                             base=float(b[k]), rule=float(raw[k]), actual=float(y[k])))
                break


def run(job):
    task, seed = job
    attempts, facts, versions, episodes = collect(task, seed)
    for entry in attempts:
        compare(entry, facts, versions, episodes)
    return dict(task=task, seed=seed, settled=len(episodes), trials=attempts)


def summarize(rows, status):
    group = [t for row in rows for t in row["trials"] if t["status"] == status]
    fitted = [t for t in group if t.get("gate")]
    result = dict(completed=len(group), same_fit=sum("gate" in t for t in group), fitted=len(fitted))
    if not fitted:
        return result
    for key in ("vs_base", "vs_rule"):
        gains = [mean(w[key] for w in t["test"]) for t in fitted]
        result[key] = dict(positive=sum(g > 0 for g in gains), negative=sum(g < 0 for g in gains),
                           mean=mean(gains), median=median(gains))
    result["both_pooled"] = sum(all(mean(w[k] for w in t["test"]) > 0 for k in ("vs_base", "vs_rule"))
                                for t in fitted)
    result["both_windows"] = sum(all(w["vs_base"] > 0 and w["vs_rule"] > 0 for w in t["test"])
                                 for t in fitted)
    # Secondary check skips the rest of the episode at the fitting boundary.
    # It can overlap the primary test, so never pool the two sample counts.
    fresh = [t["new_episode"] for t in fitted if "new_episode" in t]
    result["new_episode"] = dict(n=len(fresh), both_windows=sum(
        all(w["vs_base"] > 0 and w["vs_rule"] > 0 for w in windows) for windows in fresh))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["DelayedCartPole", "Flappy"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[3101, 3301, 3501, 3701, 3901])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/feedback_integrity/rule_context/context_audit.json"))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, product(args.tasks, args.seeds)))
    summary = {name: {label: summarize([r for r in runs if r["task"] == name], status)
                      for label, status in (("promoted", "active"), ("rejected", "retired"))}
               for name in args.tasks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=runs, mse_order=["baseline", "rule", "gated"]),
                                   allow_nan=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
