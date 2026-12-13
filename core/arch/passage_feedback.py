"""Delayed continuation residuals on an observed chain. No planner score writes."""
from __future__ import annotations

import json


def _links(tree, index):
    """At most four adjacent transitions. Each older link has half the mass."""
    target = tree.passages[index]
    child = None
    for depth in range(min(index + 1, 4)):
        i = index - depth
        p = tree.passages[i]
        if (p.episode != target.episode or p.schema != target.schema or p.end != "cut"
                or (child and (p.stop != child.first or p.target != child.source))):
            break
        child = p
        yield i, p, .5 ** depth


def _action(tree, p):
    s = p.settlement
    c = s and s.get("contrast")
    if (not c or not c.get("resolved_at_hit") or c["status"] != "matched"
            or not s["applied"] or s["reason"] != "commit" or s["target"] != p.target
            or not c["alternatives"] or c["action"] in c["alternatives"]):
        return None
    first = p.first + c["step"] - tree.frames[p.first].step
    stop = first + len(c["controls"])
    if (first < p.first or stop > p.stop or first >= stop
            or c["controls"][0] != c["action"] or c["elapsed"] != len(c["controls"])
            or not 1 <= (c.get("supported_onset") or 0) <= c["elapsed"]
            or tree.frames[stop - 1].step != s["observed_step"]
            or [f.action for f in tree.frames[first:stop]] != c["controls"]):
        return None
    return first


def _key(p, target, depth, frame):
    # Different distances predict different outcomes. Never pool unrelated
    # thresholds or projected coordinates just because they share an index.
    key = [p.schema, p.source, p.target, depth, target.source, target.target]
    if frame is not None:
        s = p.settlement
        key.extend([s["factor"], s["above"], s["magnitude"], s["threshold"],
                    s["projection"], s["contrast"]["action"]])
        if s.get("expression"):
            key.append(s["expression"])
    return json.dumps(key, separators=(",", ":"), allow_nan=False)


def _completed(stat, episode):
    """Count one vote per earlier episode, even for overlapping windows."""
    if not stat:
        return 0, 0.
    n, mean = stat["episodes"], stat["mean"]
    if stat["last"] < episode:
        n += 1
        mean += (stat["pending"] - mean) / n
    return n, mean


def _observe_episode(table, key, episode, outcome):
    stat = table.get(key)
    if not stat or stat["last"] != episode:
        n, mean = _completed(stat, episode)
        stat = table[key] = dict(episodes=n, mean=mean, last=episode, pending=0., samples=0)
    stat["samples"] += 1
    stat["pending"] += (outcome - stat["pending"]) / stat["samples"]


def forecast_feedback(tree, index):
    """Freeze the correction before the first continuation reward arrives."""
    p = tree.passages[index]
    if p.expected_tail is None:
        return
    links = list(_links(tree, index))
    total = sum(w for _, _, w in links)
    p.feedback = []
    for i, parent, weight in links:
        frame = _action(tree, parent)
        key = _key(parent, p, index - i, frame)
        stat = tree.continuation_credit.get(key)
        # The current unconditioned route is already in expected_tail.
        # Mix conditional outcomes once, using this chain's weights. Missing
        # and weakly supported mass stays on the frozen base estimate.
        n, mean = _completed(tree.conditional_tails.get(key), p.episode)
        calibrated = 0.
        if n and (i != index or frame is not None):
            calibrated = weight / total * n / (n + 2) * (mean - p.expected_tail)
        p.feedback.append(dict(passage=i, frame=frame, weight=weight / total,
                               prior=stat["mean"] if stat else 0.,
                               episodes=n, calibrated=calibrated,
                               support=stat["count"] if stat else 0))


def settle_feedback(tree, index, p):
    """Consume one matured target once, sharing its error across the chain."""
    if not p.feedback or p.tail_end not in ("terminal", "horizon"):
        return
    residual = p.tail_net - p.expected_tail
    for link in p.feedback:
        i = link["passage"]
        parent = tree.passages[i]
        key = _key(parent, p, index - i, link["frame"])
        _observe_episode(tree.conditional_tails, key, p.episode, p.tail_net)
        stat = tree.continuation_credit.setdefault(key, dict(count=0, mean=0.))
        share = residual * link["weight"]
        link["share"] = share
        stat["count"] += 1
        stat["mean"] += (share - stat["mean"]) / stat["count"]
