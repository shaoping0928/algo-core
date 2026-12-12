"""Bounded, prequential feature search on observed stage crossings."""
from __future__ import annotations

import numpy as np

from .passage_detail import _features, _split


PROBES = 24
KEEP = 4
OPS = ("distance", "product", "sum", "difference", "min", "max")


def _combine(op, a, b):
    if op == "distance":
        return np.abs(a - b)
    if op == "product":
        return a * b
    if op == "sum":
        return a + b
    if op == "difference":
        return a - b
    if op == "min":
        return np.minimum(a, b)
    if op == "max":
        return np.maximum(a, b)
    raise ValueError(op)


def _predict(rule, x):
    a, b = ((x[..., rule["cols"]] - rule["mean"]) / rule["scale"]).T
    high = _combine(rule["op"], a, b) > rule["cut"]
    return high, np.asarray(rule["values"])[high.astype(int)]


def _single(rule, x):
    if rule["single"] is None:
        return rule["parent"]
    s = rule["single"]
    return np.asarray(s["predictions"])[(x[..., s["column"]] > s["threshold"]).astype(int)]


def _spawn(tree, route, episode):
    """Rotate through channels and operators, reserving slots for each family."""
    samples = [tree.passages[i] for i in route["history"]]
    if len(samples) < 4:
        return
    x = np.stack([_features(tree, p) for p in samples])
    y = np.array([p.tail_net for p in samples])
    parent = float(y.mean())
    scale = x.std(axis=0)
    cols = np.flatnonzero(scale > 1e-10)
    if len(cols) < 2 or np.ptp(y) == 0:
        return
    # Sample without replacement for wide inputs. No marginal correlation
    # filter: a pure interaction can have two uninformative operands.
    rng = np.random.default_rng(episode)
    hints = route.get("hints", [])
    if len(cols) > 40:
        preferred = np.intersect1d(cols, [col for _, i, j in hints for col in (i, j)]).astype(int)
        rest = rng.choice(np.setdiff1d(cols, preferred), 40 - len(preferred), replace=False)
        cols = np.sort(np.r_[preferred, rest])
    center = x.mean(axis=0)
    z = (x[:, cols] - center[cols]) / scale[cols]
    a, b = np.triu_indices(len(cols), 1)
    single = _split(x, None, y, parent, str)
    active = route["rules"]
    seen = {(r["op"], *r["cols"]) for r in active}
    seen.update(tuple(item) for item in route.pop("cooldown", []))
    free = PROBES - sum(not r["kept"] for r in active)
    residual = y - parent
    left, right = z[:, a], z[:, b]
    for offset in range(len(OPS)):
        if not free:
            break
        op = OPS[(episode + offset) % len(OPS)]
        values = _combine(op, left, right)
        cuts = np.median(values, axis=0)
        masks = values > cuts
        n = masks.sum(axis=0)
        contrast = residual @ masks
        valid = np.flatnonzero((n >= 2) & (n <= len(y) - 2) & (abs(contrast) > 1e-10))
        route["screened"] += len(cuts)
        if not len(valid):
            continue
        gain = contrast[valid] ** 2 / (n[valid] * (len(y) - n[valid]))
        order = valid[np.argsort(-gain, kind="stable")]
        # Mix best historical fits with exploratory proposals.
        order = np.r_[order[:1], rng.permutation(order[1:])]
        # At most one inherited proposal per operator. It must still split
        # the new observations and earn all of its credit again.
        inherited = None
        for name, first, second in hints:
            if name == op and (op, first, second) not in seen:
                matches = valid[(cols[a[valid]] == first) & (cols[b[valid]] == second)]
                if len(matches):
                    inherited = matches[0]
                    order = np.r_[inherited, order[order != inherited]]
                    break
        quota = (free + len(OPS) - offset - 1) // (len(OPS) - offset)
        for i in order:
            pair = cols[[a[i], b[i]]]
            if (op, *pair) in seen:
                continue
            groups = [y[~masks[:, i]], y[masks[:, i]]]
            active.append(dict(op=op, cols=pair.tolist(), mean=center[pair].tolist(),
                               scale=scale[pair].tolist(), cut=float(cuts[i]), parent=parent,
                               values=[float((g.sum() + 4 * parent) / (len(g) + 4)) for g in groups],
                               single=single, born=episode, votes=0, sides=0, score=0.,
                               losses=0, kept=False, signature="", support=[0, 0],
                               side_gain=[0., 0.], side_mae=[0., 0.], inherited=bool(i == inherited)))
            if i == inherited:
                hints.remove([op, *pair.tolist()])
                route["retried"] += 1
            route["born"] += 1
            free -= 1
            quota -= 1
            if not quota:
                break


def _settle(route, x, y, live):
    survivors = []
    for rule in route["rules"]:
        high, pred = _predict(rule, x)
        error = np.abs(y - pred).mean()
        # Must beat both the best training split on a single input and
        # the evolving route prior. Each episode has one vote.
        gain = float(min(np.abs(y - base).mean() for base in
                         (live, rule["parent"], _single(rule, x))) - error)
        rule["votes"] += 1
        # Credit each visited side once per episode, even for a long run.
        improvement = np.abs(y - live) - np.abs(y - pred)
        for side in (0, 1):
            mask = high == side
            if mask.any():
                rule["support"][side] += 1
                mae = float(np.abs(y[mask] - pred[mask]).mean())
                rule["side_mae"][side] += (mae - rule["side_mae"][side]) / rule["support"][side]
                rule["side_gain"][side] = (0.75 * rule["side_gain"][side]
                                           + float(improvement[mask].mean()))
        # Equal or inverted decisions on the same observations describe
        # the same partition. Do not spend several retention slots on it.
        rule["signature"] = (rule["signature"] + "".join("1" if v else "0" for v in high))[-64:]
        rule["score"] = 0.75 * rule["score"] + gain
        rule["sides"] |= int((~high).any()) + 2 * int(high.any())
        rule["losses"] = rule["losses"] + 1 if gain <= 0 else 0
        if rule["losses"] >= 2:
            continue
        if rule["votes"] >= 3:
            if rule["score"] <= 0 or rule["sides"] != 3:
                continue
        survivors.append(rule)
    kept = []
    partitions = set()
    for r in sorted((r for r in survivors if r["votes"] >= 3), key=lambda r: -r["score"]):
        sig = r["signature"]
        key = sig if sig[0] == "0" else sig.translate(str.maketrans("01", "10"))
        if key in partitions:
            continue
        partitions.add(key)
        if not r["kept"]:
            route["promoted"] += 1
        r["kept"] = True
        kept.append(r)
        if len(kept) == KEEP:
            break
    retained = kept + [r for r in survivors if r["votes"] < 3]
    live_ids = {id(r) for r in retained}
    route["cooldown"] = [[r["op"], *r["cols"]] for r in route["rules"] if id(r) not in live_ids]
    route["rules"] = retained


def _key(p):
    return [p.schema, p.source, p.target]


def forecast_growth(tree, p):
    route = next((r for r in tree.growth if r["key"] == _key(p)), None)
    if route and route["rules"] and route["rules"][0]["kept"]:
        rule = route["rules"][0]
        x = _features(tree, p)
        high, pred = _predict(rule, x)
        side = int(high)
        n = rule["support"][side]
        credit = rule["side_gain"][side]
        # Diagnostic only. Requiring two supporting episodes lost useful
        # forecasts on held-out streams, so the leader stays unchanged.
        use = n >= 2 and credit > 0
        p.growth = dict(op=rule["op"], cols=rule["cols"], born=rule["born"],
                        side=side, support=n, credit=credit, prior_mae=rule["side_mae"][side],
                        inherited=rule["inherited"],
                        gate_pass=use, prediction=float(pred), gated=float(pred) if use else p.expected_tail,
                        single=float(_single(rule, x)))


def close_growth(tree, episode):
    schema = tree.passages[episode.first].schema
    for route in tree.growth:
        if route["key"][0] != schema and route["rules"]:
            route["forms"] = [[r["op"], *r["cols"]] for r in route["rules"] if r["kept"]]
            route["retired"] += len(route["rules"])
            route["rules"] = []
            route["hints"] = []
            route.pop("cooldown", None)
    groups = {}
    for idx in range(episode.first, episode.stop):
        p = tree.passages[idx]
        if p.end != "cut":
            continue
        if p.growth is None:
            forecast_growth(tree, p)
        if p.tail_end in ("terminal", "horizon"):
            groups.setdefault(tuple(_key(p)), []).append(idx)
    for key, indices in groups.items():
        route = next((r for r in tree.growth if r["key"] == list(key)), None)
        if route is None:
            old = next((r for r in reversed(tree.growth) if r["key"][1:] == list(key[1:])), None)
            route = dict(key=list(key), history=[], rules=[], screened=0, born=0, promoted=0,
                         retired=0, retried=0, hints=old.pop("forms", []) if old else [])
        else:
            tree.growth.remove(route)
        tree.growth.append(route)
        if route["rules"]:
            rows = [tree.passages[i] for i in indices]
            _settle(route, np.stack([_features(tree, p) for p in rows]),
                    np.array([p.tail_net for p in rows]), np.array([p.expected_tail for p in rows]))
        route["history"] = (route["history"] + indices)[-64:]
        _spawn(tree, route, episode.episode)
    del tree.growth[:-64]
