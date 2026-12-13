"""Predict displacement along the real stream, independently of utility.

Each coordinate learns its own slope from the most recent change to a
later displacement. The target is conditional on the observed policy,
not the result of committing a proposed action sequence. Scores use
errors of forecasts frozen BEFORE their target was observed.
"""
from __future__ import annotations

import numpy as np


def _slope(head):
    xx = np.asarray(head["xx"])
    return np.divide(head["xy"], xx, out=np.zeros_like(xx), where=xx > 0.)


def _head(table, name, width):
    if name not in table:
        table[name] = dict(count=0, xx=[0.] * width, xy=[0.] * width,
                           loss=[0.] * width, baseline=[0.] * width)
    return table[name]


def _settle(head, xx, xy, yy, forecast):
    # xx, xy and yy are the second moments of (last change, displacement).
    # One closed passage casts one vote regardless of its length.
    w = np.asarray(forecast)
    loss = np.maximum(0., yy - 2 * w * xy + w * w * xx)
    head["count"] += 1
    for key, sample in (("xx", xx), ("xy", xy), ("baseline", yy), ("loss", loss)):
        head[key] = (head[key] + sample).tolist()


def observe(memory, before, after, *, cut, done, schema, horizon):
    """Settle old forecasts first. Never issue a forecast after termination."""
    width = len(after)
    if memory.get("schema") != schema:
        memory.update(schema=schema, stages={}, pending_stages=[])
    frames = memory.setdefault("frames", {})
    pending = memory.setdefault("pending", [])
    delta = after - before
    for lag in (1 << k for k in range(horizon.bit_length())):
        name = str(lag)
        head = _head(frames, name, width)
        if len(pending) >= lag:
            anchor = pending[-lag]
            x = np.asarray(anchor["change"])
            y = after - anchor["state"]
            _settle(head, x*x, x*y, y*y, anchor["forecasts"][name])

    # A passage stores sufficient statistics of all its frame anchors.
    # They share the slopes frozen when the passage opened. At a boundary
    # revisit each applicable ancestor, not only the last decision.
    stages = memory["stages"]
    groups = memory.setdefault("pending_stages", [])
    if cut or done:
        for depth, group in enumerate(reversed(groups), 1):
            name = str(depth)
            if name not in group["forecasts"]:
                continue
            z, x, zz, xx, xz = np.asarray(group["sums"]) / group["n"]
            y2 = np.maximum(0., after*after - 2*after*z + zz)
            _settle(stages[name], xx, after*x - xz, y2, group["forecasts"][name])
        del groups[:-3]
    if done:
        censor(memory)
        return
    pending.append(dict(state=after.tolist(), change=delta.tolist(),
                        forecasts={k: _slope(h).tolist() for k, h in frames.items()}))
    del pending[:-horizon]
    if cut or not groups:
        forecasts = {k: _slope(_head(stages, k, width)).tolist() for k in ("1", "2", "4")}
        groups.append(dict(n=0, sums=np.zeros((5, width)).tolist(), forecasts=forecasts))
    group = groups[-1]
    group["n"] += 1
    group["sums"] = (np.asarray(group["sums"]) +
                     [after, delta, after*after, delta*delta, delta*after]).tolist()


def censor(memory):
    """A collection cutoff supplies no future state label."""
    memory.pop("pending", None)
    memory.pop("pending_stages", None)


def validated(memory, schema):
    """Return only directions that beat predicting no further movement."""
    sources = [("frame", memory.get("frames", {}))]
    if schema == memory.get("schema"):
        sources.append(("stage", memory.get("stages", {})))
    for level, heads in sources:
        for lag, head in heads.items():
            n = head["count"]
            if n < 2:
                continue
            baseline = np.asarray(head["baseline"])
            gain = np.divide(baseline - head["loss"], baseline,
                             out=np.zeros_like(baseline), where=baseline > 0.)
            confidence = np.maximum(0., gain) * n / (n + 1.)
            if confidence.any():
                yield level, int(lag), _slope(head), confidence
