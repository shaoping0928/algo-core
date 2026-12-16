"""Hidden relation with nuisance features. Score unseen queries with frozen rules."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from core.arch import RuleFeatureConfig
from core.arch.rule_features import RuleFeatures
from core.arch.stage_forecast import distances


def run(seed, *, noise=False, children=16, permute=False):
    rng = np.random.default_rng(seed)
    selector = RuleFeatures(RuleFeatureConfig(children=children), neighbors=3, radius=1., minimum=2)
    key = ("policy", 8, "synthetic")
    names = [f"x{i}" for i in range(5)]
    order = np.random.default_rng(seed + 101).permutation(5) if permute else np.arange(5)
    trace = []
    for ep in range(36):
        # The first 32 entries are the only visible sources for each query.
        x = rng.normal(size=(48, 5))
        x[:, 0] = x[:, 1] + .12 * x[:, 0]
        x[:, 2] = rng.choice([-1., 1.], size=len(x), p=[.2, .8])
        y = (x[:, 0] - x[:, 1]) * x[:, 2] > 0
        if noise:
            y = rng.random(len(x)) > .5
        x = x[:, order]
        if ep == 24:
            selector.scores.clear()
            selector.selections.clear()
        for t in range(32, len(x)):
            d = distances(x[:32], x[t])
            ids = np.argsort(d)[:3]
            ids = ids[d[ids] <= 1.]
            rate = float(y[ids].mean()) if len(ids) else .5
            trial = selector.issue(
                key, (ep, t), names, np.vstack((x[:32], x[t])),
                list(range(32)), y[:32].tolist(), tuple(range(32)),
                {False: .5, True: .5}, {True: rate, False: 1-rate})
            selector.settle(trial, bool(y[t]))
        selector.close(commit=ep < 24)
        bank = selector.banks[key]
        choice = bank.keys.names[bank.chosen] if bank.chosen is not None else None
        if not trace or trace[-1][1:] != (choice, bank.confirmed):
            trace.append((ep+1, choice, bank.confirmed))
    return dict(seed=seed, noise=noise, children=children, permute=permute, order=order.tolist(),
                trace=trace, frozen=selector.scores[key[:2]],
                promoted=[name for _, _, name in selector.promotions])


if __name__ == "__main__":
    groups = ((False, 0, False), (False, 16, False), (True, 16, False),
              (False, 16, True), (False, 20, True))
    rows = [run(seed, noise=noise, children=children, permute=permute)
            for noise, children, permute in groups for seed in range(10)]
    out = Path("results/stage_recall/feature_transfer.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for noise, children, permute in groups:
        scores = Counter()
        for r in rows:
            if (r["noise"], r["children"], r["permute"]) == (noise, children, permute):
                scores.update(r["frozen"])
        print(noise, children, permute, scores)
