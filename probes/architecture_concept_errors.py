"""Trace rejected concept slates on recorded actions without changing a policy."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from core.arch import ConceptGraph, ExperienceTree, Signal, State
from core.arch.concepts import _propose
from core.arch.reference import RidgeWorldModel
from core.arch.types import StateTransition, advance_action_history


class TraceWorld(RidgeWorldModel):
    def _fit_weights_only(self, rows):
        self.passes.append([r.index for r in rows])
        super()._fit_weights_only(rows)


def split_residual(x, residual):
    """Best one-coordinate partition of training innovations, no event labels."""
    best = None
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j])
        z = x[order, j]
        k = np.flatnonzero(np.diff(z) > 0) + 1
        k = k[(k >= 2) & (k <= len(z) - 2)]
        if not len(k):
            continue
        sums = residual[order].cumsum(axis=0)
        left = sums[k-1] / k[:, None]
        right = (sums[-1] - sums[k-1]) / (len(z) - k[:, None])
        gain = ((left - right)**2).sum(axis=1) * k * (len(z) - k) / len(z)
        i = gain.argmax()
        if best is None or gain[i] > best["gain"]:
            best = dict(col=j, threshold=float((z[k[i]-1]+z[k[i]])/2),
                        gain=float(gain[i]), low=int(k[i]), high=int(len(z)-k[i]),
                        offsets=[left[i].tolist(), right[i].tolist()])
    return best


def report(tree):
    frames = tree.frames
    if len(frames) < 128 or len(frames[0].before) != 7:
        raise ValueError("expected a Flappy trajectory with at least 128 frames")
    x = np.array([f.before for f in frames])
    y = np.array([f.after for f in frames])
    actions = np.array([f.action for f in frames])
    episode = np.array([f.episode for f in frames])
    done = np.array([f.done for f in frames])
    history = np.zeros((len(x), 4))
    rows = []
    for i, f in enumerate(frames):
        if f.step:
            history[i] = advance_action_history(history[i-1], actions[i-1], 4)
        r = StateTransition(State(x[i]), f.action, State(y[i]), Signal(f.reward, f.pain, f.done),
                            f.episode, f.step, history=history[i])
        r.index = i
        rows.append(r)
    cut = 3 * len(rows) // 4
    train = np.flatnonzero(~done[:cut])
    test = np.arange(cut, len(rows))
    discover, valid = np.split(train, [3 * len(train) // 4])

    def fit(idx, robust, graph=None, patches=False):
        model = TraceWorld(x.shape[1], sorted(set(actions[train])), history_dim=4,
                           robust_mad=8. if robust else 0., drop_terminal=True,
                           transition_patches=patches)
        model.passes = []
        model.concepts = graph
        model.fit([rows[i] for i in idx])
        return model

    # Match the production proposal and its chronological split exactly.
    base = fit(discover, True)
    design = base._features(x[discover], actions[discover], history[discover])
    residual = y[discover] - design @ base._solve_ridge(design, y[discover])
    graph = ConceptGraph()
    roots = _propose(graph, x[discover], actions[discover], residual, 0)
    graph = ConceptGraph.restore(graph.snapshot(roots))
    innovations = y[discover] - base.predict_batch(x[discover], actions[discover], history[discover])
    split = split_residual(x[discover], innovations)
    if split is None:
        raise ValueError("no supported split in the discovery window")
    threshold = ConceptGraph()
    threshold.roots = [threshold.add("lt", threshold.add("input", value=split["col"]),
                                     threshold.add("const", value=split["threshold"]))]

    # Environment-specific *reporting only*, never used for fitting.
    labels = {"shift": y[:, 2] > x[:, 2], "cross": (x[:, 2] > 0) & (y[:, 2] <= 0),
              "cut": np.array([f.cut is not None for f in frames]) & ~done,
              "terminal": done}
    labels["ordinary"] = ~np.logical_or.reduce(list(labels.values()))
    labels["all"] = np.ones(len(x), dtype=bool)

    def measure(idx, pred):
        squared = (pred - y[idx]) ** 2
        return {key: dict(n=int(m.sum()), total=float(squared[m].sum()),
                          mse=float(squared[m].mean()) if m.any() else None,
                          channels=squared[m].sum(axis=0).tolist())
                for key, mask in labels.items() for m in [mask[idx]]}

    def rollout(model, horizon, correction=None):
        idx = test[test + horizon <= len(x)]
        idx = idx[episode[idx] == episode[idx + horizon - 1]]
        states = x[idx].copy()
        for step in range(horizon):
            current = idx + step
            pred = model.predict_batch(states, actions[current], history[current])
            if correction:
                side = (states[:, correction["col"]] >= correction["threshold"]).astype(int)
                pred += np.array(correction["offsets"])[side]
            states = pred
        return measure(idx + horizon - 1, states), states

    def counts(ids):
        return {k: int(mask[ids].sum()) for k, mask in labels.items()}

    # Separate diagnostic: fit on all available training innovations up to
    # the outer split. Never promote based on the outer evaluation.
    full = fit(train, True)
    delta = y[train] - full.predict_batch(x[train], actions[train], history[train])
    refit = split_residual(x[train], delta)
    # Two rows on either side do not guarantee two exceptional events.
    if refit and refit["gain"] < 1e-10:
        refit = None
    result = dict(split=split, refit=refit, slate=graph.snapshot(roots), models={}, examples=[],
                  discovery=counts(discover), validation=counts(valid), test=counts(test),
                  shift_indices=np.flatnonzero(labels["shift"]).tolist())
    if refit:
        trigger = x[:, refit["col"]] < refit["threshold"]
        if refit["high"] < refit["low"]:
            trigger = ~trigger
        result["rare_side"] = dict(train=counts(train[trigger[train]]),
                                   test=counts(test[trigger[test]]),
                                   false_indices=test[(trigger & ~labels["shift"])[test]].tolist())
    # Audit the identifiability of position and elapsed time before/after
    # a change of reference. This readout is never passed to the model.
    clock = np.column_stack((x[:, 6], np.ones(len(x))))
    relation = np.linalg.lstsq(clock[train], x[train, 2], rcond=None)[0]
    deviation = abs(x[:, 2] - clock @ relation)
    result["position_clock"] = dict(coefficients=relation.tolist(),
                                    max_train_error=float(deviation[train].max()),
                                    outside_train_error=int((deviation[test] > deviation[train].max()+1e-6).sum()))
    swapped = test[labels["shift"][test]]
    if len(swapped):
        # Post-hoc identity check only, using the observed vertical displacement.
        result["slot_transfer_max_error"] = float(np.max(abs(
            y[swapped, 3] - (x[swapped, 5] + x[swapped, 0] - y[swapped, 0]))))
    for name, robust, candidate in (("base", True, None), ("forced", True, graph),
                                    ("plain", False, None), ("plain_forced", False, graph),
                                    ("threshold", True, threshold), ("offset", True, None),
                                    ("refit", True, None), ("patches", True, None)):
        fitted = fit(discover, robust, candidate, name == "patches")
        validation = fitted.predict_batch(x[valid], actions[valid], history[valid])
        if name == "offset" and split:
            side = (x[valid, split["col"]] >= split["threshold"]).astype(int)
            validation += np.array(split["offsets"])[side]
        model = fit(train, robust, candidate, name == "patches")
        if model.patches is not None:
            bank = model.patches
            values = bank.graph.evaluate(x[test], actions[test])
            result["patches"] = dict(graph=bank.graph.snapshot(bank.graph.roots),
                                     rules=[dict(**asdict(r), hits=counts(test[values[r.guard]]))
                                            for r in bank.rules])
        correction = {"offset": split, "refit": refit}.get(name)
        metrics, pred = rollout(model, 1, correction)
        result["models"][name] = dict(validation=measure(valid, validation) if name != "refit" else None,
                                      passes=[counts(ids) for ids in model.passes],
                                      one=metrics, four=rollout(model, 4, correction)[0],
                                      eight=rollout(model, 8, correction)[0])
        if name == "base":
            worst = np.argsort(-np.linalg.norm(pred - y[test], axis=1))[:3]
            for i in test[worst]:
                f = frames[i]
                result["examples"].append(dict(index=int(i), episode=f.episode, step=f.step,
                                               cut=f.cut, before=f.before, after=f.after))
        for row in result["examples"]:
            row[name] = pred[row["index"] - cut].tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trees", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = {path.name: report(ExperienceTree.load(path)) for path in args.trees}
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf8")
