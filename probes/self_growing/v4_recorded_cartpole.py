"""Frozen V4 one-step prediction on three pre-existing CartPole recordings."""
import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _enc_streaming_agent
from core.self_growing.v4.rule_experience import RULE_OBSERVATIONS

ROOT = Path(__file__).resolve().parents[2] / "results"
OUTPUT = ROOT / "self_growing" / "v4_recorded_cartpole.json"
FEATURES = ("x", "x_dot", "theta", "theta_dot", "action")
SEEDS = tuple(range(5))


def load():
    arrays, meta = {}, {}
    # All three recordings start at the same state. Exclude both evaluation
    # prefixes and verify independence of the exact states, not just actions.
    for part, key, start in (("train", "discounted_seed0", 0),
                             ("validation", "seed0", 10), ("test", "seed6", 10)):
        path = ROOT / f"cartpole_trace_{key}.json"
        raw = path.read_bytes()
        rows = json.loads(raw)
        if [r["step"] for r in rows] != list(range(len(rows))):
            raise ValueError(f"nonconsecutive steps in {path}")
        a = np.asarray([[r[n] for n in FEATURES] for r in rows[start:]], dtype=float)
        if not np.isfinite(a).all() or not np.isin(a[:, -1], (0., 1.)).all():
            raise ValueError(f"invalid data in {path}")
        arrays[part] = a
        meta[part] = dict(source=path.name, sha256=sha256(raw).hexdigest(),
                          drop_prefix=start, transitions=len(a) - 1)
    for p, q in combinations(arrays, 2):
        if set(map(tuple, arrays[p][:, :-1])) & set(map(tuple, arrays[q][:, :-1])):
            raise ValueError(f"shared state in {p}, {q}")
    return {k: (a[:-1], a[1:, 3]) for k, a in arrays.items()}, meta


def scores(y, prediction):
    delta = y - prediction
    return dict(mae=float(np.abs(delta).mean()), rmse=float(np.sqrt(np.mean(delta ** 2))))


def digest(agent):
    payload = json.dumps(_enc_streaming_agent(agent), sort_keys=True, allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def fit_evaluate(splits, seed, enabled):
    model = UnifiedSelfGrowingAgent(
        FEATURES, seed=seed, enable_regulation=True,
        kernel_config=UnifiedKernelConfig(enable_rule_experience=enabled))
    # Episodes are distinct. Read only the current row while evaluating, and
    # apply the same constraint to the editor when it proposes a new program.
    model.editor.non_temporal_ports.add("y")
    reg = model.kernel.regulation
    active = Counter()
    votes = Counter()
    issuances = []
    fields = set(RULE_OBSERVATIONS)
    x, y = splits["train"]
    center, scale = x.mean(axis=0), x.std(axis=0)
    mu, sd = float(y.mean()), float(y.std())
    if sd <= 0. or np.any(scale <= 0.):
        raise ValueError("constant training coordinate")
    train_preds = []
    for i, (row, label) in enumerate(zip((x - center) / scale, (y - mu) / sd, strict=True)):
        fr = model.predict(row)
        train_preds.append(mu + sd * fr.formal_preds["y"])
        trial = fr.review
        if trial is not None:
            nid = trial.forecast.chosen_nodes["reuse"]
            nd = reg.model.graph.nodes.get(nid)
            signals = sorted(fields.intersection(nd.deps)) if nd is not None else []
            if signals:
                active.update(signals)
                if trial.vote is not None:
                    votes.update(signals)
                if len(issuances) < 3:
                    issuances.append(dict(step=i, expression=nd.display(), operation=trial.operation,
                                          signals=signals, vote=trial.vote))
        model.settle(fr, float(label))
    before = digest(model)
    result = dict(seed=seed, rule_experience=enabled, train_prequential=scores(y, train_preds),
                  regulation=dict(reg.counts), chosen_signal_references=dict(active),
                  verified_signal_references=dict(votes), examples=issuances,
                  active={nid: nd.display() for nid, nd in model.graph.active_nodes().items()},
                  training_cost=model.kernel.total_cost_spent, checkpoint_sha256=before)
    for split in ("validation", "test"):
        obs, target = splits[split]
        forecasts = [model.preview(row) for row in (obs - center) / scale]
        values = np.array([mu + sd * fr.formal_preds["y"] for fr in forecasts])
        result[split] = dict(**scores(target, values), predictions=values.tolist(),
                             chosen=dict(Counter(fr.chosen_nodes["y"] or "baseline" for fr in forecasts)))
        if digest(model) != before:
            raise RuntimeError("preview changed the checkpoint")
    return result


def main():
    splits, meta = load()
    x, y = splits["train"]
    coef = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    baselines = {part: dict(persistence=scores(t, s[:, 3]),
                            train_mean=scores(t, y.mean()),
                            ols=scores(t, np.c_[s, np.ones(len(s))] @ coef))
                 for part, (s, t) in splits.items() if part != "train"}
    print("baselines", baselines, flush=True)
    records = []
    for seed in SEEDS:
        for enabled in (False, True):
            rec = fit_evaluate(splits, seed, enabled)
            records.append(rec)
            print(seed, enabled, rec["test"]["mae"], rec["regulation"],
                  rec["chosen_signal_references"], flush=True)
    summary = {}
    for enabled in (False, True):
        arm = [r for r in records if r["rule_experience"] == enabled]
        summary["on" if enabled else "off"] = dict(
            test_mae=float(np.mean([r["test"]["mae"] for r in arm])),
            validation_mae=float(np.mean([r["validation"]["mae"] for r in arm])),
            training_cost=float(np.mean([r["training_cost"] for r in arm])),
            regulation=dict(sum((Counter(r["regulation"]) for r in arm), Counter())))
    summary["test_prediction_changes"] = [
        int(np.count_nonzero(np.abs(np.subtract(a["test"]["predictions"],
                                                b["test"]["predictions"])) > 1e-10))
        for a, b in zip(records[::2], records[1::2], strict=True)]
    data = dict(files=meta, features=FEATURES, target="theta_dot[t+1]", seeds=SEEDS,
                evaluation="frozen previews; unchanged checkpoint; disjoint current and next states",
                normalization="train only", regulation=True, enable_rule_experience=[False, True],
                limitations="Same simulator initial state. Seeds vary the model, not held-out environments. "
                            "Experience enables both recording/research and additional review inputs.",
                baselines=baselines, summary=summary, records=records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
