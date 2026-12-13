"""Compare route-only and shared forecasts on one chronological observation stream."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from core.arch.passage_transfer import PassageTransfer, losses
from core.arch.stage_bridge import StageBridge
from core.arch.types import Signal, Transition


def matched(rows):
    """Resample whole episodes. Negative differences favor sharing."""
    blocks = {}
    contributed = 0
    for r in rows:
        if "observed" not in r:
            continue
        methods = r["forecast"]["methods"]
        control = r["control"] or methods["route"]
        shared = methods.get("joint", methods["pool"])
        args = r["observed"], r["duration"]
        contributed += int(shared["other"] > 0)
        block = blocks.setdefault(r["episode"], np.zeros(5))
        block += [1, *losses(control, *args), *losses(shared, *args)]
    if not blocks:
        return None
    matrix = np.stack(list(blocks.values()))
    totals = matrix.sum(axis=0)
    result = dict(n=int(totals[0]), episodes=len(matrix), used_other=contributed,
                  route=(totals[1:3] / totals[0]).tolist(), shared=(totals[3:] / totals[0]).tolist())
    if len(matrix) >= 2:
        rng = np.random.default_rng(0)
        sample = matrix[rng.integers(len(matrix), size=(2000, len(matrix)))].sum(axis=1)
        diff = (sample[:, 3:] - sample[:, 1:3]) / sample[:, :1]
        result["delta_interval"] = np.quantile(diff, [.025, .975], axis=0).T.tolist()
    return result


def compare(rows, key="forecast"):
    """Every column scores the same positions, including abstentions via fallback."""
    scores = []
    for r in rows:
        if "observed" not in r or not r[key]:
            continue
        f = r[key]
        errors = {k: losses(v, r["observed"], r["duration"]) for k, v in f["methods"].items()}
        scores.append(dict(base=errors[f["base"]], pool=errors["pool"],
                           joint=errors.get("joint", errors["pool"]),
                           selected=[errors[name][i] for i, name in enumerate(f["selected"])]))
    return dict(cuts=len(rows), closed=sum("observed" in r for r in rows), scored=len(scores),
                **{k: np.mean([s[k] for s in scores], axis=0).tolist()
                   for k in (scores[0] if scores else ())})


def audit(frames, batch=500, window=2000):
    bridge = StageBridge(shadow_transfer=True)
    frozen = PassageTransfer(online=False)
    recent, traces = [], []
    previous = None
    for offset in range(0, len(frames), batch):
        if frames[offset]["step"]:
            raise ValueError("a refit must start at an episode boundary")
        for pos, f in enumerate(frames[offset:offset + batch], offset):
            if not f["step"]:
                frozen.censor()
                previous = None
                bridge.begin_episode()
            row = Transition(np.asarray(f["before"]), f["action"], np.asarray(f["after"]),
                             Signal(done=f["done"]), f["episode"], f["step"])
            recent.append(row)
            hits = bridge.observe_step(row.obs, row.next_obs, row.signal, f["done"], action=row.action)
            if not hits and not f["done"]:
                continue
            label = hits[0] if hits else "terminal"
            source = "start"
            if previous is not None:
                duration = pos + 1 - previous["frame"]
                previous.update(observed=label, duration=duration)
                frozen.settle(label, duration)
                source = previous["boundary"]
            if not f["done"]:
                forecast = bridge.transfer.pending
                fixed = frozen.predict(source, label, row.obs, row.next_obs)
                previous = dict(frame=pos + 1, episode=row.episode, source=source,
                                control=bridge.transfer.route_control,
                                boundary=label, forecast=forecast, frozen=fixed)
                traces.append(previous)
        recent = recent[-window:]
        bridge.fit(recent)
        frozen.censor()
        if bridge.memory is not None and len(recent) >= 8:
            frozen.fit(bridge.cut_schema(), bridge.memory.segments, len(recent[0].obs),
                       incomplete={0} if recent[0].step else set())
    paired = [r for r in traces if r["forecast"] and "route" in r["forecast"]["methods"]]
    shared = [r for r in paired if r["forecast"]["methods"]["pool"]["other"]]
    selected = [r["forecast"]["selected"] for r in traces if r["forecast"] and "observed" in r]
    both = [r for r in traces if r["forecast"] and r["frozen"]]
    return dict(all=compare(traces), route_available=compare(paired), other_available=compare(shared),
                matched=matched(shared),
                matched_by_boundary={key: matched([r for r in shared if r["boundary"] == key])
                                     for key in sorted({r["boundary"] for r in shared})},
                online=compare(both), frozen=compare(both, "frozen"),
                by_boundary={key: compare([r for r in traces if r["boundary"] == key])
                             for key in sorted({r["boundary"] for r in traces})},
                selected=[Counter(names) for names in zip(*selected)], traces=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/learning_trace_feedback"))
    parser.add_argument("--out", type=Path, default=Path("results/role_audit/transfer"))
    args = parser.parse_args()
    paths = sorted(args.root.glob("*/memory.json"))
    if not paths:
        parser.error(f"no saved traces under {args.root}")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        report = audit(json.loads(path.read_text(encoding="utf8"))["frames"])
        dest = args.out / (path.parent.name + ".json")
        dest.write_text(json.dumps(report, indent=2), encoding="utf8")
        print(path.parent.name, report["all"], report["other_available"])
