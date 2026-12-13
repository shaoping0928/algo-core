"""Check settled preconditions on identity-encoded, fixed-round learning traces."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from core.arch import Signal, StageBridge, Transition


def check(memory, batch=500, window=2000):
    frames = memory["frames"]
    bridge = StageBridge()
    fit_stop = None
    results = []
    for p in memory["passages"]:
        s = p.get("settlement")
        if not s or not s.get("pre_exit"):
            continue
        index = p["stop"] - 1
        stop = index // batch * batch
        if stop != fit_stop:
            bridge.fit([Transition(
                np.asarray(f["before"]), f["action"], np.asarray(f["after"]),
                Signal(done=f["done"]), f["episode"], f["step"])
                for f in frames[max(0, stop - window):stop]])
            fit_stop = stop
        # Rebuild the projection and boundary definition without reward labels.
        assert bridge.cut_schema() == s["schema"]
        rule = bridge.exit_conditions[s["source"], s["target"]]
        assert (rule.column, rule.threshold, rule.above, rule.magnitude) == (
            s["factor"], s["threshold"], s["above"], s["magnitude"])
        before = bridge._extend_obs(np.array([frames[index]["before"]]))[0, rule.column]
        value = float(abs(before) if rule.magnitude else before)
        held = value >= rule.threshold if rule.above else value <= rule.threshold
        origin = index - frames[index]["step"]
        witness = origin + s["witness_step"]
        observed = origin + s["observed_step"] if s["observed_step"] is not None else None
        if s["reason"] == "commit":
            assert held and observed is not None and witness <= observed < index, (index, s)
        results.append(dict(frame=index, witness=witness, observed=observed, factor=rule.column,
                            value=value, threshold=rule.threshold, above=rule.above,
                            magnitude=rule.magnitude, held=held, target=s["target"],
                            actual=p["target"], reason=s["reason"]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    paths = sorted(parser.parse_args().root.glob("*/memory.json"))
    if not paths:
        parser.error("expected one memory.json per task")
    for path in paths:
        rows = check(json.loads(path.read_text(encoding="utf8")))
        path.with_name("exit_audit.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        print(path.parent.name, Counter(r["reason"] for r in rows))
