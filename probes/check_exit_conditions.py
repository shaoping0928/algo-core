"""Replay conditional transitions on identity-encoded, fixed-round learning traces."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from core.arch import Signal, StageBridge, Transition
from core.arch.concepts import ConceptGraph


def fitted_concepts(memory, stop):
    for batch in memory.get("concept_rounds", []):
        if batch["stop"] == stop and batch["graph"]["roots"]:
            return ConceptGraph.restore(batch["graph"])
    return None


def advance_fit(bridge, memory, previous, stop, *, batch=500, window=2000, rewards=False):
    # A retained rule can come from a round with no settlement to audit.
    start = previous + batch if bridge.rule_memory or bridge.partition_memory else stop
    for end in range(start, stop + 1, batch):
        bridge.fit([Transition(
            np.asarray(f["before"]), f["action"], np.asarray(f["after"]),
            Signal(f["reward"], f["pain"], f["done"]) if rewards else Signal(done=f["done"]),
            f["episode"], f["step"])
            for f in memory["frames"][max(0, end-window):end]], concepts=fitted_concepts(memory, end))


def check(memory, batch=500, window=2000, *, rule_memory=False, partition_memory=False):
    frames = memory["frames"]
    bridge = StageBridge(rule_memory=rule_memory, partition_memory=partition_memory)
    fit_stop = 0
    results = []
    for p in memory["passages"]:
        s = p.get("settlement")
        if not s or not s.get("pre_exit"):
            continue
        index = p["stop"] - 1
        stop = index // batch * batch
        if stop != fit_stop:
            advance_fit(bridge, memory, fit_stop, stop, batch=batch, window=window)
            fit_stop = stop
        # Rebuild the projection and boundary definition without reward labels.
        assert bridge.cut_schema() == s["schema"]
        rule = bridge.exit_conditions[s["source"], s["target"]]
        assert (rule.column, rule.threshold, rule.above, rule.magnitude) == (
            s["factor"], s["threshold"], s["above"], s["magnitude"])
        key = bridge._route(s["source"], s["target"], rule.column, rule.above,
                            rule.magnitude, rule.threshold, True, rule)
        assert s.get("expression") == key.expression
        x = bridge._condition_inputs(np.array([frames[index]["before"]]))
        before = x[0, rule.column]
        value = float(abs(before) if rule.magnitude else before)
        held = bool(rule.match(x)[0])
        origin = index - frames[index]["step"]
        witness = origin + s["witness_step"]
        observed = origin + s["observed_step"] if s["observed_step"] is not None else None
        if s["reason"] == "commit":
            assert held and observed is not None and witness <= observed < index, (index, s)
        results.append(dict(frame=index, witness=witness, observed=observed, factor=rule.column,
                            terms=rule.terms, value=value, threshold=rule.threshold, above=rule.above,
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
        trace_file = path.with_name("trace.json")
        config = json.loads(trace_file.read_bytes())["rounds"][0] if trace_file.is_file() else {}
        rows = check(json.loads(path.read_bytes()), rule_memory="rule_memory" in config,
                     partition_memory="partition_memory" in config)
        path.with_name("exit_audit.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        print(path.parent.name, Counter(r["reason"] for r in rows))
