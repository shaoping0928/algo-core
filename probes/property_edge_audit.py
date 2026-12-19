"""Constructed stress tests for tied rule slots and archived DAG recovery.

The supplied fixtures deliberately make a new combination useful. These
are mechanism checks, not control scores or estimates of transfer frequency.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from core.arch import ExperienceTree, Signal, Transition
from core.arch.property_memory import _size
from core.arch.rule_sharing import _decode, _from_tree
from tests.test_world_rule_properties import observe, stream, system


def tied_slots(reserve):
    bank, graph = system("sub")
    learner, props = bank.learners[0], bank.properties
    available = learner.available_slots
    events, openings, hidden, errors = [], [], [], []

    def remaining(*, properties=False):
        n = available(properties=properties)
        if not properties:
            return n
        if learner.clock <= 96:
            return max(0, n - int(reserve))
        openings.append([learner.clock, n])
        if not n and not hidden:
            # Read-only counterfactual on already settled facts. Never issue
            # this estimate or pass it to the kernel as verification credit.
            rows = list(learner.history)
            for term, _, concept in props._shortlist(learner, rows, len(rows[-1].inputs)) or ():
                if concept is not None:
                    mse = mean((learner._evaluate(term, f) - f.actual)**2 for f in rows)
                    hidden.append(dict(step=learner.clock, term=term, fit_mse=mse))
                    break
        return n

    # Both arms keep 12 ordinary and 3 property slots. In the second arm
    # only, withhold one property slot through the initial two-window check.
    with patch.object(learner, "available_slots", remaining):
        for step, (x, action, y) in enumerate(stream("sub", 608), 1):
            if step == 97:
                graph.roots = [graph.add("mul", *(graph.add("input", value=i) for i in (1, 3)))]
                props.bind_concepts(4, graph)
            if step >= 97:
                # Cycle all eight sign/action combinations on the same inputs.
                x[1], x[3] = (-1 if step % 2 else 1), (-1 if step % 4 < 2 else 1)
                action = 2 if step % 8 < 4 else 0
                y = 2*x[0] - x[2] + .1*(action-1)*x[1]*x[3]
            observe(bank, x, action, float(y))
            if step >= 97:
                errors.append(learner.history[-1].error)
            if step % learner.interval == 0:
                events.extend(e for e in props.events if e["step"] == step and e["target"] == 0
                              and e["action"] in ("propose", "promote"))
    return dict(initial_limit=learner.property_slots-int(reserve), slots=learner.property_slots,
                openings=openings, blocked=sum(n == 0 for _, n in openings),
                hidden=hidden, events=events, mse_97_608=mean(errors),
                mse_193_608=mean(errors[96:]), final_window_mse=mean(errors[-learner.window:]))


def archive(kind):
    bank, graph = system(kind)
    tree = ExperienceTree(frame_window=2)
    for i, (x, a, y) in enumerate(stream(kind, 104)):
        feedback = observe(bank, x, a, y)
        tree.append(Transition(x[:2], a, [y, 0.], Signal(done=True), episode=i, step=0,
                               info=dict(rule_feedback=feedback)))
    learner = bank.learners[0]
    # Simulate an empty short archive by excluding no versions. The same
    # exclusive clock bound applies to both the raw index and the decoder.
    frame, record = next((i, u) for i, u in tree.recent_rule_uses(issued_before=learner.clock)
                         if u.get("property", {}).get("concept") == graph.roots[0])
    width = record["input_width"]
    term = learner.expressions[record["rule_id"]]
    recovered = list(_from_tree(tree, width, learner.clock, 32, bank.learners, set()))
    try:
        decoded = _decode(record["term"], width)
        error = None if decoded == term else "round-trip mismatch"
    except ValueError as exc:
        error = str(exc)
    return dict(frame=frame, term=term, dag_steps=_size(term, set()), tree_steps=_size(term),
                indexed_frames=tree.property_frames(graph.roots[0], concept=True),
                decode_error=error, recovered=any(s.term == term for s in recovered))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("results/feedback_integrity/rule_context/property_edges.json"))
    args = parser.parse_args()
    data = dict(protocol="constructed stress tests", seed=101,
                regular=tied_slots(False), reserve_one=tied_slots(True),
                archived={kind: archive(kind) for kind in ("gt", "mul")})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    for name in ("regular", "reserve_one"):
        r = data[name]
        print(name, r["blocked"], r["final_window_mse"], [(e["step"], e["action"]) for e in r["events"]])
    print(data["archived"])
