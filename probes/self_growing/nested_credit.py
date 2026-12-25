"""Compare nested operator credit with same-forecast substitution effects.

The donor definitions are constructed. The recipient learns its own bindings.
Only a formal P(x0, x1) call is scored. C(x0) = abs(-x0) changes negative
inputs, but squaring its output cancels its effect. Zeroing C also removes
the input signal, so it measures a different intervention from bypassing C.
"""
import argparse
from dataclasses import replace
import json

import numpy as np

from core.self_growing import SelfGrowingControlAgent
from core.self_growing.operators import ExprNode, lift_expression


def _call(name, *args):
    return ExprNode("call", name, args)


def _arm(seed, steps, squared):
    src = SelfGrowingControlAgent(2, (0, 1), stream="donor")
    dst = SelfGrowingControlAgent(2, (0, 1), stream="recipient")
    donor = src.risk_engine
    x, z = ExprNode("var", "x0"), ExprNode("var", "x1")
    inner = _call("C", x)
    definitions = {
        "C": _call("abs", _call("neg", x)),
        "P": _call("add", _call("sq", inner) if squared else inner, z),
    }
    for name, body in definitions.items():
        origin = donor.kernel.ledger.record(0, "lift", "lift_operator", target=name, is_growth_origin=True)
        op = lift_expression(body, name, origin.ref)
        donor.store.op_pool.register_shadow(op)
        donor.store.op_pool.promote(name)
    if dst.import_lifted_operators(src.export_lifted_operators()) != 2:
        raise RuntimeError("Failed to import the nested operator pair")

    runtime = dst.risk_engine
    ledger = runtime.kernel.ledger
    pool = runtime.store.op_pool
    operators = pool.operators
    child, parent = operators.values()
    expected = _call(parent.op_id, x, z)
    child_stats = ledger.growth_stats[child.origin_ref]
    errors = dict.fromkeys(("baseline", "original", "bypass", "zero"), 0.0)
    matched = triggered = changed = zero_changed = 0
    example = None
    for obs in np.random.default_rng(seed).normal(size=(steps, 2)):
        receipt = runtime.predict(obs)
        bound = runtime.store.bound_exprs.get(receipt.chosen_expr_id)
        predictions = None
        if (bound is not None and bound.expr == expected
                and child.op_id in pool.direct_ids(parent.body)):
            # Freeze both alternatives against the same receipt and calibration.
            predictions = {"baseline": receipt.baseline_pred, "original": receipt.formal_pred}
            for key, body in (("bypass", ExprNode("param", 0)), ("zero", ExprNode("const", 0.0))):
                alternate = {**operators, child.op_id: replace(child, body=body)}
                value = bound.expr.eval_dict(receipt.node_map, atomic_ops=runtime.atomics, lifted_ops=alternate)
                predictions[key] = float(bound.scale * value + bound.bias)
        before = child_stats.royalty_earned
        actual = float((obs[0] ** 2 if squared else abs(obs[0])) + obs[1])
        runtime.settle(receipt, actual)
        if predictions is None:
            continue
        matched += 1
        triggered += int(obs[0] < 0)
        changed += int(abs(predictions["original"] - predictions["bypass"]) > 1e-10)
        zero_changed += int(abs(predictions["original"] - predictions["zero"]) > 1e-10)
        for key, prediction in predictions.items():
            errors[key] += abs(prediction - actual)
        if example is None and obs[0] < 0:
            example = dict(fact_index=receipt.fact_index, obs=obs.tolist(), actual=actual,
                           child_royalty=child_stats.royalty_earned - before, **predictions)
    return {
        "seed": seed, "steps": steps, "matched_uses": matched,
        "parent_live_uses": parent.live_uses, "child_live_uses": child.live_uses,
        "parent_royalty": ledger.growth_stats[parent.origin_ref].royalty_earned,
        "child_credit_events": child_stats.credit_events, "child_royalty": child_stats.royalty_earned,
        "triggered_inputs": triggered, "changed_outputs": changed, "zero_changed_outputs": zero_changed,
        "mae": {key: total / matched if matched else None for key, total in errors.items()},
        "negative_example": example,
    }


def run(seed=17, steps=300) -> dict:
    return {"squared": _arm(seed, steps, True), "direct": _arm(seed, steps, False)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=300)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
