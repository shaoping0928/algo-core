"""Measure local additions against the full controller on one replay.

The controller observes the same prefix that the class policy has seen, and
both lists use 16 candidates. A local-only symbol is extra only when the
controller's own list missed the true successor.
"""

import json

from diagnose_candidate_drop import class_scores, fuse
from diagnose_repeat_support import local_keys
from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
OFFSET = 259_300_000
COUNT = 65_536
BUDGET = 16


def run_length(ids, end):
    symbol = int(ids[end])
    length, cursor = 1, end
    while cursor > 0 and int(ids[cursor - 1]) == symbol:
        length += 1
        cursor -= 1
    return length


def advance(bundle, slow, history, action):
    bundle.temp_memory.observe(int(action), source="external")
    slow = bundle.class_policy.update_slow_state(slow, int(action))
    history.append(int(action))
    return slow


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    ids = encode(bundle, read_slice(CORPUS, OFFSET, COUNT))
    ctrl, slow = start_episode(bundle, ids[:8].tolist())
    history = ids[:8].tolist()
    weight, gamma = float(ctrl.local_weight), float(ctrl.semantic_gamma)
    policy = bundle.class_policy
    leave = {"n": 0, "fusion": 0, "local": 0, "controller16": 0, "controller8": 0,
             "local_only_true": 0, "controller_already": 0, "still_missing": 0}
    joint = []
    for index in range(8, len(ids) - 1):
        true = int(ids[index])
        previous = int(ids[index - 1])
        repeated = run_length(ids, index - 1)
        if repeated >= 2 and true != previous and true > 0 and previous > 0:
            ctx = history[-8:]
            _, scores = class_scores(policy, ctx, slow, gamma)
            _, fused = fuse(policy, ctx, scores, weight)
            fusion = {symbol for symbol, _ in sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:BUDGET]}
            local = {int(symbol) for symbol, probability in zip(*policy.local_index.propose_cached(local_keys(policy, ctx), BUDGET))
                     if int(symbol) > 0 and float(probability) > 0.0}
            actions, _, _ = ctrl.decide_distribution(ctx, slow, k=BUDGET)
            actions = list(map(int, actions))
            leave["n"] += 1
            leave["fusion"] += int(true in fusion)
            leave["local"] += int(true in local)
            leave["controller16"] += int(true in actions)
            leave["controller8"] += int(true in actions[:8])
            if true in local and true not in fusion:
                leave["local_only_true"] += 1
                if true in actions:
                    leave["controller_already"] += 1
                else:
                    leave["still_missing"] += 1
            if true in actions and true in fusion:
                probability = None
                # The returned list is ranked; use its position only as coverage.
                joint.append(1)
        slow = advance(bundle, slow, history, true)
        if index % 10000 == 0:
            print("POS", index, leave["n"], flush=True)
    report = {"offset": OFFSET, "chars": len(ids), "budget": BUDGET, "leave": leave,
              "joint_coverage": len(joint)}
    path = OUT / "controller_addition.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
