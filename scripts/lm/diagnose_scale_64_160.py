"""Compare 64M and 160M on the same prefixes, vocabulary and candidate ids.

Next-token loss, teacher-forced loss further ahead, and the rank of the true
symbol inside one shared candidate list are recorded separately.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL_160 = BASE / "v4096_scale_160m/ssm_covered_160m.pkl.gz"
OFFSET = 258_500_000
HORIZONS = (1, 8, 16, 32)


def logprob(model, token):
    logits = np.asarray(model._effective_readout_vec(model.state, self_mode=False) @ model.W_out_ + model.b_out_, dtype=float)
    valid = logits[1:]
    return float(logits[int(token)] - (valid.max() + np.log(np.exp(valid - valid.max()).sum())))


def reset_and_feed(model, tokens):
    model.observe  # touch
    if hasattr(model, "reset_state"):
        model.reset_state()
    else:
        model.state = model._make_zero_state()
    for token in tokens:
        model.observe(int(token), source="external")


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(MODEL_160, "rb") as stream:
        large = pickle.load(stream)
    small = bundle.stateful_policy
    ids = encode(bundle, read_slice(CORPUS, OFFSET, EVAL_CHARS))
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    for index in np.linspace(8, len(blocks) - 2, 32, dtype=int):
        block = blocks[int(index)]
        prompt = block[:128]
        future = block[128:128 + 32]
        ctrl, slow = start_episode(bundle, prompt.tolist())
        actions, _, _ = ctrl.decide_distribution(prompt[-8:].tolist(), slow, k=8)
        pool = list(dict.fromkeys(list(map(int, actions)) + [int(future[0])]))
        entry = {"block": int(index), "true": int(future[0]), "models": {}}
        for name, model in (("64M", small), ("160M", large)):
            reset_and_feed(model, prompt)
            scores = {int(symbol): logprob(model, symbol) for symbol in pool}
            ordered = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))
            ahead = []
            for step, token in enumerate(future, 1):
                ahead.append(logprob(model, token))
                model.observe(int(token), source="external")
            entry["models"][name] = {
                "next_nll": -scores[int(future[0])],
                "rank": ordered.index(int(future[0])) + 1,
                "ahead_nll": {str(horizon): float(np.mean(ahead[:horizon])) for horizon in HORIZONS},
            }
        rows.append(entry)
        print("PREFIX", int(index), flush=True)
    def mean(name, key):
        return float(np.mean([row["models"][name][key] for row in rows]))
    report = {
        "offset": OFFSET,
        "prefixes": len(rows),
        "shared_pool": "64M controller top candidates plus the true symbol",
        "next_nll": {name: mean(name, "next_nll") for name in ("64M", "160M")},
        "true_rank": {name: mean(name, "rank") for name in ("64M", "160M")},
        "ahead_nll": {name: {str(horizon): float(np.mean([row["models"][name]["ahead_nll"][str(horizon)] for row in rows]))
                             for horizon in HORIZONS} for name in ("64M", "160M")},
        "rows": rows,
    }
    path = OUT / "scale_64_160.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", json.dumps({key: report[key] for key in ("next_nll", "true_rank", "ahead_nll")}), flush=True)


if __name__ == "__main__":
    main()
