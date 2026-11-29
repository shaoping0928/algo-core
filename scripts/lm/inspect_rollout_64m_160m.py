"""Replay saved 64M and 160M outputs and trace how the controller chose each character."""

import gzip
import json
import math
import pickle
from unittest.mock import patch

from diagnose_rollout_context import CHECKPOINT, STAGES, decode, rank, record, sample, start_episode
from eval_s3_phrase_association import ROOT, StructuralSubstrateBundle, np

OUT = ROOT / "results/ssm_training_check/rollout_64m_vs_160m"
MODEL_160M = ROOT / "results/ssm_training_check/v4096_scale_160m/ssm_covered_160m.pkl.gz"


def focus(case, step, expected):
    if case == "sports":
        return step <= 5
    if case == "olive":
        return expected[step - 1] == "西" and expected[step - 1:].startswith("西班牙")
    return step <= 4


def replay(bundle, case, item, checkpoint):
    temp = bundle.temp_memory
    model = bundle.stateful_policy
    prompt = [bundle.vocab.get(c, 0) for c in item["prompt"].replace("<UNK>", "\0")]
    expected = item["checkpoints"][checkpoint]
    ctrl, slow = start_episode(bundle, prompt)
    draws = np.random.default_rng(item["seed"]).random(len(expected))
    history, output, rows = list(prompt), [], []
    for step, u in enumerate(draws, 1):
        trace = {}
        ctx = history[-8:]
        acts, probs, info = ctrl.decide_with_lookahead(ctx, slow, k=8, beam_width=5, trace=trace)
        symbol, sampling = sample(acts, probs, u)
        root = trace["root_distribution"]
        root_ids, root_probs = list(root), np.array(list(root.values()))
        root_draw, _ = sample(root_ids, root_probs, u)
        row = record(bundle, trace, acts, probs, info, symbol, sampling)
        row.update(step=step, symbol=bundle.itos[symbol], u=float(u),
                   root_rank=rank(root, symbol), final_rank=acts.index(symbol) + 1,
                   root_top=bundle.itos[root_ids[0]], final_top=bundle.itos[acts[0]],
                   root_draw=bundle.itos[root_draw], ssm_alpha=trace["ssm_alpha"],
                   selected_ranks={stage: rank(trace[stage], symbol)
                                   for stage in ("ssm", *STAGES) if stage in trace},
                   selected_scores={stage: trace[stage].get(symbol)
                                    for stage in ("ssm", *STAGES) if stage in trace})
        if focus(case, step, expected):
            row["same_prefix_ablation"] = {}
            for label, owner, setting in (
                ("no_ssm", ctrl, {"stateful_weight": 0.0}),
                ("no_context_integrator", ctrl, {"context_integrator": None}),
                ("no_cache", ctrl, {"cache_lambda": 0.0}),
                ("no_circuit", temp, {"circuit_field": None}),
            ):
                with patch.multiple(owner, **setting):
                    alt_ids, alt_probs, _ = ctrl.decide_with_lookahead(ctx, slow, k=8, beam_width=5)
                alt, alt_sampling = sample(alt_ids, alt_probs, u)
                row["same_prefix_ablation"][label] = {
                    "top": bundle.itos[alt_ids[0]], "draw": bundle.itos[alt],
                    "original_symbol_sampling_p": alt_sampling.get(symbol, 0.0),
                }
        output.append(symbol)
        rows.append(row)
        steps = model.state.steps
        temp.observe(symbol, source="self")
        assert model.state.steps == steps + 1
        slow = bundle.class_policy.update_slow_state(slow, symbol)
        history.append(symbol)
    actual = decode(bundle, output)
    assert actual == expected, (case, checkpoint, actual, expected)
    return rows, output


def summarize(rows, output):
    trigrams = list(zip(output, output[1:], output[2:]))
    return {
        "steps": len(rows),
        "repeated_trigram_fraction": 1 - len(set(trigrams)) / len(trigrams),
        "top1_changed_by_lookahead": sum(r["root_top"] != r["final_top"] for r in rows),
        "draw_changed_by_lookahead": sum(r["root_draw"] != r["symbol"] for r in rows),
        "draw_outside_final_top1": sum(r["final_rank"] != 1 for r in rows),
        "draw_outside_final_top3": sum(r["final_rank"] > 3 for r in rows),
        "mean_sampling_probability_of_draw": math.fsum(r["sample_p"] for r in rows) / len(rows),
    }


def main():
    comparison = json.loads((OUT / "comparison.json").read_text(encoding="utf-8"))
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(MODEL_160M, "rb") as stream:
        large_model = pickle.load(stream)
    models = {"64M": bundle.stateful_policy, "160M": large_model}
    report = {}
    for case, item in comparison.items():
        report[case] = {}
        for checkpoint, model in models.items():
            bundle.stateful_policy = model
            bundle.temp_memory.attach_stateful_policy(model)
            rows, output = replay(bundle, case, item, checkpoint)
            metrics = summarize(rows, output)
            report[case][checkpoint] = {"metrics": metrics, "steps": rows}
            print(case, checkpoint, json.dumps(metrics), flush=True)
    (OUT / "decision_trace.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
