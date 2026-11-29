"""Compare paired rollouts after the stage and candidate forecasting gates pass."""

import gzip
import json
import pickle
from collections import Counter

from diagnose_rollout_context import decode, sample, start_episode
from eval_multiscale_stage_16m import BASE, CHECKPOINT, CORPUS, DEVELOPMENT, StructuralSubstrateBundle, encode, np, read_slice
from multiscale_stage_model import StageGoalScorer, stage_descriptors

OUT = BASE / "multiscale_stage_16m"
GEN = 96


class TextStageAdapter:
    """Use the same symbol projection and causal windows as training."""

    def __init__(self, embeddings, encoder, goal_scorer, memory):
        self.embeddings = embeddings
        self.encoder = encoder
        self.goal_scorer = goal_scorer
        self.memory = memory

    def score(self, history, actions):
        if len(history) < 32:
            return {}, None
        ids = np.asarray(history[-32:], dtype=np.int64)
        _, _, desc = stage_descriptors(self.embeddings[ids][None, :, :])
        state = int(self.encoder.encode(desc)[0, 0])
        return self.goal_scorer.score(state, actions, self.memory._steps)


def run(bundle, prompt, stage, fit, draws, *, guided, replay=None):
    ctrl, slow = start_episode(bundle, list(prompt))
    memory = bundle.temp_memory
    adapter = TextStageAdapter(bundle.stage_model.feature_map.embeddings_, stage["encoder"],
                               StageGoalScorer(*fit), memory)
    ctrl.stage_guidance = adapter if guided else None
    history, steps, produced = list(prompt), [], []
    for i, draw in enumerate(draws):
        trace = {}
        actions, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=8, trace=trace)
        chosen, _ = sample(actions, probs, draw)
        produced.append(chosen)
        # Baseline sees the same stage readout for measuring attainment, without score feedback.
        goal = trace.get("stage_goal") if guided else adapter.score(history, (0,))[1]
        steps.append({"beam": trace["beam_roots"], "chosen": chosen, "goal": goal})
        committed = int(replay[i]) if replay is not None else chosen
        history.append(committed)
        memory.observe(committed, source="self")
        slow = bundle.class_policy.update_slow_state(slow, committed)
    return produced, steps


def quality(produced, steps, parent):
    triples = list(zip(produced, produced[1:], produced[2:]))
    hit = evaluated = 0
    for i, entry in enumerate(steps[:-32]):
        goal = entry["goal"]
        if goal is not None:
            evaluated += 1
            hit += any(row["goal"] is not None and parent[row["goal"]["source"]] == goal["target_parent"]
                       for row in steps[i + 1:i + 33])
    goal_ids = [x["goal"]["target_parent"] for x in steps if x["goal"] is not None]
    return {"rep3": 1 - len(set(triples)) / len(triples), "attainment": hit / max(evaluated, 1),
            "goal_counts": dict(Counter(goal_ids))}


def summarize(cases):
    prompts = tuple(dict.fromkeys(case["offset"] for case in cases))
    result = {"pairs": len(cases), "steps": len(cases) * GEN}
    for metric in ("rep3", "attainment"):
        before = np.array([case["baseline_metrics"][metric] for case in cases])
        after = np.array([case["guided_metrics"][metric] for case in cases])
        difference = np.array([
            (after - before)[[case["offset"] == prompt for case in cases]].mean()
            for prompt in prompts
        ])
        draws = np.random.default_rng(602).integers(len(prompts), size=(5000, len(prompts)))
        result[metric] = {
            "base": float(before.mean()), "guided": float(after.mean()),
            "delta_ci95": np.quantile(difference[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    for key in ("same_prefix_beam_changes", "same_prefix_draw_changes"):
        result[key] = sum(case[key] for case in cases)
    return result


def main():
    action = json.loads((OUT / "action_report.json").read_text(encoding="utf-8"))
    if not action["action_gate"]:
        raise SystemExit("Action prediction gate did not pass")
    with gzip.open(OUT / "stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    with gzip.open(OUT / "action_model.pkl.gz", "rb") as stream:
        fit = pickle.load(stream)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    cases = []
    for offset in DEVELOPMENT:
        raw = read_slice(CORPUS, offset + 32_768, 160_000)
        for start in (0, 40_000, 80_000, 120_000):
            text = raw[start:start + 256 + GEN]
            prompt = encode(bundle, text[:256]).tolist()
            for seed in (118, 752):
                draws = np.random.default_rng(seed).random(GEN)
                baseline, b = run(bundle, prompt, stage, fit, draws, guided=False)
                _, same = run(bundle, prompt, stage, fit, draws, guided=True, replay=baseline)
                guided, g = run(bundle, prompt, stage, fit, draws, guided=True)
                entry = {
                    "offset": offset + 32_768 + start, "seed": seed,
                    "prompt": text[:256], "reference": text[256:],
                    "baseline": decode(bundle, baseline), "guided": decode(bundle, guided),
                    "baseline_metrics": quality(baseline, b, stage["parent"]),
                    "guided_metrics": quality(guided, g, stage["parent"]),
                    "same_prefix_beam_changes": sum(set(a["beam"]) != set(z["beam"]) for a, z in zip(b, same)),
                    "same_prefix_draw_changes": sum(a["chosen"] != z["chosen"] for a, z in zip(b, same)),
                }
                cases.append(entry)
                print("ROLLOUT", json.dumps({k: v for k, v in entry.items()
                                            if k not in ("prompt", "reference", "baseline", "guided")}), flush=True)
    (OUT / "rollouts.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "rollout_summary.json").write_text(json.dumps(summarize(cases), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
