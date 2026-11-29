"""Fit a stage hierarchy on observed text and compare guided and unguided decoding."""

import argparse
import gzip
import json
import pickle
from collections import Counter

from diagnose_rollout_context import CHECKPOINT, decode, read_slice, sample, start_episode
from eval_s3_phrase_association import ROOT, StructuralSubstrateBundle, np
from hierarchical_stage_guidance import HierarchicalStageGuidance, SequenceStageGuidance

BASE = ROOT / "results/ssm_training_check"
OUT = BASE / "hierarchical_stage_guidance"
CORPUS = ROOT.parent / "data/wiki_zhihu/corpus.txt"
WIDTH = 384


def encode(bundle, text):
    return np.fromiter((bundle.vocab.get(ch, 0) for ch in text), dtype=np.int32)


def load_episodes(bundle, guide, offset, blocks):
    ids = encode(bundle, read_slice(CORPUS, offset, blocks * WIDTH))
    return tuple(zip(*guide.training_episodes(ids.reshape(blocks, WIDTH))))


def assess_transitions(transition, events):
    """Compare future-state probabilities on independent observed actions."""
    losses, scored, total = np.zeros((2, 2)), 0, 0
    for source, action, target in events:
        total += 1
        counts = transition.state_counts[source]
        observed = transition.action_counts.get((source, action))
        if observed is None or observed.sum() < transition.min_action_support or target not in transition.roots:
            continue
        base = (counts + 1) / (counts.sum() + len(counts))
        updated = (observed + transition.prior * base) / (observed.sum() + transition.prior)
        same_root = [i for i, root in transition.roots.items() if root == transition.roots[target]]
        for i, probs in enumerate((base, updated)):
            losses[i] -= np.log([probs[same_root].sum(), probs[target]])
        scored += 1
    return {"supported": scored, "total": total,
            "base_nll_parent_and_leaf": (losses[0] / scored).tolist() if scored else None,
            "action_nll_parent_and_leaf": (losses[1] / scored).tolist() if scored else None}


def run(bundle, guide, prompt, seed, reference=None):
    ctrl, slow = start_episode(bundle, list(prompt))
    ctrl.stage_guidance = guide
    temp = bundle.temp_memory
    out, rows = [], []
    history = list(prompt)
    for i, draw in enumerate(np.random.default_rng(seed).random(100)):
        trace = {}
        acts, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=8, trace=trace)
        choice, _ = sample(acts, probs, draw)
        out.append(choice)
        row = {"symbol": bundle.itos[choice], "beam": decode(bundle, trace["beam_roots"])}
        if guide is not None:
            gains = trace.get("stage_gains", {})
            row.update(goal=trace.get("stage_goal"), n_supported=len(gains), chosen_gain=gains.get(choice))
        rows.append(row)
        committed = reference[i] if reference is not None else choice
        temp.observe(committed, source="self")
        slow = bundle.class_policy.update_slow_state(slow, committed)
        history.append(committed)
    return out, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-fit", action="store_true", help="Reuse the stage counts from a previous run")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(BASE / "v4096_scale_160m/ssm_covered_160m.pkl.gz", "rb") as stream:
        bundle.stateful_policy = pickle.load(stream)
    bundle.temp_memory.attach_stateful_policy(bundle.stateful_policy)
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    fitted_path = OUT / "stage_transitions.pkl.gz"
    if args.reuse_fit:
        with gzip.open(fitted_path, "rb") as stream:
            transition = pickle.load(stream)
        transition.pool_parent_counts()
    else:
        transition = HierarchicalStageGuidance()
    guide = SequenceStageGuidance(bundle.stage_model, transition)
    # Both fitting splits lie within the training corpus and precede development prompts.
    if not args.reuse_fit:
        train_stages, train_rows = load_episodes(bundle, guide, 150_000_000, 256)
        validation_stages, _ = load_episodes(bundle, guide, 151_000_000, 128)
        transition.fit(train_stages, validation_stages,
                       (row for episode in train_rows for row in episode),
                       len(bundle.stage_model.summarizer.centers_))
    setup = {"future_pairs": int(transition.state_counts.sum()),
             "roots": dict(Counter(transition.roots.values())),
             "leaf_to_root": transition.roots,
             "horizon": transition.horizon}
    print("FIT", json.dumps(setup), flush=True)
    with gzip.open(fitted_path, "wb") as stream:
        pickle.dump(transition, stream, protocol=pickle.HIGHEST_PROTOCOL)
    _, dev_rows = load_episodes(bundle, guide, 257_600_000, 32)
    assess = assess_transitions(transition, (row for episode in dev_rows for row in episode))
    print("DEVELOPMENT", json.dumps(assess), flush=True)
    comparison = json.loads((BASE / "rollout_64m_vs_160m/comparison.json").read_text(encoding="utf-8"))
    report = {"setup": setup, "development": assess, "cases": {}}
    for label, case in comparison.items():
        prompt = encode(bundle, read_slice(CORPUS, case["offset"], 256)).tolist()
        baseline, before = run(bundle, None, prompt, case["seed"])
        assert decode(bundle, baseline) == case["checkpoints"]["160M"]
        _, same_prefix = run(bundle, guide, prompt, case["seed"], reference=baseline)
        guided, after = run(bundle, guide, prompt, case["seed"])
        metrics = {"supported_steps": sum(row["n_supported"] > 0 for row in same_prefix),
                   "multi_child_goal_steps": sum(len((row["goal"] or {}).get("target_children", ())) > 1
                                                 for row in same_prefix),
                   "beam_changes": sum(a["beam"] != b["beam"] for a, b in zip(before, same_prefix)),
                   "beam_membership_changes": sum(set(a["beam"]) != set(b["beam"])
                                                  for a, b in zip(before, same_prefix)),
                   "draw_changes": sum(a["symbol"] != b["symbol"] for a, b in zip(before, same_prefix))}
        report["cases"][label] = dict(metrics=metrics, baseline=decode(bundle, baseline),
                                      guided=decode(bundle, guided), unguided_steps=before,
                                      same_prefix=same_prefix, guided_steps=after)
        print(label, json.dumps(metrics), flush=True)
    (OUT / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
