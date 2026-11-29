"""Trace real generated decisions, then ablate mechanisms on the identical prefix."""

import argparse
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
import pickle
from unittest.mock import patch

from eval_s3_phrase_association import CONTINUATION, PROMPT, ROOT, StructuralSubstrateBundle, emit, np
from eval_s3_frozen_readout import read_slice

CHECKPOINT = ROOT / "checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz"
FACTORIAL = ROOT / "results/ssm_training_check/s1_factorial/t96_d90.pkl.gz"
CASES = {
    "olive_502": (259_050_000, 189, 502, FACTORIAL, "橄榄球", "球", "油"),
    "olive_806": (259_050_000, 189, 806, FACTORIAL, "橄榄球", "球", "油"),
    "sports_386": (259_320_000, 73, 386, None, "日本动画", "日", "湖"),
}
STAGES = ("fused_experts", "after_recency", "after_context", "after_ssm", "after_circuit", "root_distribution")


def decode(bundle, ids):
    return "".join(bundle.itos[int(i)] for i in ids)


def top(bundle, values, count=5):
    return [(bundle.itos[a], round(float(p), 7)) for a, p in
            sorted(values.items(), key=lambda t: (-t[1], t[0]))[:count]]


def start_episode(bundle, prompt, alpha=None):
    temp, cp = bundle.temp_memory, bundle.class_policy
    ctrl = bundle.make_controller(use_arbitrator=True, stage_tree=bundle.build_prompt_stage_tree(prompt),
                                  lookahead_depth=2, lookahead_beam=5)
    ctrl.self_stateful_beta = 0.0
    ctrl.circuit_diff_weight = 0.85
    if alpha is not None:
        ctrl.stateful_weight = alpha
    temp.reset()
    slow = np.zeros(cp.feature_map.embeddings_.shape[1])
    for a in prompt:
        temp.observe(a, source="external")
        slow = cp.update_slow_state(slow, a)
    temp.pin_root_context()
    ctrl.pin_anchor_state(slow)
    return ctrl, slow


def sample(acts, probs, u):
    weights = np.power(np.maximum(probs, 1e-12), 1 / 0.65)
    weights /= weights.sum()
    cdf = np.cumsum(weights)
    idx = min(len(acts) - 1, int(np.searchsorted(cdf / cdf[-1], u, side="right")))
    return int(acts[idx]), dict(zip(acts, map(float, weights)))


def full_ssm(model, state, self_mode):
    logits = model._effective_readout_vec(state, self_mode=self_mode) @ model.W_out_ + model.b_out_
    logits[0] = -np.inf
    p = np.exp(logits - logits.max())
    return p / p.sum()


def rank(scores, a):
    return 1 + sum(1 for v in scores.values() if v > scores[a]) if a in scores else None


def record(bundle, trace, acts, probs, info, symbol, temperature):
    model = bundle.stateful_policy
    ci = bundle.temp_memory._context_integrator
    state = model.state
    row = {
        "steps_before": state.steps, "self_mode": trace["self_mode"],
        "expert_top": {name: top(bundle, values) for name, values in trace["experts"].items()},
        "arb_weights": trace.get("arbitrator_weights"),
        "stage_top": {name: top(bundle, trace[name]) for name in STAGES},
        "ssm_top": top(bundle, trace.get("ssm", {})),
        "ssm_rejected": decode(bundle, trace.get("ssm_rejected", [])),
        "context_top": top(bundle, trace.get("context_llr", {})),
        "context_beta": trace.get("context_beta"),
        "commit": [decode(bundle, [trace["committed_continuation"][0]]), trace["committed_continuation"][1]]
                  if trace.get("committed_continuation", (0, 0))[0] else None,
        "context_slots": [
            [decode(bundle, ci.unit_atoms_.get(uid, (uid,))), float(w)]
            for uid, w in sorted(ci._slots.items(), key=lambda kv: -kv[1])[:8]
        ] if ci is not None else [],
        "beam_roots": decode(bundle, trace.get("beam_roots", [])),
        "beam": [{**entry, "token": decode(bundle, [entry["token"]]),
                  "path": decode(bundle, entry["path"]) if entry["path"] else None}
                 for entry in trace.get("lookahead", [])],
        "decision": top(bundle, dict(zip(acts, probs)), 8),
        "sample_p": temperature.get(symbol, 0.0),
        "info": {key: float(value) for key, value in info.items()},
    }
    return row


def run_counterfactuals(bundle, ctrl, history, slow, u, baseline, watch):
    """Alter one scoring component at a time, with the live history held fixed."""
    temp = bundle.temp_memory
    model = bundle.stateful_policy
    bare = model.state.copy()
    bare.s_anchor, bare.M_anchor = None, None
    variants = {
        "baseline": (ctrl, {}),
        "no_lookahead": (ctrl, {"lookahead_depth": 1}),
        "no_ssm_union": (ctrl, {"stateful_weight": 0.0}),
        "no_context_integrator": (ctrl, {"context_integrator": None}),
        "no_circuit_scoring": (temp, {"circuit_field": None}),
        "no_macro_anchor_bonus": (ctrl, {"lookahead_anchor_weight": 0.0}),
        "no_ssm_readout_anchor": (model, {"state": bare}),
        "no_wm_cache": (ctrl, {"cache_lambda": 0.0}),
        "no_wm_live_field": (ctrl, {"field_beta": 0.0}),
        "no_wm_active_bridges": (ctrl, {"active_inject_weight": 0.0, "bridge_weight": 0.0}),
    }
    if ctrl.recency_kernel is not None:
        variants["no_recency_scoring"] = (
            ctrl.recency_kernel, {"modulate_scores": lambda _hist, scores, **_kwargs: scores},
        )
    compute = ctrl._compute_expert_maps
    for idx, expert in enumerate(("base", "working_memory", "chunk_grammar", "frame")):
        def exclude(*args, _idx=idx, **kwargs):
            maps, ent, gate, info = compute(*args, **kwargs)
            maps[_idx] = {}
            return maps, ent, gate, info
        variants[f"no_{expert}_expert"] = (ctrl, {"_compute_expert_maps": exclude})
    output = {}
    for name, (obj, kw) in variants.items():
        trace = {}
        with patch.multiple(obj, **kw) if kw else nullcontext():
            acts, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=8, beam_width=5, trace=trace)
        chosen, sampled = sample(acts, probs, u)
        output[name] = {
            "sample": decode(bundle, [chosen]), "top": top(bundle, dict(zip(acts, probs)), 3),
            "watch": {
                bundle.itos[a]: {"root_rank": rank(trace["after_circuit"], a),
                                 "root_prob": trace["root_distribution"].get(a, 0.0),
                                 "final_prob": float(dict(zip(acts, probs)).get(a, 0.0)),
                                 "sampling_prob": sampled.get(a, 0.0)}
                for a in watch
            },
        }
        if name == "baseline":
            assert chosen == baseline, "Tracing or replay changed the sampled decision"
    return output


def candidate_detail(bundle, trace, watch):
    model = bundle.stateful_policy
    state = model.state
    bare = state.copy()
    bare.s_anchor, bare.M_anchor = None, None
    complete = full_ssm(model, state, trace["self_mode"])
    no_anchor = full_ssm(model, bare, trace["self_mode"])
    ci = bundle.temp_memory._context_integrator

    def context_sources(atom):
        if ci is None:
            return None
        unit = ci._cached_atom_top_unit.get(atom)
        if unit is None:
            return None
        peak = max(ci._slots.values(), default=1.0)
        cues = [(cue, weight * llr / peak) for cue, weight in ci._slots.items()
                for target, llr in ci.forward_graph_.get(cue, ()) if target == unit]
        return {
            "output_unit": decode(bundle, ci.unit_atoms_.get(unit, (unit,))),
            "support": len(cues),
            "cues": [(decode(bundle, ci.unit_atoms_.get(cue, (cue,))), float(score))
                     for cue, score in sorted(cues, key=lambda kv: -kv[1])],
        }

    return {
        bundle.itos[a]: {
            "expert_scores": {key: float(v.get(a, 0.0)) for key, v in trace["experts"].items()},
            "unscaled_scores": {key: float(trace[key].get(a, 0.0)) for key in STAGES},
            "ranks": {key: rank(trace[key], a) for key in STAGES},
            "ssm_full_prob": float(complete[a]), "ssm_full_rank": int(1 + np.count_nonzero(complete > complete[a])),
            "ssm_no_anchor_prob": float(no_anchor[a]), "ssm_top16_prob": trace.get("ssm", {}).get(a, 0.0),
            "local_reject": a in trace.get("ssm_rejected", ()),
            "context_llr": float(trace.get("context_llr", {}).get(a, 0.0)),
            "context_sources": context_sources(a),
        } for a in watch
    }


def rollout(bundle, prompt, seed, separate_memory_draw, alpha):
    ctrl, slow = start_episode(bundle, prompt, alpha)
    temp = bundle.temp_memory
    model = bundle.stateful_policy
    rng = np.random.default_rng(seed)
    draws = rng.random((CONTINUATION, 2))[:, 0] if separate_memory_draw else rng.random(CONTINUATION)
    history, generated, rows = prompt.copy(), [], []
    for step, u in enumerate(draws):
        trace = {}
        steps = model.state.steps
        acts, probs, info = ctrl.decide_with_lookahead(history[-8:], slow, k=8, beam_width=5, trace=trace)
        symbol, sampled = sample(acts, probs, u)
        record_row = record(bundle, trace, acts, probs, info, symbol, sampled)
        rows.append({"step": step + 1, "symbol": bundle.itos[symbol], "u": float(u), **record_row})
        assert steps == model.state.steps
        temp.observe(symbol, source="self")
        assert model.state.steps == steps + 1
        slow = bundle.class_policy.update_slow_state(slow, symbol)
        history.append(symbol)
        generated.append(symbol)
    return generated, rows, draws


def inspect_prefix(bundle, prompt, generated, reference, indices, draws, alt, alpha):
    ctrl, slow = start_episode(bundle, prompt, alpha)
    temp = bundle.temp_memory
    history = prompt.copy()
    pockets = []
    for i, symbol in enumerate(generated):
        if i in indices:
            trace = {}
            acts, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=8, beam_width=5, trace=trace)
            chosen, _ = sample(acts, probs, draws[i])
            assert chosen == symbol, "Fixed generated prefix failed to replay"
            watch = tuple(dict.fromkeys((symbol, alt, reference[i], acts[0], *trace["beam_roots"][:2])))
            pockets.append({
                "step": i + 1, "prefix_tail": decode(bundle, history[-35:]), "symbol": bundle.itos[symbol],
                "reference_at_same_offset": bundle.itos[reference[i]],
                "candidates": candidate_detail(bundle, trace, watch),
                "ablations": run_counterfactuals(bundle, ctrl, history, slow, draws[i], symbol, watch),
            })
        temp.observe(symbol, source="self")
        slow = bundle.class_policy.update_slow_state(slow, symbol)
        history.append(symbol)
    return pockets


def forced_branch(bundle, prompt, generated, pivot, first, draws, alpha):
    """Change one selected atom and use the same uniforms at later steps."""
    ctrl, slow = start_episode(bundle, prompt, alpha)
    temp = bundle.temp_memory
    history = prompt.copy()
    for symbol in [*generated[:pivot], first]:
        temp.observe(symbol, source="self")
        slow = bundle.class_policy.update_slow_state(slow, symbol)
        history.append(symbol)
    tail = [first]
    for u in draws[pivot + 1:pivot + 21]:
        acts, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=8, beam_width=5)
        symbol, _ = sample(acts, probs, u)
        temp.observe(symbol, source="self")
        slow = bundle.class_policy.update_slow_state(slow, symbol)
        history.append(symbol)
        tail.append(symbol)
    return tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "results/ssm_training_check/rollout_context_trace.json")
    parser.add_argument("--case", choices=tuple(CASES), action="append")
    args = parser.parse_args()
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    model0 = bundle.stateful_policy
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    results = {}
    for label in args.case or CASES:
        offset, block, seed, source, marker, pivot, alt = CASES[label]
        if source is not None:
            with gzip.open(source, "rb") as file:
                model = pickle.load(file)
        else:
            model = model0
        bundle.stateful_policy = model
        bundle.temp_memory.attach_stateful_policy(model)
        width = PROMPT + CONTINUATION
        text = read_slice(args.corpus, offset + width * block, width)
        tokens = [bundle.vocab.get(ch, 0) for ch in text]
        prompt, reference = tokens[:PROMPT], tokens[PROMPT:]
        # The two historical experiments used different root blend settings and RNG schedules.
        alpha = float(bundle.metadata.get("union_blend_alpha_dev", 0.45)) if source is None else None
        generated, rows, draws = rollout(bundle, prompt, seed, source is None, alpha)
        output = decode(bundle, generated)
        emit("OUTPUT", {"case": label, "prompt": decode(bundle, prompt),
                        "reference": decode(bundle, reference), "output": output})
        needle = [bundle.vocab[ch] for ch in marker]
        found = next((i for i in range(len(generated)) if generated[i:i + len(needle)] == needle), None)
        focus = found + marker.index(pivot) if found is not None else None
        indices = {0, 1, 2} if focus is None else set(range(max(0, focus - 2), min(len(rows), focus + 3)))
        if source is None:
            indices.update({0, 1, 2, 4, 12})
        pockets = inspect_prefix(bundle, prompt, generated, reference, indices, draws, bundle.vocab[alt], alpha)
        pivot = focus if source is not None else 0
        branch = {}
        if pivot is not None:
            original = forced_branch(bundle, prompt, generated, pivot, generated[pivot], draws, alpha)
            assert original == generated[pivot:pivot + len(original)], "Untraced baseline differs from traced output"
            alternate = bundle.vocab[alt] if source is not None else reference[pivot]
            replaced = forced_branch(bundle, prompt, generated, pivot, alternate, draws, alpha)
            branch = {"step": pivot + 1, "baseline": decode(bundle, original), "replaced": decode(bundle, replaced)}
            emit("FORCED_BRANCH", {"case": label, **branch})
        emit("FOCUS", {"case": label, "pivot_step": focus + 1 if focus is not None else None,
                       "marker": marker, "prefix": decode(bundle, generated[:focus]) if focus is not None else ""})
        results[label] = dict(checkpoint=str(source or CHECKPOINT), seed=seed, prompt=decode(bundle, prompt),
                              reference=decode(bundle, reference), output=output,
                              pivot_step=focus + 1 if focus is not None else None,
                              steps=rows, fixed_prefix=pockets, forced_branch=branch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
