"""Reconstruct context cue provenance and ablate correlated evidence on fixed prefixes."""

import argparse
from contextlib import ExitStack, contextmanager
import gzip
import json
from pathlib import Path
import pickle
from unittest.mock import patch

from diagnose_rollout_context import CASES, CHECKPOINT, decode, rank, sample, start_episode, top
from eval_s3_frozen_readout import read_slice
from eval_s3_phrase_association import CONTINUATION, PROMPT, ROOT, StructuralSubstrateBundle, emit

OUT = ROOT / "results/ssm_training_check"


def origin_recorder(temp, ci, events):
    original = ci.observe_units

    def observe(units, *, source="external", replaced_atoms=()):
        ci_start = ci._step
        end = temp._steps
        original(units, source=source, replaced_atoms=replaced_atoms)
        for i, cue in enumerate(units, 1):
            tick = ci_start + i
            if ci._slot_age.get(cue) == tick:
                atoms = ci.unit_atoms_.get(cue, (cue,))
                events[tick] = (cue, end - len(atoms), end, temp._last_source)
    return observe


def live_origins(ci, events):
    origins = {}
    for cue, tick in ci._slot_age.items():
        if cue in ci._slots and tick in events:
            observed_cue, start, end, source = events[tick]
            assert observed_cue == cue
            origins[cue] = (start, end, source)
    return origins


def grouped_edges(ci, origins, *, adjoining, only_target=None):
    """Retain the strongest edge per observed region, separately for each target."""
    groups = {}
    for cue, weight in ci._slots.items():
        if cue not in origins:
            continue
        start, end, source = origins[cue]
        for unit, edge in ci.forward_graph_.get(cue, ()):
            if only_target is not None and unit != only_target:
                continue
            groups.setdefault((unit, source), []).append((start, end, cue, weight * edge))

    removed = {}
    for (unit, _), supporters in groups.items():
        right = -1
        winner = None
        for item in sorted(supporters):
            start, end, cue, score = item
            if winner is None or start >= right + int(adjoining):
                right, winner = end, item
                continue
            right = max(right, end)
            if score > winner[3]:
                loser, winner = winner[2], item
            else:
                loser = cue
            removed.setdefault(loser, set()).add(unit)
    if not removed:
        return ci.forward_graph_, 0
    graph = dict(ci.forward_graph_)
    for cue, targets in removed.items():
        graph[cue] = [(unit, edge) for unit, edge in graph[cue] if unit not in targets]
    return graph, sum(map(len, removed.values()))


@contextmanager
def scoring_route(ctrl, *, skip_root=False, skip_branch=False, skip_beam_bonus=False,
                  frontier_atom=None, frontier_in=True, beam_width=5):
    """Disable one CI use while holding the observation and live slots fixed."""
    ci = ctrl.context_integrator
    original = ctrl.decide_distribution
    llr = ci.contextual_atom_llr
    in_distribution = False

    def distribution(*args, **kwargs):
        nonlocal in_distribution
        previous = in_distribution
        in_distribution = True
        try:
            branch = kwargs.get("recent_history") is not None
            if (skip_root and not branch) or (skip_branch and branch):
                with patch.object(ctrl, "context_integrator", None):
                    acts, probs, info = original(*args, **kwargs)
            else:
                acts, probs, info = original(*args, **kwargs)
            # Exchange only frontier membership, not root scores or candidate identities.
            if not branch and frontier_atom in acts and len(acts) > beam_width:
                idx = acts.index(frontier_atom)
                if (idx < beam_width) != frontier_in:
                    swap = beam_width - 1 if frontier_in else beam_width
                    acts, probs = list(acts), probs.copy()
                    acts[idx], acts[swap] = acts[swap], acts[idx]
                    probs[idx], probs[swap] = probs[swap], probs[idx]
            return acts, probs, info
        finally:
            in_distribution = previous

    def field():
        return {} if skip_beam_bonus and not in_distribution else llr()

    with ExitStack() as stack:
        stack.enter_context(patch.object(ctrl, "decide_distribution", distribution))
        stack.enter_context(patch.object(ci, "contextual_atom_llr", field))
        yield


def evidence(bundle, ci, atom, origins, history):
    llr = ci.contextual_atom_llr().get(atom, 0.0)
    unit = ci._cached_atom_top_unit.get(atom)
    if unit is None:
        return {"score": float(llr), "unit": None, "edges": []}
    peak = max(ci._slots.values())
    edges = []
    for cue, weight in ci._slots.items():
        for target, edge in ci.forward_graph_.get(cue, ()):
            if target != unit:
                continue
            row = {
                "cue": decode(bundle, ci.unit_atoms_.get(cue, (cue,))),
                "slot_weight": float(weight), "weighted_edge": float(edge * weight / peak),
            }
            if cue in origins:
                a, b, source = origins[cue]
                row.update(start=a + 1, end=b, source=source,
                           observed=decode(bundle, history[a:b]),
                           excerpt=decode(bundle, history[max(0, a - 5):b + 5]))
            edges.append(row)
    return {"score": float(llr), "unit": decode(bundle, ci.unit_atoms_.get(unit, (unit,))),
            "edges": sorted(edges, key=lambda r: -r["weighted_edge"])}


def local_and_working_memory(bundle, ctrl, history, slow, watch):
    cp, temp = ctrl.class_policy, bundle.temp_memory
    ctx = history[-8:]
    suffix = ctx[-cp.local_ctx_len:]
    keys = [(-1, suffix[-1])]
    keys.extend((10 + order, *suffix[-order:]) for order in range(2, len(suffix) + 1))
    cand, prob = cp.local_index.propose_cached(keys, k=64)
    local = dict(zip(map(int, cand), map(float, prob)))
    cache = temp.episodic_cache_probs(ctx)
    field = temp.effective_field(root_blend=0.45)
    peak = max(float(field.max()), 1e-8)
    orig_apply = temp.apply_to_candidates
    before_active = {}

    def cache_and_field(*args, **kwargs):
        ids, weights = orig_apply(*args, **kwargs)
        before_active.update(zip(map(int, ids), map(float, weights)))
        return ids, weights

    kwargs = dict(k=8, recent_history=temp.recent_history)
    with patch.object(temp, "apply_to_candidates", cache_and_field):
        maps, _, _, _ = ctrl._compute_expert_maps(ctx, slow, **kwargs)
    with patch.object(ctrl, "active_inject_weight", 0.0):
        no_inject, _, _, _ = ctrl._compute_expert_maps(ctx, slow, **kwargs)
    with patch.object(ctrl, "bridge_weight", 0.0):
        no_bridge, _, _, _ = ctrl._compute_expert_maps(ctx, slow, **kwargs)
    return {
        bundle.itos[a]: {
            "local_suffix_prob": local.get(a, 0.0), "local_pair_lift": ctrl._local_pair_prob_and_lift(suffix[-1], a)[1],
            "episodic_cache": float(cache.get(a, 0.0)), "normalized_field": float(field[a]) / peak,
            "base_prob": float(maps[0].get(a, 0.0)), "wm_after_cache_and_field": before_active.get(a, 0.0),
            "wm_active_add": float(maps[1].get(a, 0.0) - no_inject[1].get(a, 0.0)),
            "wm_bridge_add": float(maps[1].get(a, 0.0) - no_bridge[1].get(a, 0.0)),
        } for a in watch
    }


def inspect(bundle, ctrl, history, slow, u, symbol, watch, events):
    ci = ctrl.context_integrator
    origins = live_origins(ci, events)
    baseline_graph = ci.forward_graph_
    ci.contextual_atom_llr()
    selected_unit = ci._cached_atom_top_unit.get(symbol, -1)
    overlap, n_overlap = grouped_edges(ci, origins, adjoining=False)
    adjoining, n_adjoining = grouped_edges(ci, origins, adjoining=True)
    selected_grouped, n_selected_grouped = grouped_edges(
        ci, origins, adjoining=True, only_target=selected_unit,
    )
    # A conservative provenance ablation: keep any cue with a recorded external write.
    external = {cue for cue, _, _, source in events.values() if source == "external"}
    self_only = {cue for cue, (_, _, source) in origins.items() if source == "self" and cue not in external}
    external_graph = dict(baseline_graph)
    n_self = sum(len(external_graph.pop(cue, ())) for cue in self_only)
    selected_external = dict(baseline_graph)
    n_selected_self = 0
    for cue in self_only:
        edges = baseline_graph.get(cue, ())
        remaining = [(target, score) for target, score in edges if target != selected_unit]
        if len(remaining) != len(edges):
            selected_external[cue] = remaining
            n_selected_self += len(edges) - len(remaining)
    routes = {
        "baseline": (baseline_graph, 0, {}),
        "collapse_overlapping_spans": (overlap, n_overlap, {}),
        "collapse_adjoining_spans": (adjoining, n_adjoining, {}),
        "collapse_adjoining_selected_unit": (selected_grouped, n_selected_grouped, {}),
        "no_self_only_cues": (external_graph, n_self, {}),
        "no_self_only_edges_to_selected_unit": (selected_external, n_selected_self, {}),
        "no_ci_root_fusion": (baseline_graph, 0, {"skip_root": True}),
        "no_ci_branch_fusion": (baseline_graph, 0, {"skip_branch": True}),
        "no_ci_beam_bonus": (baseline_graph, 0, {"skip_beam_bonus": True}),
        "no_ci_total": (baseline_graph, 0, {"skip_root": True, "skip_branch": True, "skip_beam_bonus": True}),
        "no_ci_root_fusion_force_frontier": (baseline_graph, 0, {"skip_root": True, "frontier_atom": symbol}),
        "baseline_force_outside_frontier": (baseline_graph, 0, {"frontier_atom": symbol, "frontier_in": False}),
    }
    output = {}
    try:
        for name, (graph, removed, flags) in routes.items():
            trace = {}
            with patch.object(ci, "forward_graph_", graph):
                ci._dirty = True
                # Save exact association provenance before any fusion or branch call.
                clues = {bundle.itos[a]: evidence(bundle, ci, a, origins, history) for a in watch}
                with scoring_route(ctrl, **flags):
                    acts, probs, info = ctrl.decide_with_lookahead(
                        history[-8:], slow, k=8, depth=2, beam_width=5, trace=trace,
                    )
                selected, p_temp = sample(acts, probs, u)
            if name == "baseline":
                assert selected == symbol, (selected, symbol)
            final = dict(zip(acts, probs))
            paths = {entry["token"]: entry for entry in trace.get("lookahead", ())}
            output[name] = {
                "removed_edges": removed, "sample": bundle.itos[selected],
                "top": top(bundle, final, count=5),
                "beam_roots": decode(bundle, trace.get("beam_roots", ())),
                "context_beta": trace.get("context_beta"), "content_gate": float(info["content_gate"]),
                "candidates": {
                    bundle.itos[a]: {
                        "context_evidence": clues[bundle.itos[a]], "root_rank": rank(trace["after_circuit"], a),
                        "root_prob": float(trace["root_distribution"].get(a, 0.0)),
                        "beam_prob": float(final.get(a, 0.0)), "sampling_prob": p_temp.get(a, 0.0),
                        "best_path": decode(bundle, paths[a]["path"]) if a in paths and paths[a]["path"] else None,
                        "beam_context_bonuses": [t["context_bonus"] for t in paths[a]["terms"]] if a in paths else [],
                    } for a in watch
                },
            }
    finally:
        ci._dirty = True
        ci.contextual_atom_llr()
    return {"routes": output, "local_and_working_memory": local_and_working_memory(bundle, ctrl, history, slow, watch)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=OUT / "rollout_context_trace.json")
    parser.add_argument("--output", type=Path, default=OUT / "rollout_evidence_provenance.json")
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    args = parser.parse_args()
    replay = json.loads(args.trace.read_text(encoding="utf-8"))
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    model0 = bundle.stateful_policy
    temp, ci = bundle.temp_memory, bundle.context_integrator
    assert temp._context_integrator is ci
    if temp.circuit_field is not None:
        temp.enable_circuit_field(use_gpu=True)
    output = {}
    for label, record in replay.items():
        offset, block, _seed, path, _, _, alternate = CASES[label]
        if path is not None:
            with gzip.open(path, "rb") as file:
                model = pickle.load(file)
        else:
            model = model0
        bundle.stateful_policy = model
        temp.attach_stateful_policy(model)
        width = PROMPT + CONTINUATION
        raw = read_slice(args.corpus, offset + width * block, width)
        prompt = [bundle.vocab.get(c, 0) for c in raw[:PROMPT]]
        generated = [bundle.vocab[row["symbol"]] for row in record["steps"]]
        alpha = float(bundle.metadata.get("union_blend_alpha_dev", 0.45)) if path is None else None
        pivot = record["pivot_step"]
        positions = {1, 2} if pivot is None else ({1, 2, pivot} if path is None else {pivot, pivot + 1})
        events = {}
        history = prompt.copy()
        rows = []
        with patch.object(ci, "observe_units", origin_recorder(temp, ci, events)):
            ctrl, slow = start_episode(bundle, prompt, alpha)
            for i, symbol in enumerate(generated, 1):
                if i in positions:
                    watch = tuple(dict.fromkeys((symbol, bundle.vocab[alternate], bundle.vocab.get(raw[PROMPT + i - 1], 0))))
                    watch = tuple(a for a in watch if a)
                    result = inspect(bundle, ctrl, history, slow, record["steps"][i - 1]["u"], symbol, watch, events)
                    rows.append({"step": i, "prefix_tail": decode(bundle, history[-35:]),
                                 "watch": decode(bundle, watch), **result})
                    emit("FOCUS", {"case": label, "step": i, "watch": decode(bundle, watch), "routes": {
                        k: {"sample": v["sample"], "beam": v["beam_roots"], "top": v["top"][:2]}
                        for k, v in result["routes"].items()
                    }})
                temp.observe(symbol, source="self")
                slow = bundle.class_policy.update_slow_state(slow, symbol)
                history.append(symbol)
                if i >= max(positions):
                    break
        output[label] = rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
