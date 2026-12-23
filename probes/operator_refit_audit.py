"""Replay two validated MountainCar corrections unchanged across a world refit.

Run with python -m probes.operator_refit_audit after operator_rejection_audit.
One pre-refit policy supplies every action. Forecasts have no control authority.
"""
import argparse
from copy import copy, deepcopy
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np

from core.arch.rule_numeric import numeric_values
from core.arch.rule_archive import _slots
from core.arch.rule_sharing import _decode
from core.arch.rule_trajectory import _rollout
from core.arch.targets import contiguous_spans
from probes.rule_trajectory_audit import _evaluate, run


class _Capture:
    """Snapshot each fitted background, keeping the first policy for collection."""

    def collect_round(self, system, round_number):
        if round_number == 3:
            self.after = deepcopy(system.world)
        if round_number == 4:
            self.third = deepcopy(system.world)
            self.system = system  # Read its fourth fit only after the ordinary run.
        batch = system.collect_round()
        if round_number == 2:
            self.policy = deepcopy(system)
        return batch


def selected_terms(trials, width):
    """Multiple budget misses can name exactly the same selected sibling."""
    terms = {}
    for row in trials:
        if row["round"] != 2 or row["step"] != 192 or row["target"] not in (0, 1):
            continue
        if row["revision"] != 1 or row["selected_status"][1] != "active":
            raise ValueError("expected a verified second-ranked trial on background 1")
        expr = _decode(row["selected"][1], width)
        if terms.setdefault(row["target"], expr) != expr:
            raise ValueError("inconsistent archived trial")
    if set(terms) != {0, 1}:
        raise ValueError("missing position or velocity trial")
    return terms


class _Corrections:
    """Replace only the specified outputs before the deterministic memory step."""

    def __init__(self, terms):
        self.terms = terms

    def apply(self, inputs, actions, result, *, learn=False):
        if learn:
            raise RuntimeError("offline forecasts only")
        columns = (*inputs.T, np.asarray(actions, dtype=float))
        for target, term in self.terms.items():
            # Keep the old coefficients but use this world's own background.
            values = numeric_values(term, columns, result[:, target])
            if not np.isfinite(values).all():
                raise ValueError("unresolved correction")
            result[:, target] = values


def _metrics(errors, baseline, groups):
    mse = errors.mean(axis=0)
    ref = baseline.mean(axis=0)
    by_episode = np.stack([errors[group].mean(axis=0) for group in groups])
    reference = np.stack([baseline[group].mean(axis=0) for group in groups])
    return dict(mse=mse.tolist(), gain=(ref-mse).tolist(),
                reduction=[float(1.-v/b) if b else None for v, b in zip(mse, ref)],
                episodes_improved=(by_episode < reference).sum(axis=0).tolist(),
                episodes_harmed=(by_episode > reference).sum(axis=0).tolist(),
                episode_mse=by_episode.tolist())


def _region_metrics(errors, baseline, inside):
    """Retrospective breakdown only. The split never selects a prediction."""
    result = {}
    for label, mask in (("inside", inside), ("outside", ~inside)):
        item = dict(n=int(mask.sum()))
        if item["n"]:
            b, v = baseline[mask].mean(axis=0), errors[mask].mean(axis=0)
            item.update(baseline_mse=b.tolist(), mse=v.tolist(),
                        reduction=[float(1-x/y) if y else None for x, y in zip(v, b)])
        result[label] = item
    return result


def compare_refit(before, after, rows, terms, *, horizons=(1, 4, 12), later=(), ranges=None):
    """Use common complete prefixes for both worlds, all arms and all horizons."""
    if not horizons or min(horizons) < 1 or tuple(horizons) != tuple(sorted(set(horizons))):
        raise ValueError("expected increasing positive horizons")
    dim = len(before.rule_bank.learners)
    backgrounds = {"before": before, "after": after}
    backgrounds.update({f"v{i}": w for i, w in enumerate(later, 3)})
    for world in backgrounds.values():
        if (world.weights is None or world.rule_bank.baseline is not None
                or len(world.rule_bank.learners) != dim or world.history_dim != before.history_dim
                or world.state_dim != before.state_dim):
            raise ValueError("expected compatible, fitted and settled world snapshots")
    longest = horizons[-1]
    starts = []
    for span in contiguous_spans(rows):
        stop = len(span) - int(span[-1].signal.done)
        for i in range(stop - longest + 1):
            info = span[i].state.info
            if not info.get("rule_warmup") and not info.get("history_truncated"):
                starts.append((span, i))
    if not starts:
        raise ValueError("no complete evaluation windows")
    episodes = np.array([span[i].episode for span, i in starts])
    seeds = np.unique(episodes)
    groups = [episodes == seed for seed in seeds]
    origins = np.stack([span[i].state.as_array() for span, i in starts])
    history = before._history_block([span[i].history for span, i in starts], len(starts))
    actions = np.array([[step.action for step in span[i:i+longest]] for span, i in starts])
    actual = {h: np.stack([span[i+h-1].next_state.as_array()[:dim] for span, i in starts])
              for h in horizons}
    result = dict(windows=len(starts), seeds=seeds.tolist(),
                  episode_windows=[int(g.sum()) for g in groups])
    variants = {"background": {}, "position_only": {0: terms[0]},
                "velocity_only": {1: terms[1]}, "both": terms}
    for label, world in backgrounds.items():
        # Review is closed on the actual policy. Isolate these two terms from
        # other shadow rules, including any rule for the elapsed-time channel.
        view = copy(world)
        scores = result[label] = {str(h): {} for h in horizons}
        reference = {}
        if ranges:
            columns = np.column_stack((world.concept_inputs(origins), actions[:, 0]))
            inside = np.logical_and.reduce([
                (columns[:, int(k[1:])] >= low) & (columns[:, int(k[1:])] <= high)
                for k, (low, high) in ranges.items()])
        for name, arm in variants.items():
            view.rule_bank = _Corrections(arm) if arm else None
            predictions = _rollout(view, origins, history, actions, horizons, dim)
            for h in horizons:
                errors = (predictions[h] - actual[h]) ** 2
                if name == "background":
                    reference[h] = errors
                scores[str(h)][name] = _metrics(errors, reference[h], groups)
                if ranges and name == "both":
                    scores[str(h)][name]["regions"] = _region_metrics(errors, reference[h], inside)
    return result


def audit(source, *, base=62_103_200, worlds=16, trace=None):
    seed = 22103
    record, = (r for r in json.loads(source.read_text(encoding="utf8")) if r["seed"] == seed)
    previous = {ep["seed"] for trial in record["trials"] for ep in trial["holdout"]["episodes"]}
    if worlds < 1 or previous.intersection(range(base, base+worlds)):
        raise ValueError("expected fresh evaluation seeds")
    capture = _Capture()
    replay = run("MountainCar", seed, transition_operators=True, shadow_audit=capture)
    digests = [cp["digest"] for cp in replay["checkpoints"]]
    if digests != record["checkpoint_digests"]:
        raise AssertionError("training replay differs from the rejection audit")
    system = capture.policy
    # The actor advances its WindowMemory while collecting real actions. Its
    # bound memory update must not share that cursor with any scorer.
    before, after = deepcopy(system.world), capture.after
    later = capture.third, deepcopy(capture.system.world)
    gates = [w.rule_bank.control for w in (before, after, *later)]
    if [g.version for g in gates] != [1, 2, 3, 4] or any(g.allowed() for g in gates):
        raise AssertionError("expected four reviewed backgrounds without rule control")
    terms = selected_terms(record["trials"], len(before.rule_bank.learners[0].history[-1].inputs))
    ranges = {}
    if trace is not None:
        # Account for a reversal between the last training round and the
        # external evaluation on the very same v3 model. Use only the raw
        # input slots referenced by the two frozen corrections, never a loss.
        detail = json.loads(trace.read_text(encoding="utf8"))
        if (detail["seed"] != seed or not detail["matched_reference"]
                or any(_decode(r["term"], len(r["trace"][0]["inputs"])) != terms[r["target"]]
                       for r in detail["traces"])):
            raise ValueError("expected matching retirement traces")
        training = np.asarray([r["inputs"] for r in detail["traces"][0]["trace"] if r["revision"] == 3])
        for key in sorted({k for term in terms.values() for k in _slots(term)}):
            col = training[:, int(key[1:])]
            ranges[key] = float(col.min()), float(col.max())
    snapshot = pickle.dumps((before, after, later))
    rows, returns = _evaluate(system, worlds, base)
    encoded = system.encode_transitions(rows, observe_regions=False, observe_edges=False)
    report = dict(seed=seed, round=2, issuance_step=192, selection_rank=2,
                  checkpoint_digests=digests, matched_replay=True,
                  policy_version=1, world_versions=[1, 2, 3, 4], terms=terms,
                  coordinates=["position", "velocity", "elapsed_steps"],
                  base=base, worlds=worlds, steps=len(rows), returns=returns,
                  trajectory_digest=sha256(pickle.dumps(rows)).hexdigest(),
                  v3_training_ranges=ranges,
                  one_step=compare_refit(before, after, encoded, terms, horizons=(1,), later=later,
                                         ranges=ranges),
                  common=compare_refit(before, after, encoded, terms, later=later))
    if snapshot != pickle.dumps((before, after, later)):
        raise AssertionError("evaluation changed a world snapshot")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path("results/transition_operators")
    parser.add_argument("--source", type=Path, default=folder / "rejections.json")
    parser.add_argument("--trace", type=Path, help="matched retirement report for the v3 breakdown")
    parser.add_argument("--output", type=Path, default=folder / "refit22103.json")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--base", type=int, default=62_103_200)
    args = parser.parse_args()
    report = audit(args.source, base=args.base, worlds=args.worlds, trace=args.trace)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    for scope in ("one_step", "common"):
        for version in ("before", "after", "v3", "v4"):
            for h, arms in report[scope][version].items():
                print(scope, version, h, arms["both"]["reduction"], arms["both"]["episodes_improved"])


if __name__ == "__main__":
    main()
