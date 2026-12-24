"""Read-only architecture checks on the existing host and motion fixtures.

Run python -m probes.unified_architecture_audit. Only the report persists.
No offline alternative receives credit from the learner.
"""
from collections import Counter, deque
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from core.arch import ExperienceTree, NodeReasoningConfig, SystemConfig
from probes import internal_state_transition_probe as fixture
from probes import self_monitor_motion as motion
from tests.test_reflection_system import ActionWorld, ReversingWorld, trained_system


REPORTS = ("node_reasoning", "stage_recall_audit", "internal_decision")
CHOICES = ("initial", "always_review", "ambiguity")
PHASES = ("motion", "strong_force", "recovery")


def host_trace():
    """Follow each external fact through the replay, re-encoding and tree save."""
    cfg = NodeReasoningConfig(window=4, internal_sensing="adaptive", sequence_exploration=True,
                              passive_inputs=True, association_spread=True)
    source = fixture.warm_source()
    with patch.object(fixture, "SystemConfig", partial(SystemConfig, node_reasoning=cfg)):
        host = fixture.build_host(source, improvement="live")
    tree = host.experience_tree
    replay = tree.replay_window(180)
    control = host.planner.stage_recall.rules.internal_control
    start, updates = control.clock, host.internal_transitions.count
    rows = host.collect_round(180)
    replay.extend(rows)
    encoded = host.encode_transitions(replay, observe_regions=False, observe_edges=False)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.json"
        tree.save(path)
        restored = ExperienceTree.load(path)

    evidence, trials, paid = Counter(), Counter(), Counter()
    coverage = {name: Counter() for name in REPORTS}
    actions, visible, fresh = Counter(), Counter(), Counter()
    for i, (row, replayed, transition) in enumerate(zip(rows, replay, encoded, strict=True)):
        index = replay.start + i
        saved = restored.frames[index]
        if (row.episode, row.step, row.action) != (transition.episode, transition.step, transition.action):
            raise AssertionError("re-encoding changed the action or frame")
        # JSON represents tuples in the search feedback as arrays.
        evidence["same_json"] += json.loads(json.dumps(asdict(tree.frames[index]))) == asdict(saved)
        old, new = tree.node_evidence(index, 0), restored.node_evidence(index, 0)
        evidence["same_coordinate_0"] += old is not None and old == new
        for name, counts in coverage.items():
            counts["runtime"] += name in row.info
            counts["replay"] += name in replayed.info
            counts["state_info"] += name in transition.state.info
            counts["saved_frame_field"] += hasattr(saved, name)

        reasoning = row.info["node_reasoning"]
        for trial in reasoning["trials"]:
            trials["validation" if trial["validating"] else "policy"] += 1
        paid.update(reasoning["workload"])
        decision = row.info.get("internal_decision")
        if decision:
            actions[decision["action"]] += 1
        values = host.node_bank.input_values(transition.next_state)
        signals = [k.split(".")[-1] for k, v in values.items()
                   if k.startswith("internal.rule.executed.") and v]
        visible.update(signals)
        if values.get("internal.rule.age") == 0:
            fresh.update(signals)
        else:
            signals = []
        if signals != ([decision["action"]] if decision else []):
            raise AssertionError("fresh action and committed report disagree")

    control = host.planner.stage_recall.rules.internal_control
    return dict(frames=len(rows), warmup=replay.start, reports=coverage, restored=evidence,
                node_trials=trials, policy_work=paid, new_decisions=actions,
                visible_on_successor=visible, age_zero=fresh,
                transition_updates=host.internal_transitions.count - updates,
                control_steps=control.clock - start, stage_monitor=host.operation_monitor.report()["stage_recall"])


def control_trace(*, reverse):
    """Change the second review window only. Evaluate on identical worlds."""
    host, _ = trained_system()
    reflection = host.planner.search_monitor.reflection

    def evaluate():
        return host.evaluate(2, seed_base=7300, details=True)["world_net_returns"]

    before = evaluate()
    settled = reflection.report()["settled"]
    with patch.object(host, "env_factory", ReversingWorld if reverse else ActionWorld):
        review = host.review_search_control(seed_base=7200, pairs_per_window=2)
    after = evaluate()
    if reflection.report()["settled"] != settled:
        raise AssertionError("validation or evaluation added training evidence")
    host.collect_round(1)
    return dict(before=before, after=after, settled=settled, windows=review["windows"],
                approved=review["approved"], approved_after_collection=reflection.approved_version)


def _motion_stream(seed, n):
    """Issue all three references before truth. Keep current policy inputs."""
    rng, noise = Random(seed), Random(seed + 1_000_000)
    history = deque(maxlen=128)
    model = motion._models(seed)["history"]
    for phase in PHASES:
        predictor = motion.DemandPredictor((motion.QUERY,))
        for _ in range(n):
            obs = motion._observe(rng, "motion" if phase == "recovery" else phase)
            first, _ = motion._issue((motion.QUERY,), obs, "first_coarse")
            initial = first.answers[motion.QUERY.name]
            choices = [motion._forecast(k, obs, initial, predictor, None, False) for k in CHOICES]
            _, _, report = motion._forecast("history", obs, initial, predictor, model, True)
            decision = report.trace.steps[0]
            state = motion._successor(obs, noise)
            truth = motion.QUERY.answer(*(state[f] for f in motion.QUERY.fields))
            # This first state was captured at issue, before the providers and truth.
            row = model.settle(report, truth)[0]
            raw = model.policy.bank.input_values(row.state).get("initial.error", 0.)
            recent = list(history)[-64:]
            if raw != sum(recent) / max(1, len(recent)):
                raise AssertionError("initial rate differs from the settled prefix")
            scores = [float(y == truth) - motion.INSPECT_COST *
                      (calls["checks"] + motion.REVIEW_UNITS * calls["reviews"])
                      for y, calls, _ in choices]
            yield (*decision.action.readings[:2], raw, sum(history) / max(1, len(history)), *scores)
            history.append(initial != truth)


def _fit_cut(train, column):
    """Choose a single split on development streams, including a constant fallback."""
    def score(t):
        left = train[:, column] <= t
        a = train[left, 4:].sum(axis=0)
        b = train[~left, 4:].sum(axis=0)
        return float(a.max() + b.max()), float(t), int(a.argmax()), int(b.argmax())
    _, cut, low, high = max(score(t) for t in np.unique(train[:, column]))
    return cut, low, high


def motion_trace(seeds=tuple(101 + i * 10007 for i in range(16)), n=1024):
    """Offline discrimination test. No phase or outcome is a decision feature."""
    if not seeds or len(seeds) % 2 or n < 1:
        raise ValueError("expected two equal groups of nonempty streams")
    data = np.asarray([list(_motion_stream(seed, n)) for seed in seeds])
    middle = len(seeds) // 2
    train, test = (part.reshape(-1, 7) for part in np.split(data, 2))
    fixed = int(train[:, 4:].sum(axis=0).argmax())
    baseline = test[:, 4 + fixed].reshape(middle, 3, n)

    def measure(values):
        scores = values.reshape(middle, 3, n)
        differences = (scores - baseline).mean(axis=(1, 2))
        return dict(mean=float(scores.mean()), phases=dict(zip(PHASES, scores.mean(axis=(0, 2)).tolist())),
                    wins=int((differences > 1e-12).sum()), differences=differences.tolist())

    cuts = {}
    for key, col in (("bin", 0), ("raw64", 2), ("raw128", 3)):
        t, lo, hi = _fit_cut(train, col)
        values = np.where(test[:, col] <= t, test[:, 4 + lo], test[:, 4 + hi])
        cuts[key] = dict(cut=t, below_or_equal=CHOICES[lo], above=CHOICES[hi], **measure(values))

    # All requests start with the same unseen bit, review flag, mask and budget.
    # Check the most common (error bin, channel contrast) from development.
    key = Counter(map(tuple, train[:, :2])).most_common(1)[0][0]
    matched = {}
    for phase, rows in zip(PHASES, test.reshape(middle, 3, n, 7).transpose(1, 0, 2, 3)):
        same = rows[(rows[:, :, :2] == key).all(axis=2)]
        matched[phase] = dict(samples=len(same))
        if len(same):
            matched[phase].update(raw64=float(same[:, 2].mean()),
                                  **dict(zip(CHOICES, same[:, 4:].mean(axis=0).tolist())))
    return dict(development=seeds[:middle], evaluation=seeds[middle:], per_phase=n,
                fixed=CHOICES[fixed], baseline=measure(baseline), cuts=cuts,
                common_key=tuple(map(int, key)), matched=matched)


if __name__ == "__main__":
    result = dict(host=host_trace(), motion=motion_trace(),
                  control=control_trace(reverse=False), reversal=control_trace(reverse=True))
    output = Path("results/internal_decision/unified_architecture_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(output)
