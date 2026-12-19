"""Reproduce the ninth-round shortlist, then judge on later real episodes.

The forecast adapter matches event_scene_replay. No off-policy observations,
frozen labels or historical counts are used to promote a challenger.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from types import SimpleNamespace

from core.arch.transition_shadow import TransitionShadow
from probes.event_scene_capture import ROOT, SCENES, ROUNDS
from probes.event_scene_replay import apply_batch


NEW = (("Flappy", 332101), ("Flappy", 333901))


def latest(stream):
    bank = stream.scenes.scenes[False]
    return bank[-1] if bank else None


def snapshot(stream):
    panel = latest(stream)
    return panel.report() if panel else None


def choice(panel):
    if not panel:
        return None
    idx = panel.competition.selected
    p = panel.proposals[idx]
    return dict(version=panel.version, index=idx,
                condition=p.report(panel.relations.names)["condition"],
                tests=panel.competition.keys[idx])


def track(stream, tree, batches, frozen, raw, refit):
    start = snapshot(stream)
    changes, refits, comparisons = [], [], []
    for n, batch in enumerate(batches, ROUNDS + 1):
        panel = latest(stream)
        current = panel.competition.selected if panel else None
        baseline = panel.proposals[0].scores.copy() if panel else Counter()
        chosen = panel.competition.scores.copy() if panel else Counter()

        def closed(_, episode):
            nonlocal current
            if panel and current != panel.competition.selected:
                idx = panel.competition.selected
                left, right = sorted((current, idx))
                pair = panel.competition.pairs[left, right]
                changes.append(dict(version=panel.version, at_end_of_episode=episode,
                                    before=current, after=idx, round=n, eligible=panel.competition.eligible.copy(),
                                    unresolved=panel.competition.unresolved,
                                    contest=dict(left=left, right=right, **pair.report())))
                current = idx

        apply_batch(stream, tree, batch, raw, after_close=closed)
        if panel:
            comparisons.append(dict(round=n, version=panel.version, selected_at_end=current,
                                    condition=panel.proposals[0].report(panel.relations.names)["condition"],
                                    baseline=dict(panel.proposals[0].scores - baseline),
                                    selected=dict(panel.competition.scores - chosen)))
        if refit:
            stream.fit(tree)
            before, after = choice(panel), choice(latest(stream))
            if (before and before["tests"]) != (after and after["tests"]):
                refits.append(dict(after_round=n, before=before, after=after))
    locked = snapshot(stream)
    view = stream.frozen()
    apply_batch(view, None, frozen, raw)
    evaluation = snapshot(view)
    if locked != snapshot(stream):
        raise ValueError("evaluation mutated training state")
    if locked:
        for k in ("selected", "rivals", "eligible", "direct", "unresolved"):
            if locked["competition"][k] != evaluation["competition"][k]:
                raise ValueError("evaluation learned from labels")
    return dict(start=start, changes=changes, refit_changes=refits, training=comparisons,
                locked=locked, evaluation=evaluation)


def run(job):
    task, seed, mode = job
    raw = mode != "original"
    data = json.loads((ROOT / f"scene_extension_{task}_{seed}.json").read_text("utf8"))
    if len(data["training"]) != 2 * ROUNDS or len(data["frames"]) % (2 * ROUNDS):
        raise ValueError("expected two equal training intervals")
    size = len(data["frames"]) // (2 * ROUNDS)
    batches = [data["frames"][i:i+size] for i in range(0, len(data["frames"]), size)]
    if not all(b[0]["step"] == 0 for b in batches):
        raise ValueError("episode spans two training rounds")
    replay = TransitionShadow(events=True, jumps=False, scenes=True, history_size=5)
    replay.scenes.diverse = mode != "old_ties"
    tree = SimpleNamespace(frames=[])
    for batch in batches[:ROUNDS]:
        apply_batch(replay, tree, batch, raw)
        replay.fit(tree)
    remaining = batches[ROUNDS:], data["frozen_frames"], raw
    fixed = track(deepcopy(replay), SimpleNamespace(frames=tree.frames.copy()), *remaining, False)
    rolling = track(replay, tree, *remaining, True)
    return dict(task=task, seed=seed, mode=mode, new=(task, seed) in NEW,
                training=data["training"], frozen=data["frozen"], fixed=fixed, rolling=rolling)


if __name__ == "__main__":
    cases = [(task, seed, mode) for task, seed in SCENES + NEW
             for mode in ("relations", "old_ties", "original")]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(run, cases))
    path = ROOT / "scene_competition.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf8")
    print(path, len(rows))
