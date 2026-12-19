"""Re-evaluate only discovery from recorded one-step predictions, with fixed actions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from types import SimpleNamespace

from core.arch.transition_shadow import TransitionShadow
from probes.event_scene_capture import CASES, CHECKS, ROOT


def coordinates(row, raw):
    def positions(obs):
        if obs is None or not raw:
            return obs
        # Adapter only. Replace both relative offsets by centred absolute
        # coordinates. This is applied to recorded forecasts independently.
        z = obs.copy()
        z[3] += z[0]
        z[5] += z[0]
        return z
    return SimpleNamespace(**{**row, **{k: positions(row[k])
                                        for k in ("before", "after", "prediction")}})


def matches(frames):
    """Independent interpretation of natural contrasts, never used in fitting."""
    groups = defaultdict(list)
    history = []
    for r in frames[384:]:
        if r["step"] == 0:
            history = []
        after = r["after"]
        if abs(after[0]) <= .5:
            groups[after[0], after[2]].append((r, tuple(history[-5:])))
        history.append(r["action"])
    pairs = []
    for key, rows in groups.items():
        for event, old in rows:
            if not event["done"]:
                continue
            for other, prev in rows:
                if other["done"] or other["episode"] == event["episode"]:
                    continue
                pairs.append(dict(positions=key, end=[event["episode"], event["step"]],
                                  continued=[other["episode"], other["step"]],
                                  offset=[event["after"][3], other["after"][3]],
                                  same_speed=event["after"][1] == other["after"][1],
                                  same_action=event["action"] == other["action"],
                                  same_history=old == prev))
    strict = [p for p in pairs if p["same_speed"] and p["same_history"] and p["same_action"]]
    return dict(n=len(pairs), strict=len(strict), examples=(strict or pairs)[:4])


def apply_batch(stream, tree, batch, raw, *, after_close=None):
    """One recorded round or frozen evaluation. No inferred alternative labels."""
    history = []

    def close(episode):
        stream.close()
        if after_close is not None:
            after_close(stream, episode)

    for n, r in enumerate(batch):
        frame = coordinates(r, raw=raw)
        if not frame.step:
            if n:
                close(batch[n-1]["episode"])
            history = []
        stream.issue(tree, frame.episode, frame.step, frame.before,
                     history, frame.action, frame.prediction, None)
        if tree is not None:
            tree.frames.append(frame)
        stream.observe(frame, tree)
        history = [frame.action, *history[:4]]
    if batch:
        close(batch[-1]["episode"])


def run(params):
    task, seed, mode = params
    data = json.loads((ROOT / f"scene_frames_{task}_{seed}.json").read_text("utf8"))
    replay = TransitionShadow(events=True, jumps=False, scenes=True, history_size=5)
    replay.scenes.max_pairs = 0 if mode == "separate" else 24
    replay.scenes.contextual = mode != "global"
    replay.scenes.diverse = False  # reproduce the original tie ordering
    tree = SimpleNamespace(frames=[])

    timeline = []
    for i in range(9):
        apply_batch(replay, tree, data["frames"][384*i:384*(i+1)], mode != "original")
        replay.fit(tree)
        report = replay.scenes.report()
        timeline.append(dict(version=i+1, global_rule=replay.events.report()["targets"]["done"]["formula"],
                             scope=report["scope"]["versions"][:1],
                             new=[r for r in report["scenes"] if r["version"] == i+1],
                             retained=[r for r in report["scenes"] if r["version"] == i-2]))
    view = replay.frozen()
    apply_batch(view, None, data["frozen_frames"], mode != "original")
    result = dict(task=task, seed=seed, mode=mode, timeline=timeline,
                  training=replay.scenes.report(), evaluation=view.scenes.report())
    if task == "Flappy" and mode == "original":
        result["natural_pairs"] = matches(data["frames"])
        result["outside"] = [dict(episode=r["episode"], step=r["step"],
                                  y=r["after"][0], dx=r["after"][2], dy=r["after"][3])
                             for r in data["frames"][384:] if r["done"]]
    return result


if __name__ == "__main__":
    cases = [(task, seed, mode) for task, seed in CASES + CHECKS
             for mode in (("original", "separate", "global", "relations") if task == "Flappy"
                          else ("original",))]
    with ProcessPoolExecutor(max_workers=7) as pool:
        rows = list(pool.map(run, cases))
    path = ROOT / "event_scene_replay.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf8")
    print(path, len(rows))
