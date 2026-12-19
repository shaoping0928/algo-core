"""Capture factual frames and the predictions issued before their outcomes.

Use OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 as in transition_shadow_ab.
Compare every available historical training prefix and the matching frozen run.
--continue-scenes repeats the original nine training rounds, checks the saved
prefix, then trains nine more rounds before the only frozen evaluation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
from unittest.mock import patch

from probes.stage_guidance_transfer import build_transfer_system
from probes.transition_shadow_ab import ROOT


CASES = (("Flappy", 22101), ("Flappy", 721101), ("Flappy", 18701),
         ("Flappy", 722101), ("DelayedCartPole", 18701), ("PointMassGoal", 21501))
CHECKS = (("Flappy", 118701), ("Flappy", 122101))
SCENES = tuple(case for case in CASES + CHECKS if case[0] == "Flappy")
FIELDS = ("episode", "step", "action", "before", "after", "reward", "pain", "done")
ROUNDS = 9
WORLDS = 24


@contextmanager
def capture(shadow, frames, frozen=None):
    """The frozen audit omits the prediction on its transient Frame. Keep the issued copy."""
    issue, observe = shadow.issue, shadow.observe
    pending = None

    def issued(tree, episode, step, before, history, action, forecast, plan):
        nonlocal pending
        prediction = None if forecast is None else forecast.tolist()
        pending = (episode, step, action, prediction)
        if frozen is not None:
            frozen.update(repr(int(action)).encode())
        return issue(tree, episode, step, before, history, action, forecast, plan)

    def observed(frame, tree):
        nonlocal pending
        if pending is None or pending[:3] != (frame.episode, frame.step, frame.action):
            raise ValueError("mismatched forecast address")
        if frozen is None and frame.prediction != pending[3]:
            raise ValueError("stored prediction differs from the issued forecast")
        row = {name: getattr(frame, name) for name in FIELDS}
        row["prediction"] = pending[3]
        frames.append(row)
        pending = None
        return observe(frame, tree)

    with patch.object(shadow, "issue", issued), patch.object(shadow, "observe", observed):
        yield


def run(case, *, continue_scenes=False):
    task, seed = case
    rounds = 2 * ROUNDS if continue_scenes else ROUNDS
    source = ROOT / f"scene_frames_{task}_{seed}.json"
    baseline = None
    if continue_scenes and (case in SCENES or source.exists()):
        baseline = json.loads(source.read_text(encoding="utf-8"))
        if len(baseline["training"]) != ROUNDS:
            raise ValueError(f"expected {ROUNDS} training rounds in {source}")
    system = build_transfer_system(
        task, seed, "review", stage_value_mode="validated",
        stage_event_horizons=(6, 16, 32, 64), world_rule_quick_screen=True,
        event_rule_shadow=True, dyadic_shadow=True, event_inquiry_shadow=True)
    cfg = system.config
    shadow = system.transition_shadow
    data, training, frames = [], [], []
    digest = sha256()
    for i in range(rounds):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        with capture(shadow, frames):
            rows = system.collect_round()
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action,
                                tuple(r.next_obs), r.signal)).encode())
        data.extend(rows)
        if len(data) != len(frames) or len(rows) != cfg.steps_per_round:
            raise ValueError("incomplete training capture")
        system.fit(data)
        training.append(digest.hexdigest())
        if baseline is not None and i < ROUNDS:
            if training[-1] != baseline["training"][i]:
                raise ValueError(f"training changed at round {i + 1} for {case} vs {source}")
            if i + 1 == ROUNDS and frames != baseline["frames"]:
                raise ValueError(f"issued predictions or frames changed for {case} vs {source}")
        print(case, i + 1, training[-1][:10], flush=True)

    frozen, frozen_frames = sha256(), []
    step = system.stage_bridge.observe_step

    def record(obs, after, signal, done, **kwargs):
        frozen.update(repr((tuple(obs), tuple(after), signal, done)).encode())
        return step(obs, after, signal, done, **kwargs)

    checkpoint = shadow.report()
    view = shadow.frozen()
    with patch.object(shadow, "frozen", return_value=view), capture(view, frozen_frames, frozen), \
            patch.object(system.stage_bridge, "observe_step", record):
        evaluation = system.evaluate(WORLDS, seed_base=9_300_000 + seed, details=True)
    if checkpoint != shadow.report() or len(frozen_frames) != sum(evaluation["world_steps"]):
        raise ValueError("frozen capture failed")

    output = dict(frames=frames, training=training, frozen_frames=frozen_frames,
                  frozen=frozen.hexdigest())
    for name in ("round1", "round2", "r9"):
        source = ROOT / f"event_inquiry_{name}.json"
        if not source.exists():
            continue
        for ref in json.loads(source.read_text(encoding="utf-8"))["runs"]:
            if not ref["enabled"] or (ref["task"], ref["seed"]) != case:
                continue
            n = len(ref["training"])
            if training[:n] != ref["training"] or (n == rounds and output["frozen"] != ref["frozen"]):
                raise ValueError(f"trajectory changed for {case} vs {source}")
            print(case, "matched", source.name, flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    prefix = "scene_extension" if continue_scenes else "scene_frames"
    path = ROOT / f"{prefix}_{task}_{seed}.json"
    path.write_text(json.dumps(output, allow_nan=False), encoding="utf-8")
    print(path, len(frames), len(frozen_frames), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--checks", action="store_true", help="Capture only the additional seeds")
    modes.add_argument("--continue-scenes", action="store_true",
                       help="Extend the six Flappy captures to 18 rounds in separate files")
    parser.add_argument("--seeds", type=int, nargs="+", help="Select Flappy seeds for --continue-scenes")
    args = parser.parse_args()
    cases = CHECKS if args.checks else CASES
    if args.continue_scenes:
        cases = [("Flappy", seed) for seed in dict.fromkeys(args.seeds)] if args.seeds else SCENES
    elif args.seeds:
        parser.error("--seeds requires --continue-scenes")
    with ProcessPoolExecutor(max_workers=len(cases)) as pool:
        list(pool.map(partial(run, continue_scenes=args.continue_scenes), cases))
