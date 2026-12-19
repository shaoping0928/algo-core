"""Continuous-stream training with an optional per-step online value head.

This probe keeps one environment/world alive across the whole run.  A failure
(or a normal done) starts the next episode; fit boundaries do not reset the
world.  The forest is fitted every ``--fit-every`` steps on replay, while the
optional online head is updated from the TD error of every realized decision.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np

from core.arch.loop import FailurePreservingReplay, _with_terminal_signal
from core.arch.types import Transition, advance_action_history
from probes.architecture_oscillation_50r import _build


def evaluate_checkpoint(path):
    path = Path(path)
    with open(path, "rb") as handle:
        system = pickle.load(handle)
    task = path.parent.name
    round_number = int(path.stem[1:])
    metrics = system.evaluate(worlds=5, seed_base=2_000_000)
    return {
        "task": task,
        "round": round_number,
        "mean_steps": float(metrics["mean_steps"]),
        "pain_rate": float(metrics["pain_rate"]),
        "timeout_rate": float(metrics["timeout_rate"]),
    }


def train_stream(args) -> dict:
    system = _build(
        args.task, args.seed, args.value_model,
        args.quality_gate == "on", args.rules_scale,
        args.rules_confidence == "on", args.min_streak,
        args.td_refit_leaves == "on",
        feature_readout="node" if args.feature_map == "node" else "state",
        node_include_edges=args.node_include_edges == "on",
        node_include_input_edges=getattr(args, "node_include_input_edges", "on") == "on",
        node_include_circuit=getattr(args, "node_include_circuit", "on") == "on",
        node_circuit_gpu=getattr(args, "node_circuit_gpu", "on") == "on",
        node_select_features=getattr(args, "node_select_features", "on") == "on",
        node_include_rbf=args.node_include_rbf == "on",
        node_rbf_centers=int(args.node_rbf_centers),
        node_normalize=args.node_normalize == "on",
        fast_value=args.online_head == "on",
        fast_value_lr=float(args.online_lr),
        fast_value_scale=float(args.online_scale),
        fast_value_clip=float(args.online_clip),
        fast_value_cap_abs=float(args.online_cap_abs),
        fast_value_cap_frac=float(args.online_cap_frac),
        fast_value_gate=args.online_gate == "on",
        fast_value_gate_alpha=float(args.online_gate_alpha),
        fast_value_gate_deadzone=float(args.online_gate_deadzone),
        fast_value_gate_warmup=int(args.online_gate_warmup),
        fast_value_gate_cap_scale=float(args.online_gate_cap_scale),
        fast_risk=getattr(args, "fast_risk", "off") == "on",
        risk_ensemble_uncertainty_weight=float(
            getattr(args, "risk_ensemble_uncertainty_weight", 0.0),
        ),
        value_uncertainty_bonus=float(
            getattr(args, "value_uncertainty_bonus", 0.0),
        ),
        curiosity_weight=float(getattr(args, "curiosity_weight", 0.0)),
        circuit_memory=getattr(args, "circuit_memory", "off") == "on",
    )
    feedback = system.value.arrival_feedback()
    online = system.value if feedback is not None else None

    replay_size = int(getattr(system.config, "replay_size", 4000))
    fail_replay = (
        FailurePreservingReplay(
            replay_size,
            failure_fraction=float(args.failure_replay_fraction),
            tail_steps=32,
            seed=100 + int(args.seed),
        )
        if float(args.failure_replay_fraction) > 0.0 else None
    )
    recent: list = []
    pending: list = []
    log: list = []
    checkpoint_dir = Path(args.checkpoint_dir)
    out_dir = checkpoint_dir / args.task
    out_dir.mkdir(parents=True, exist_ok=True)

    episode_index = 0
    env = system.env_factory(int(system.config.seed) + episode_index)
    obs = np.asarray(env.reset(), dtype=float)
    system.encoder.reset()
    system.memory.reset()
    system.memory.update(obs)
    system._reset_node_circuit(obs)
    begin = getattr(system, "_begin_stage_demand", None)
    if begin is not None:
        begin()
    history = np.zeros(0, dtype=float)
    step_in_episode = 0
    started = time.time()
    novelty = getattr(system, "novelty", None)
    if novelty is not None:
        novelty.observe(obs)
    planner = system._search_planner()
    saved_exploring = (
        bool(getattr(planner, "exploring", False))
        if planner is not None else False
    )
    base_curiosity = (
        float(getattr(planner, "curiosity_weight", 0.0))
        if planner is not None else 0.0
    )
    curio_decay = float(getattr(
        args, "curiosity_decay", getattr(system.config, "curiosity_decay", 1.0),
    ))
    if planner is not None:
        planner.exploring = True

    total_steps = max(int(args.total_steps), 1)
    fit_every = max(int(args.fit_every), 1)
    eval_every = max(int(args.eval_every), 1)
    eval_from = max(int(args.eval_from), 1)
    rounds = max(total_steps // fit_every, 1)
    online_errors: list[float] = []

    for step in range(1, total_steps + 1):
        round_index = (step - 1) // fit_every
        system.behavior.epsilon = max(
            system.config.min_epsilon,
            system.config.epsilon * (system.config.epsilon_decay ** round_index),
        )
        if planner is not None and base_curiosity > 0.0:
            planner.curiosity_weight = base_curiosity * (curio_decay ** round_index)
        state = system.state(obs, history)
        snapshot = system._replay_snapshot()
        action = int(system.behavior.act(state, history=history))
        prediction = system._feedback_prediction(state, action, history)
        next_obs, signal, done = env.step(action)
        signal, done = _with_terminal_signal(signal, done)
        next_obs = np.asarray(next_obs, dtype=float)
        next_history = advance_action_history(
            history, action, int(system.config.max_history),
        )
        system.memory.update(next_obs, signal)
        system._step_node_circuit(next_obs, predicted=prediction)
        next_circuit = (
            system.node_bank.circuit_snapshot()
            if system.node_bank is not None and hasattr(system.node_bank, "circuit_snapshot")
            else None
        )
        advance = getattr(system, "_advance_stage_demand", None)
        if advance is not None:
            advance(next_obs)
        next_state = system.state(next_obs, next_history)
        tr_info = dict(snapshot, input_values=dict(state.node_values))
        cur_circuit = state.info.get("circuit")
        if cur_circuit is not None:
            tr_info["circuit_values"] = cur_circuit
        if next_circuit is not None:
            tr_info["next_circuit_values"] = next_circuit
        transition = Transition(
            obs=obs.copy(),
            action=action,
            next_obs=next_obs.copy(),
            signal=signal,
            episode=int(episode_index),
            step=int(step_in_episode),
            history=history.copy(),
            info=tr_info,
        )
        system.encoder.observe(transition)
        pending.append(transition)
        if feedback is not None:
            online_errors.append(float(feedback.observe(next_state, signal)))
        if novelty is not None:
            novelty.observe(next_obs)
        step_in_episode += 1
        terminal = bool(done)
        if terminal:
            if (
                online is not None
                and args.online_reset_episode == "on"
            ):
                online.reset_head()
            episode_index += 1
            env = system.env_factory(int(system.config.seed) + episode_index)
            obs = np.asarray(env.reset(), dtype=float)
            system.encoder.reset()
            system.memory.reset()
            system.memory.update(obs)
            system._reset_node_circuit(obs)
            if novelty is not None:
                novelty.observe(obs)
            if begin is not None:
                begin()
            history = np.zeros(0, dtype=float)
            step_in_episode = 0
        else:
            obs = next_obs
            history = next_history

        if step % fit_every == 0:
            if fail_replay is not None:
                replay = fail_replay.update(pending)
            else:
                recent.extend(pending)
                recent = recent[-replay_size:]
                replay = recent
            # Replay encoding resets its memory. Keep the live episode intact.
            live = system.memory
            system.memory = copy.deepcopy(live)
            try:
                system.fit(replay)
            finally:
                system.memory = live
            pending = []
            fit_index = step // fit_every
            record = {
                "step": int(step),
                "fit_index": int(fit_index),
                "episodes": int(episode_index),
                "replay_rows": int(len(replay)),
                "online": online.stats() if online is not None else None,
            }
            log.append(record)
            if fit_index % max(eval_every // fit_every, 1) == 0 and fit_index >= eval_from:
                path = out_dir / ("r%03d.pkl" % fit_index)
                temp = path.with_suffix(".tmp")
                with open(temp, "wb") as handle:
                    pickle.dump(system, handle, protocol=pickle.HIGHEST_PROTOCOL)
                temp.replace(path)
            print(
                "train %-14s step=%5d fit=%2d episodes=%3d replay=%4d%s"
                % (
                    args.task, step, fit_index, episode_index, len(replay),
                    (" online_w=%.3f" % online.stats()["weight_norm"])
                    if online is not None and online.fast_head is not None else "",
                ),
                flush=True,
            )

    if planner is not None:
        planner.exploring = saved_exploring
        planner.curiosity_weight = base_curiosity
    evaluations = []
    if not bool(getattr(args, "skip_eval", False)):
        for path in sorted(out_dir.glob("r*.pkl")):
            metrics = evaluate_checkpoint(path)
            evaluations.append(metrics)
            print(
                "eval  %-14s r%03d mean=%.1f"
                % (metrics["task"], metrics["round"], metrics["mean_steps"]),
                flush=True,
            )

    return {
        "task": args.task,
        "seed": int(args.seed),
        "online_head": args.online_head == "on",
        "total_steps": total_steps,
        "fit_every": fit_every,
        "eval_every": eval_every,
        "eval_from": eval_from,
        "training": log,
        "evaluations": evaluations,
        "checkpoints": [
            str(path) for path in sorted(out_dir.glob("r*.pkl"))
        ],
        "online_errors": {
            "mean_abs": float(np.mean(np.abs(online_errors))) if online_errors else 0.0,
            "last": float(online_errors[-1]) if online_errors else 0.0,
        },
        "total_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="flappy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=5000)
    parser.add_argument("--fit-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-from", type=int, default=2)
    parser.add_argument("--checkpoint-dir", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--online-head", default="on", choices=("on", "off"))
    parser.add_argument("--fast-risk", default="off", choices=("on", "off"))
    parser.add_argument("--circuit-memory", default="off", choices=("on", "off"))
    parser.add_argument("--curiosity-weight", type=float, default=0.)
    parser.add_argument("--curiosity-decay", type=float, default=1.)
    parser.add_argument("--feature-map", default="node", choices=("none", "node"))
    parser.add_argument("--node-rbf-centers", type=int, default=64)
    parser.add_argument("--node-include-edges", default="on", choices=("on", "off"))
    parser.add_argument("--node-include-input-edges", default="on", choices=("on", "off"))
    parser.add_argument("--node-include-circuit", default="on", choices=("on", "off"))
    parser.add_argument("--node-circuit-gpu", default="on", choices=("on", "off"))
    parser.add_argument("--node-select-features", default="on", choices=("on", "off"))
    parser.add_argument("--node-include-rbf", default="off", choices=("on", "off"))
    parser.add_argument("--node-normalize", default="off", choices=("on", "off"))
    parser.add_argument("--online-lr", type=float, default=1e-3)
    parser.add_argument("--online-l2", type=float, default=1e-5)
    parser.add_argument("--online-clip", type=float, default=10.0)
    parser.add_argument("--online-scale", type=float, default=0.5)
    parser.add_argument("--online-cap-abs", type=float, default=1.0)
    parser.add_argument("--online-cap-frac", type=float, default=0.05)
    parser.add_argument("--online-reset-episode", default="off", choices=("on", "off"))
    parser.add_argument("--online-gate", default="off", choices=("on", "off"))
    parser.add_argument("--online-gate-alpha", type=float, default=0.02)
    parser.add_argument("--online-gate-deadzone", type=float, default=0.01)
    parser.add_argument("--online-gate-warmup", type=int, default=64)
    parser.add_argument("--online-gate-cap-scale", type=float, default=10.0)
    parser.add_argument("--failure-replay-fraction", type=float, default=0.25)
    parser.add_argument("--value-model", default="forest")
    parser.add_argument("--quality-gate", default="on", choices=("on", "off"))
    parser.add_argument("--rules-scale", type=float, default=1.0)
    parser.add_argument("--rules-confidence", default="off", choices=("on", "off"))
    parser.add_argument("--min-streak", type=int, default=0)
    parser.add_argument("--td-refit-leaves", default="off", choices=("on", "off"))
    args = parser.parse_args()
    if not args.checkpoint_dir:
        args.checkpoint_dir = str(
            Path(__file__).resolve().parents[1] / "results" / "online_stream",
        )
    report = train_stream(args)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    print(
        "report=%s total=%.0fs"
        % (args.out or "<stdout>", report["total_seconds"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
