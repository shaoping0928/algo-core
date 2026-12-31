"""Trace actual V4 planner outputs and replay the same world after a single intervention."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from core.arch import connect_world
from core.legacy.env.flappy import Flappy, GAP, BIRD_X
from core.self_growing.v4 import UnifiedControlAgent, UnifiedControlConfig

OUT = Path("results/self_growing/v4_flappy_failure_trace.json")


def train():
    agent = UnifiedControlAgent(
        obs_dim=6, action_space=(0, 1), config=UnifiedControlConfig(
            horizon=5, lag=0, max_rollout_seqs=32, cold_start_steps=80, enable_self_meta=True, seed=0),
        stream="v4_flappy_self_meta_0")
    env = connect_world(Flappy(seed=0, max_t=500))
    learner, g = agent.agent, agent.agent.graph
    history, changes, labels = [], [], []
    settle = learner.settle

    def status():
        return {key: n.status for bank in (g.nodes, g.memory.policies)
                for key, n in bank.items() if n.target_port == "pain"}

    def observe(frozen, targets, *args, **kwargs):
        prev = status()
        report = settle(frozen, targets, *args, **kwargs)
        now = status()
        if "pain" in targets:
            labels.append((frozen.step, targets["pain"], float(g.port_mean["pain"])))
        if prev != now:
            review = frozen.review
            changes.append(dict(
                step=frozen.step, frame=agent.total_steps, episode=agent._episodes_seen,
                prev=prev, now=now, review=(review.operation, review.entity, review.vote) if review else None,
                edits=report.get("edits", {}).get("pain"), target=targets.get("pain"),
                **{key: report.get(key) for key in ("promoted", "rejected", "demoted", "woken")},
                stats={n: dict(live=g.nodes[n].live_uses, gain=g.nodes[n].live_gain_sum,
                               shadow=g.nodes[n].shadow_trials, trials=g.nodes[n].shadow_gains[-18:],
                               window=g.nodes[n].live_window_gains[-10:], loss=g.nodes[n].selection_losses[-10:])
                       for n in now if n in g.nodes}))
        return report

    learner.settle = observe
    try:
        while agent.total_steps < 5000:
            r = agent.run_episode(env, max_steps=min(500, 5000 - agent.total_steps), train=True)
            history.append(dict(
                total=agent.total_steps, pain=r["pain"], mean=g.port_mean["pain"], labels=len(labels),
                nodes=[(k, n.status) for k, n in g.nodes.items() if n.target_port == "pain"],
                memory=[(k, n.status) for k, n in g.memory.policies.items() if n.target_port == "pain"]))
    finally:
        del learner.settle
    training = dict(history=history, labels=labels, changes=changes,
                    edits=[item for item in learner.edit_history if item[1] == "pain"],
                    programs={k: n.display() for k, n in g.nodes.items() if n.target_port == "pain"})
    return agent, training


def recheck(agent):
    """Intervene on frozen clones only. Reactivation itself need not win authority."""
    comparisons = {}
    dormant = tuple(agent.agent.graph.dormant_nodes("pain"))
    groups = [()] + [(nid,) for nid in dormant]
    if len(dormant) > 1:
        groups.append(dormant)
    for group in groups:
        clone = deepcopy(agent)
        for nid in group:
            clone.agent.kernel.reactivate(clone.agent.graph.nodes[nid])
        _, chain, chosen = clone._select_rollout_nodes()
        original = clone._rollout_port
        pain = []

        def readout(name, *args, **kwargs):
            value = original(name, *args, **kwargs)
            if name == "pain":
                pain.append(value.clip(0., 2.))
            return value

        clone._rollout_port = readout
        rows = []
        for seed in range(9100, 9108):
            pain.clear()
            row = run(clone, seed)
            assert len(pain) == row["s2"] * clone.config.horizon
            values = np.stack(pain).reshape(row["s2"], clone.config.horizon, -1)
            widths = np.ptp(values, axis=2)
            row["varying_decisions"] = int(np.count_nonzero(np.max(widths, axis=1) > 1e-9))
            row["max_pain_spread"] = float(widths.max())
            if seed == 9100 and row["steps"] >= 72:
                assert row["steps"] == row["s2"]
                row["step72_first_pain"] = [float(values[71, 0, k]) for k in
                                            [next(i for i, s in enumerate(clone._action_seqs)
                                                  if s[0] == act) for act in (0, 1)]]
            rows.append(row)
        key = "_".join(group) + "_reactivated" if group else "original"
        comparisons[key] = dict(
            selected=chosen.get("pain"), chain=chain, rows=rows,
            decisions=sum(r["s2"] for r in rows),
            varying_decisions=sum(r["varying_decisions"] for r in rows),
            mean_steps=sum(r["steps"] for r in rows)/len(rows),
            mean_passed=sum(r["passed"] for r in rows)/len(rows))
    return comparisons


def result(env):
    px, gc = min(env.pipes, key=lambda p: abs(p[0] - BIRD_X))
    cause = "cap" if env.t == env.max_t else "alive"
    if env.y < 0. or env.y > 1.:
        cause = "bounds"
    elif abs(px - BIRD_X) < .06 and abs(env.y - gc) > GAP / 2:
        cause = "below" if env.y < gc else "above"
    return dict(steps=env.t, passed=env.passed, cause=cause, height=env.y, gap=gc,
                lower=gc-GAP/2, upper=gc+GAP/2, dx=px-BIRD_X)


def run(agent, seed, force=None, limit=2000):
    world = Flappy(seed=seed, max_t=2000)
    choose = agent.choose_action
    if force is not None:
        def flip(*args, **kwargs):
            action, *rest = choose(*args, **kwargs)
            return (1 - action if world.t+1 == force else action, *rest)
        agent.choose_action = flip
    try:
        r = agent.run_episode(connect_world(world), max_steps=limit, train=False)
        return dict(seed=seed, **result(world), s2=r["system2_steps"])
    finally:
        if force is not None:
            del agent.choose_action


def detail(agent, seed):
    dyn, port = agent._step_dynamics_batch, agent._rollout_port
    states, pain = [], []

    def dynamics(*args, **kwargs):
        value, cost = dyn(*args, **kwargs)
        states.append(value.copy())
        return value, cost

    def readout(name, *args, **kwargs):
        value = port(name, *args, **kwargs)
        if name == "pain":
            pain.append(value.clip(0., 2.))
        return value

    agent._step_dynamics_batch, agent._rollout_port = dynamics, readout
    try:
        original = run(agent, seed)
    finally:
        del agent._step_dynamics_batch, agent._rollout_port
    seq = np.asarray(agent._action_seqs, dtype=int)
    horizon = seq.shape[1]
    sd = np.sqrt(np.maximum(agent._obs_m2 / agent._obs_count, .01))
    chosen = agent._select_rollout_nodes()[2]
    kernel = agent.agent.kernel
    coeff = .002 if "pain" in chosen or kernel.readable_policies("pain") else .02
    world = Flappy(seed=seed, max_t=2000)
    world.reset()
    frames = []
    for i, event in enumerate(agent.last_episode_trace):
        plan = event["plan"]
        assert plan is not None and plan.leaf_value is None
        sl = slice(i*horizon, (i+1)*horizon)
        predicted = np.stack(states[sl])
        risk = np.stack(pain[sl])
        soft = coeff * np.mean((((predicted-agent._obs_mean)/sd)*agent._ctrl_mask)**2, axis=2)
        weights = agent.config.risk_discount ** np.arange(horizon)
        costs = weights @ (risk + soft)
        best = {}
        for action, score in plan.risk_by_action:
            indices = np.flatnonzero(seq[:, 0] == action)
            b = indices[np.argmin(costs[indices])]
            assert np.isclose(costs[b], score), (costs[b], score)
            best[action] = dict(score=score, pain=float(weights @ risk[:, b]),
                                state_cost=float(weights @ soft[:, b]), sequence=seq[b].tolist(),
                                next_obs=predicted[0, b].tolist(), first_pain=float(risk[0,b]),
                                final_obs=predicted[-1,b].tolist())
        obs = world.obs()
        alive = [0, 0]
        if i >= original["steps"] - horizon:
            for actions in seq:
                branch = deepcopy(world)
                for action in actions:
                    branch.step(int(action))
                    if branch.dead:
                        break
                alive[actions[0]] += int(not branch.dead)
        action = event["action"]
        actual, _, done = world.step(action)
        frames.append(dict(step=i+1, action=action, obs=obs.tolist(), actual=actual.tolist(),
                           actual_pain=event["pain"], best=best, used=plan.used,
                           survivors_at_horizon=alive if i >= original["steps"] - horizon else None))
    assert world.dead and original["steps"] == world.t
    return frames


def summarize(data):
    """Offline verification only. Hidden geometry never feeds the controller."""
    frames = data["frames"]
    env = Flappy(seed=data["seed"], max_t=2000)
    env.reset()
    errors = []
    for row in frames:
        assert np.array_equal(row["obs"], env.obs())
        if row["survivors_at_horizon"] is not None:
            for branch in row["best"].values():
                replay = deepcopy(env)
                for action in branch["sequence"]:
                    replay.step(action)
                    if replay.dead:
                        break
                branch["actual_plan_end"] = result(replay)
        actual, _, _ = env.step(row["action"])
        assert np.array_equal(row["actual"], actual)
        branch = next(b for b in row["best"].values() if b["sequence"][0] == row["action"])
        errors.append(np.abs(actual - branch["next_obs"]))
    data["summary"] = dict(
        training_seed=0, training_cap=500, evaluation_cap=2000,
        mean_steps=float(np.mean([e["steps"] for e in data["episodes"]])),
        mean_passed=float(np.mean([e["passed"] for e in data["episodes"]])),
        one_step_mae_by_dimension=np.mean(errors, axis=0).tolist(),
        max_absolute_error=float(np.max(errors)),
        intervention_cap=125, intervention_step_origin=1,
        survival_counts="Real five-step survivors out of 16 sequences per first action [0, 1]",
        score_parts="Discounted pain plus normalized state penalty. Lower is preferred.")
    if "training" in data:
        training = data["training"]
        mean = 0.
        for i, (_, value, recorded) in enumerate(training["labels"], 1):
            alpha = max(1/i, .05)
            mean = (1-alpha)*mean + alpha*value
            assert np.isclose(mean, recorded)
        transitions = Counter()
        for e in training["changes"]:
            for key in e["prev"].keys() | e["now"].keys():
                start, end = e["prev"].get(key), e["now"].get(key)
                if start != end:
                    transitions[f"{key[0]}:{start}->{end}"] += 1
        data["summary"]["transitions"] = dict(sorted(transitions.items()))
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                              default=lambda v: v.item()), encoding="utf8")


def diagnose(agent, training):
    _, _, chosen = agent._select_rollout_nodes()
    g = agent.agent.graph
    meta = dict(chosen=chosen, programs={n: node.display() for n, node in g.active_nodes().items()},
                memories={n: p.format() for n, p in agent.agent.kernel.readable_policies().items()},
                means=g.port_mean, mask=agent._ctrl_mask.tolist(), center=agent._obs_mean.tolist(),
                reward=agent._learn_reward, training_steps=agent.total_steps)
    print("metadata", meta, flush=True)
    episodes = [run(agent, seed) for seed in range(9100, 9108)]
    print("episodes", episodes, flush=True)
    frames = detail(agent, 9100)
    flips = []
    # Replay real controller decisions, changing only the indicated action.
    for step in range(len(frames), max(0, len(frames)-25), -1):
        alternate = run(agent, 9100, force=step, limit=125)
        flips.append(dict(flip=step, **alternate))
        if alternate["passed"]:
            break
    print("flips", flips, flush=True)
    out = dict(meta=meta, episodes=episodes, seed=9100, frames=frames, flips=flips,
               training=training, recheck=recheck(agent))
    summarize(out)


if __name__ == "__main__":
    diagnose(*train())
