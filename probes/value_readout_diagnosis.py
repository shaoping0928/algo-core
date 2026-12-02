"""Compare the value readout between the memory task and a control task.

For every state the planner can act on, this probe asks the same questions the
search asks:

  - does the value readout have support there (cells / association)?
  - does the value spread across candidate actions (i.e. can it rank them)?
  - for the memory task, does the ranking agree with the correct answer?

Diagnostic only: it reads the agent and never changes it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from evaluator import evaluate  # noqa: E402
from trainer import fit  # noqa: E402

CHAIN = dict(
    decision="chained",
    chain_chunk_size=2,
    chain_hops=3,
    chain_beam_width=4,
    chain_max_hops=5,
    chain_wide_beam_width=6,
)


def _encode(agent, obs, history, lag):
    obs = np.asarray(obs, dtype=float).reshape(-1)
    window = np.zeros(int(lag), dtype=float)
    if lag > 0:
        hist = np.asarray(history, dtype=float).reshape(-1)
        take = min(int(lag), max(hist.size - 1, 0))
        if take:
            window[int(lag) - take:] = hist[1:1 + take][::-1]
    return np.concatenate([obs, window]) / np.asarray(agent.scales, dtype=float)


def _read(agent, encoded):
    mask = agent._feature_mask_table(encoded[:, :agent.obs_dim])
    value, support = agent.feature_value_batch(
        encoded, mask, return_support=True,
    )
    pain, dopamine = agent.valence_state_batch(encoded)
    return (
        float(np.asarray(value).reshape(-1)[0]),
        float(np.asarray(support).reshape(-1)[0]),
        float(np.asarray(pain).reshape(-1)[0]),
        float(np.asarray(dopamine).reshape(-1)[0]),
    )


def _memory_case(args):
    from live_stage_memory import wrap_env_factory_with_live_memory
    from memory_env import make_memory_factory

    factory = make_memory_factory(
        cues=4, delay=3, lag=0, cap=args.cap, visible=True,
    )
    if args.memory_nodes > 0:
        factory = wrap_env_factory_with_live_memory(
            factory, recent_nodes=args.memory_nodes, threshold=2.0,
        )
    world, agent = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
        epochs=5, lag=0, env_factory=factory,
        value_readout=args.value_readout,
    )
    frames, actions, rows = evaluate(
        args.seed, world, agent, cap=args.cap, horizon=8, lag=0,
        env_seed=args.world, record=True, env_factory=factory, **CHAIN,
    )
    cues = 4
    response = [
        index for index, row in enumerate(rows)
        if abs(float(row["obs"][2 * cues]) - 4.0 / 5.0) < 1e-3
    ]
    spread, support, agree_value, agree_dopamine = [], [], 0, 0
    for index in response:
        obs = np.asarray(rows[index]["obs"], dtype=float)
        cue = int(np.argmax(obs[:cues]))
        history = np.asarray(rows[index]["history"], dtype=float)
        values, dopamines = [], []
        for action in range(cues):
            hist = history.copy()
            hist[0] = float(action)
            nxt = np.asarray(
                world.predict(obs[None], hist[None])[0], dtype=float,
            )
            _v, s, _p, d = _read(agent, _encode(agent, nxt, hist, 0)[None])
            values.append(_v)
            dopamines.append(d)
            support.append(s)
        spread.append(float(np.max(values) - np.min(values)))
        agree_value += int(int(np.argmax(values)) == cue)
        agree_dopamine += int(int(np.argmax(dopamines)) == cue)
    print("memory_visible frames=%d responses=%d live_nodes=%d"
          % (frames, len(response), args.memory_nodes))
    print("  support: mean=%.2f median=%.2f nonzero=%d/%d"
          % (np.mean(support), np.median(support),
             int(np.sum(np.asarray(support) > 0)), len(support)))
    print("  value spread across actions: mean=%.4f median=%.4f"
          % (np.mean(spread), np.median(spread)))
    print("  argmax value == cue: %d/%d ; argmax dopamine == cue: %d/%d"
          % (agree_value, len(response), agree_dopamine, len(response)))


def _control_case(args, env_name):
    from cartpole_env import make_cartpole_factory

    factory = make_cartpole_factory(lag=2, cap=500)
    world, agent = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000,
        epochs=5, lag=2, env_factory=factory,
        value_readout=args.value_readout,
    )
    frames, actions, rows = evaluate(
        args.seed, world, agent, cap=500, horizon=10, lag=2,
        env_seed=args.world, record=True, env_factory=factory,
    )
    spread, support = [], []
    for index in range(0, len(rows), 5):
        obs = np.asarray(rows[index]["obs"], dtype=float)
        history = np.asarray(rows[index]["history"], dtype=float)
        values = []
        for action in (0, 1):
            hist = history.copy()
            hist[0] = float(action)
            nxt = np.asarray(
                world.predict(obs[None], hist[None])[0], dtype=float,
            )
            _v, s, _p, _d = _read(agent, _encode(agent, nxt, hist, 2)[None])
            values.append(_v)
            support.append(s)
        spread.append(float(np.max(values) - np.min(values)))
    print("%s frames=%d samples=%d" % (env_name, frames, len(spread)))
    print("  support: mean=%.2f median=%.2f nonzero=%d/%d"
          % (np.mean(support), np.median(support),
             int(np.sum(np.asarray(support) > 0)), len(support)))
    print("  value spread across actions: mean=%.4f median=%.4f"
          % (np.mean(spread), np.median(spread)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="memory",
                        choices=("memory", "cartpole"))
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--cap", type=int, default=120)
    parser.add_argument("--world", type=int, default=200)
    parser.add_argument("--memory-nodes", type=int, default=2)
    parser.add_argument("--value-readout", default="cells")
    args = parser.parse_args()
    if args.case == "memory":
        _memory_case(args)
    else:
        _control_case(args, "cartpole")


if __name__ == "__main__":
    main()
