"""Does the fitted model know how the pole falls, and does pain grow with it?

Fits a base CartPole model (full observation, no action delay), then reads two
things without changing the agent:

  - the one-step world model along a theta scan: does the predicted angle move
    away from vertical in the direction of the lean, and does the step grow
    with the lean?
  - the learned valence/pain readout along the same scan: does it worsen as
    the pole leans further, and where does it saturate?

The scan keeps the cart and both velocities at zero and varies only theta, so
the answer is about the pole's passive dynamics and the learned pain, not about
a particular trajectory.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

from cartpole_env import make_cartpole_factory  # noqa: E402
from trainer import fit  # noqa: E402
from value_readout_diagnosis import _encode, _read  # noqa: E402


def _state(theta, theta_dot=0.0, x=0.0, x_dot=0.0, alive=50.0):
    return np.asarray([x, x_dot, theta, theta_dot, alive], dtype=float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--alive", type=float, default=50.0)
    parser.add_argument("--points", type=int, default=17)
    parser.add_argument("--value-readout", default="cells")
    args = parser.parse_args()

    base = make_cartpole_factory(lag=args.lag, cap=args.cap)
    world, agent = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000, epochs=5,
        lag=args.lag, env_factory=base, value_readout=args.value_readout,
    )
    threshold = float(base(0).theta_threshold)
    print("theta_threshold=%.4f lag=%d" % (threshold, args.lag))

    thetas = np.linspace(-0.24, 0.24, int(args.points))
    rows = []
    for theta in thetas:
        obs = _state(theta, alive=args.alive)
        encoded = _encode(agent, obs, [0.0], args.lag)[None]
        value, support, pain, dopamine = _read(agent, encoded)
        mask = agent._feature_mask_table(encoded[:, :agent.obs_dim])
        hazard = float(np.asarray(
            agent.pain_signal_batch(encoded, mask)
        ).reshape(-1)[0])
        step = []
        for action in (0, 1):
            history = np.asarray([[float(action)]], dtype=float)
            nxt = world.predict(obs[None], history)[0]
            step.append((float(nxt[2] - theta), float(nxt[3] - 0.0)))
        rows.append((theta, step[0], step[1], pain, value, support, hazard))
        print("theta=%+.3f  dtheta_dot(a0)=%+.5f dtheta_dot(a1)=%+.5f  "
              "hazard=%.3f pain=%.3f value=%.3f support=%.1f"
              % (theta, step[0][1], step[1][1], hazard, pain, value, support))

    # The action offset dominates the absolute sign; the gravity term is the
    # theta slope, so compare each point with theta=0 for the same action.
    baseline = next(row for row in rows if abs(row[0]) < 1e-9)
    agreement = 0
    compared = 0
    for theta, d0, d1, _p, _v, _s, _h in rows:
        if abs(theta) < 1e-9:
            continue
        compared += 1
        if (np.sign(d0[1] - baseline[1][1]) == np.sign(theta)
                and np.sign(d1[1] - baseline[2][1]) == np.sign(theta)):
            agreement += 1
    lean = np.abs(thetas)
    accel = np.asarray([row[1][1] for row in rows])
    pain = np.asarray([row[3] for row in rows])
    slope = float(np.polyfit(thetas, accel, 1)[0])
    print("theta slope of dtheta_dot (per rad): %+.3f" % slope)
    print("gravity-direction agreement: %d/%d points"
          % (agreement, compared))
    print("corr(theta, dtheta_dot)=%.3f  corr(|theta|, pain)=%.3f"
          % (float(np.corrcoef(thetas, accel)[0, 1]),
             float(np.corrcoef(lean, pain)[0, 1])))

    print("real rollout pain scan (constant action, until death):")
    env = base(0)
    obs = np.asarray(env.obs(), dtype=float)
    lean_values, pain_values, hazard_values, supports = [], [], [], []
    while not env.dead and env.t < args.cap:
        encoded = _encode(agent, obs, [0.0], args.lag)[None]
        _value, support, pain, _dopamine = _read(agent, encoded)
        mask = agent._feature_mask_table(encoded[:, :agent.obs_dim])
        hazard = float(np.asarray(
            agent.pain_signal_batch(encoded, mask)
        ).reshape(-1)[0])
        lean_values.append(abs(float(obs[2])))
        pain_values.append(pain)
        hazard_values.append(hazard)
        supports.append(support)
        obs, _r, _dead = env.step(0)
        obs = np.asarray(obs, dtype=float)
    lean_values = np.asarray(lean_values)
    pain_values = np.asarray(pain_values)
    hazard_values = np.asarray(hazard_values)
    supports = np.asarray(supports)
    print("  states=%d support>0=%d mean_support=%.1f"
          % (len(lean_values), int(np.sum(supports > 0)),
             float(np.mean(supports))))
    print("  corr(|theta|, hazard)=%.3f  corr(|theta|, pain)=%.3f"
          % (float(np.corrcoef(lean_values, hazard_values)[0, 1]),
             float(np.corrcoef(lean_values, pain_values)[0, 1])))
    for low, high in ((0.0, 0.05), (0.05, 0.10), (0.10, 0.15),
                      (0.15, 0.19), (0.19, 0.30)):
        mask = (lean_values >= low) & (lean_values < high)
        if mask.any():
            print("  |theta| in [%.2f,%.2f): n=%d hazard=%.3f pain=%.3f"
                  % (low, high, int(mask.sum()),
                     float(np.mean(hazard_values[mask])),
                     float(np.mean(pain_values[mask]))))

    print("rollout from theta=+0.05, theta_dot=0, action=0:")
    obs = _state(0.05, alive=args.alive)
    for step_index in range(31):
        encoded = _encode(agent, obs, [0.0], args.lag)[None]
        _value, _support, pain, _dopamine = _read(agent, encoded)
        if step_index % 5 == 0:
            print("  t=%2d theta=%+.4f theta_dot=%+.4f pain=%.3f"
                  % (step_index, obs[2], obs[3], pain))
        history = np.asarray([[0.0]], dtype=float)
        obs = world.predict(obs[None], history)[0]
        if abs(obs[2]) > threshold:
            print("  threshold crossed at t=%d theta=%+.4f"
                  % (step_index + 1, obs[2]))
            break
    crossing = [theta for theta, d0, d1, p, v, s, h in rows if h >= 0.5]
    print("pain>=0.5 at |theta| in %s"
          % (sorted(set(round(abs(theta), 3) for theta in crossing))
             if crossing else "none"))


if __name__ == "__main__":
    main()
