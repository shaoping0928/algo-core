"""At prediction time, does the model know the pole is leaning and does the
predicted state become painful?

The planner does not read the hazard on the real observation only: it rolls the
world model forward and scores the predicted states.  This probe follows that
chain for a controlled start: it rolls the fitted world model with a fixed
action, steps the real environment in parallel, and at every predicted state
asks the same hazard/valence readouts the search asks.  It reports prediction
error, cell support, and whether the predicted pain grows with the predicted
lean.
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


def _hazard(agent, encoded):
    mask = agent._feature_mask_table(encoded[:, :agent.obs_dim])
    return float(np.asarray(
        agent.pain_signal_batch(encoded, mask)
    ).reshape(-1)[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lag", type=int, default=0)
    parser.add_argument("--cap", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--action", type=int, default=0)
    args = parser.parse_args()

    base = make_cartpole_factory(lag=args.lag, cap=args.cap)
    world, agent = fit(
        args.seed, steps=args.steps, coverage=0.1, max_nodes=5000, epochs=5,
        lag=args.lag, env_factory=base,
    )
    threshold = float(base(0).theta_threshold)

    for start_theta in (0.02, -0.04):
        env = base(0)
        env.state = np.asarray([0.0, 0.0, start_theta, 0.0], dtype=float)
        pred = np.asarray(env.obs(), dtype=float)
        truth = np.asarray(env.obs(), dtype=float)
        history = np.asarray([[float(args.action)]], dtype=float)
        predicted_lean, predicted_hazard, predicted_support = [], [], []
        errors = []
        print("start theta=%+.3f action=%d" % (start_theta, args.action))
        for step in range(int(args.horizon) + 1):
            encoded = _encode(agent, pred, [float(args.action)], args.lag)[None]
            _value, support, pain, _dopamine = _read(agent, encoded)
            hazard = _hazard(agent, encoded)
            predicted_lean.append(abs(float(pred[2])))
            predicted_hazard.append(hazard)
            predicted_support.append(support)
            if step % 2 == 0:
                print("  t=%2d pred_theta=%+.4f true_theta=%+.4f "
                      "err=%+.4f hazard=%.3f pain=%.3f support=%.1f"
                      % (step, pred[2], truth[2], pred[2] - truth[2],
                         hazard, pain, support))
            errors.append(float(pred[2] - truth[2]))
            if step == int(args.horizon):
                break
            pred = world.predict(pred[None], history)[0]
            truth, _r, _dead = env.step(args.action)
            truth = np.asarray(truth, dtype=float)
            if env.dead:
                print("  real episode died at t=%d theta=%+.4f"
                      % (step + 1, truth[2]))
                break
        lean = np.asarray(predicted_lean)
        hazard = np.asarray(predicted_hazard)
        support = np.asarray(predicted_support)
        if lean.size > 2 and lean.std() > 1e-9 and hazard.std() > 1e-9:
            corr = float(np.corrcoef(lean, hazard)[0, 1])
        else:
            corr = float("nan")
        print("  prediction rmse(theta)=%.4f  corr(|pred theta|, hazard)=%.3f"
              % (float(np.sqrt(np.mean(np.square(errors)))), corr))
        print("  support>0=%d/%d  hazards=%s"
              % (int(np.sum(support > 0)), len(support),
                 [round(float(v), 2) for v in hazard]))


if __name__ == "__main__":
    main()
