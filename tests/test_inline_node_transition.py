"""Unit tests for InlineNodeTransitionModel and opt-in evaluator wiring."""
from __future__ import annotations

import unittest
import numpy as np


class InlineNodeTransitionTests(unittest.TestCase):
    def test_inline_node_model_learns_symmetric_value_gradient_and_transition(self):
        from inline_node_transition import InlineNodeTransitionModel, make_inline_node_stage_value

        rng = np.random.default_rng(7)
        rows = []
        for ep in range(8):
            x = -0.5 + 0.1 * ep
            for t in range(15):
                act = int(rng.integers(0, 2))
                nxt_x = x + (0.1 if act == 1 else -0.1)
                dop = max(0.0, 1.0 - x * x)
                pain = min(1.0, abs(x) * 0.5)
                rows.append(dict(
                    obs=np.asarray([x, 0.0], dtype=float),
                    next_obs=np.asarray([nxt_x, 0.0], dtype=float),
                    history=np.asarray([float(act)], dtype=float),
                    signals=(float(dop), float(pain)),
                    done=(t == 14),
                    episode=ep,
                ))
                x = nxt_x

        model = InlineNodeTransitionModel(obs_dim=2, n_actions=2, scales=np.array([1.0, 1.0])).fit(rows)
        _, v_center = model.predict_state_nodes(np.asarray([[0.0, 0.0]]))
        _, v_edge = model.predict_state_nodes(np.asarray([[1.2, 0.0]]))
        self.assertGreater(float(v_center[0]), float(v_edge[0]))

        cb = make_inline_node_stage_value(model, pain_weight=0.0, value_weight=0.5)
        penalties = cb(np.asarray([[0.0, 0.0], [1.2, 0.0]]), np.asarray([[0], [1]]))
        self.assertEqual(penalties.shape, (2,))
        self.assertTrue(np.isfinite(penalties).all())
        self.assertLess(float(penalties[0]), float(penalties[1]))

    def test_run_seed_default_unchanged_and_opt_in_inline_smoke(self):
        from evaluator import run_seed

        base = run_seed(dict(
            env="cartpole", seed=100, steps=400, epochs=2,
            max_nodes=500, coverage=0.1, cap=80, lag=0,
            horizon=6, eval_seeds=[200], eval_episodes=1,
        ))
        base2 = run_seed(dict(
            env="cartpole", seed=100, steps=400, epochs=2,
            max_nodes=500, coverage=0.1, cap=80, lag=0,
            horizon=6, eval_seeds=[200], eval_episodes=1,
            inline_node_transition=False,
        ))
        self.assertEqual(base["evals"][0]["frames"], base2["evals"][0]["frames"])

        opt = run_seed(dict(
            env="cartpole", seed=100, steps=400, epochs=2,
            max_nodes=500, coverage=0.1, cap=80, lag=0,
            horizon=6, eval_seeds=[200], eval_episodes=1,
            inline_node_transition=True,
        ))
        self.assertGreater(opt["evals"][0]["frames"], 0)


if __name__ == "__main__":
    unittest.main()
