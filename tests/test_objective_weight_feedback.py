"""Tests for unweighted value-evidence ledger and learn_objective_weight."""
from __future__ import annotations

import unittest
import numpy as np


class ObjectiveWeightFeedbackTests(unittest.TestCase):
    def test_zero_or_insufficient_value_evidence_returns_none(self):
        from trainer import learn_objective_weight

        zero_rows = [
            dict(episode=0, ledger=(0.1 * i, 0.0))
            for i in range(20)
        ]
        self.assertIsNone(learn_objective_weight(zero_rows, min_decisions=8))

        sparse_rows = [
            dict(episode=0, ledger=(0.1 * i, -0.5 if i < 3 else 0.0))
            for i in range(20)
        ]
        self.assertIsNone(learn_objective_weight(sparse_rows, min_decisions=8))

    def test_learned_weight_is_absolute_and_positive_when_value_predicts_survival(self):
        from trainer import learn_objective_weight

        # Remaining survival decreases from 20..1 across one episode;
        # unweighted value evidence (-trust * value) is more negative early on
        # (higher value = lower cost) and rises toward 0 near termination.
        rows = [
            dict(episode=0, ledger=(0.1, -1.0 + 0.05 * i))
            for i in range(20)
        ]
        w = learn_objective_weight(rows, min_decisions=8)
        self.assertIsNotNone(w)
        self.assertGreater(float(w), 0.0)

    def test_decision_ledger_records_unweighted_value_evidence_even_at_zero_weight(self):
        from cartpole_env import make_cartpole_factory
        from substrate_nodes import decision_action
        from trainer import fit

        factory = make_cartpole_factory(lag=2, cap=100)
        world, agent = fit(
            100, steps=1200, coverage=0.1, max_nodes=1000, epochs=3, lag=2,
            env_factory=factory,
        )
        env = factory(200)
        prefix = np.zeros(2, dtype=float)

        # Record ledger at feature_value_weight=0.0 vs 0.02 vs 0.2 on same state.
        evidences = []
        for weight in (0.0, 0.02, 0.2):
            agent.feature_value_weight = weight
            ledger = []
            decision_action(
                env, world, agent, prefix, horizon=6, lag=2,
                decision="search", ledger_out=ledger,
            )
            self.assertEqual(len(ledger), 1)
            evidences.append(ledger[0][1])

        # Also check chained_shallow_result records unweighted value_evidence.
        agent.feature_value_weight = 0.0
        ledger_zero = []
        decision_action(
            env, world, agent, prefix, horizon=6, lag=2,
            decision="chained", ledger_out=ledger_zero,
        )
        self.assertEqual(len(ledger_zero), 1)
        # If the endpoint has nonzero support at 0.02, it must also be nonzero at 0.0
        # and independent of the multiplier when the same plan is chosen.
        if abs(evidences[1]) > 1e-12:
            self.assertGreater(abs(evidences[0]), 0.0)
            self.assertAlmostEqual(evidences[0], evidences[1], places=6)


if __name__ == "__main__":
    unittest.main()
