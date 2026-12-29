import unittest

from core.self_growing.v4 import (
    OutcomeContract,
    StandardOutcomeContract,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)


class SquaredBoundedContract(OutcomeContract):
    def bounded(self, port: str, value: float) -> float:
        return min(1.0, max(-1.0, float(value)))

    def loss(self, port: str, target: float, prediction: float) -> float:
        return (float(target) - self.bounded(port, prediction)) ** 2


class OutcomeContractTests(unittest.TestCase):
    def test_standard_contract_matches_previous_probability_and_scalar_losses(self):
        contract = StandardOutcomeContract(probability_ports=("p",), output_bounds=(("y", -2.0, 3.0),))
        self.assertEqual(contract.bounded("p", 1.5), 1.0)
        self.assertEqual(contract.bounded("p", -0.2), 0.0)
        self.assertAlmostEqual(contract.loss("p", 1.0, 0.25), 0.5625)
        self.assertEqual(contract.bounded("y", 5.0), 3.0)
        self.assertEqual(contract.loss("y", 3.0, 5.0), 0.0)
        self.assertEqual(contract.loss("y", 3.0, -5.0), 5.0)
        self.assertTrue(contract.is_probability("p"))
        self.assertFalse(contract.is_probability("y"))

    def test_agent_uses_injected_task_contract(self):
        ag = UnifiedSelfGrowingAgent(
            ["x"],
            ("y",),
            outcome_contract=SquaredBoundedContract(),
            max_history=16,
            memory_max_slots=0,
        )
        frame = ag.predict({"x": 2.0})
        self.assertGreaterEqual(frame.formal_preds["y"], -1.0)
        self.assertLessEqual(frame.formal_preds["y"], 1.0)
        rep = ag.settle(frame, {"y": 5.0}, allow_edits=False)
        self.assertEqual(ag.kernel.contract.__class__, SquaredBoundedContract)
        self.assertEqual(ag.kernel._selection_loss("y", 5.0, 2.0), (5.0 - 1.0) ** 2)
        self.assertIn("y", rep["formal_errs"])

    def test_default_config_contract_remains_standard(self):
        ag = UnifiedSelfGrowingAgent(["x"], ("y",), kernel_config=UnifiedKernelConfig(output_bounds=(("y", -1.0, 1.0),)))
        self.assertIsInstance(ag.kernel.contract, StandardOutcomeContract)
        frame = ag.predict({"x": 0.0})
        self.assertGreaterEqual(frame.formal_preds["y"], -1.0)
        self.assertLessEqual(frame.formal_preds["y"], 1.0)


if __name__ == "__main__":
    unittest.main()
