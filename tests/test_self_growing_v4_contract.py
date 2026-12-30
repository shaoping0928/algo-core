from pathlib import Path
import tempfile
import unittest

from core.self_growing.v4 import (
    OutcomeContract,
    StandardOutcomeContract,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)
from core.self_growing.v4.checkpoint import _dec_meta_control, _enc_meta_control
from core.self_growing.v4.metacontrol import MetaControlAgent


class SquaredBoundedContract(OutcomeContract):
    def bounded(self, port: str, value: float) -> float:
        return min(1.0, max(-1.0, float(value)))

    def loss(self, port: str, target: float, prediction: float) -> float:
        return (float(target) - self.bounded(port, prediction)) ** 2


class OutcomeContractTests(unittest.TestCase):
    def test_checkpoint_preserves_explicit_contract_separately_from_config(self):
        config = UnifiedKernelConfig(probability_ports=("y",), trial_cost=0.02)
        contract = StandardOutcomeContract(("p",), (("y", -2., 3.),))
        agent = UnifiedSelfGrowingAgent(["x"], ("p", "y"), kernel_config=config,
                                        outcome_contract=contract)
        agent.settle(agent.predict([0.]), {"p": 0., "y": 6.}, allow_edits=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = agent.save(Path(tmp) / "agent.json")
            restored = UnifiedSelfGrowingAgent.load(path)
        self.assertEqual(restored.kernel.config, config)
        self.assertEqual(restored.kernel.contract, contract)
        self.assertEqual(restored.kernel._selection_loss("p", 1., .25), .5625)
        self.assertEqual(restored.kernel.bounded("y", 6.), 3.)
        self.assertEqual(restored.kernel.bounded("y", -5.), -2.)
        results = []
        for a in (agent, restored):
            frame = a.predict([.5])
            result = a.settle(frame, {"p": 1., "y": -1.}, allow_edits=False)
            results.append((dict(frame.formal_preds), result["formal_errs"]))
        self.assertEqual(results[0], results[1])

    def test_empty_override_takes_precedence_over_probability_defaults(self):
        config = UnifiedKernelConfig(probability_ports=("y",))
        agent = UnifiedSelfGrowingAgent(["x"], kernel_config=config,
                                        outcome_contract=StandardOutcomeContract())
        with tempfile.TemporaryDirectory() as tmp:
            restored = UnifiedSelfGrowingAgent.load(agent.save(Path(tmp) / "agent.json"))
        self.assertFalse(restored.kernel.is_probability_port("y"))
        self.assertEqual(restored.kernel.bounded("y", 2.), 2.)

    def test_checkpoint_rejects_custom_contract_even_if_derived_from_standard(self):
        class CustomLoss(StandardOutcomeContract):
            def loss(self, port, target, prediction):
                return (target - prediction) ** 2

        with tempfile.TemporaryDirectory() as tmp:
            for contract in (CustomLoss(), SquaredBoundedContract()):
                agent = UnifiedSelfGrowingAgent(["x"], outcome_contract=contract)
                with self.assertRaisesRegex(ValueError, "custom outcome contracts"):
                    agent.save(Path(tmp) / "agent.json")

    def test_legacy_meta_bounds_restore_the_effective_contract(self):
        record = _enc_meta_control(MetaControlAgent())
        data = record["meta_agent"]["kernel"]
        self.assertNotIn("outcome_contract", data)
        bounds = data["config"].pop("output_bounds")
        restored = _dec_meta_control(record).meta_agent.kernel
        self.assertEqual(restored.config.output_bounds, bounds)
        self.assertEqual(restored.contract.output_bounds, bounds)
        self.assertEqual(restored.bounded("meta_voc", 1e6), bounds[0][2])
        data["outcome_contract"] = {"probability_ports": ()}
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint outcome contract"):
            _dec_meta_control(record)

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
