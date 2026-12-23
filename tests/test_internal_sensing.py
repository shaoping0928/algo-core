"""Internal completion signals and their boundary with the decision table."""
import unittest

from core.arch.internal_sensing import InternalSensing, select_sensing
from core.arch.sequential_decision import SequentialDecisionPolicy


class InternalSensingTests(unittest.TestCase):
    def test_unread_zero_and_missing_are_distinct(self):
        sensor = InternalSensing(2, .1)
        self.assertEqual(sensor.project(sensor.values)[:3], (0, 0, 0))
        sensor.complete(0., slot=0)
        sensor.complete(None, slot=1)
        self.assertEqual(sensor.project(sensor.values)[:6], (1, 1, 0, 1, 0, 0))
        self.assertEqual(sensor.values["read.0.value"], 0.)
        for name in ("read.1.value", "value", "change"):
            self.assertNotIn(name, sensor.values)
        self.assertEqual(sensor.values["valid"], 0.)

    def test_slots_survive_compute_but_pulses_follow_last_operation(self):
        sensor = InternalSensing(2, .25)
        sensor.complete(-2., slot=1)
        sensor.complete(1., slot=0)
        v = sensor.values
        self.assertEqual((v["pulse.read"], v["pulse.compute"]), (1., 0.))
        self.assertEqual(sensor.project(v)[-2:], (-1, 1))
        sensor.complete(3.)
        self.assertEqual((v["pulse.read"], v["pulse.compute"]), (0., 1.))
        self.assertEqual((v["read.0.value"], v["read.1.value"], v["value"]), (1., -2., 3.))
        for value, slot in ((4., 1), (float("inf"), None)):
            with self.assertRaises(ValueError):
                sensor.complete(value, slot=slot)
        self.assertEqual((v["clock"], v["cost"]), (3., .75))

    def test_settlement_preserves_raw_inputs_outside_discrete_key(self):
        names = InternalSensing.features(1)
        policy = SequentialDecisionPolicy(names, ("read",), seed=0)
        policy.bank.register_internal_inputs(InternalSensing.inputs(1))
        sensor = InternalSensing(1, policy.cost)

        def observe():
            return sensor.observe((), policy.bank, names), {"read": ()} if not sensor.tick else {}

        def execute(action):
            sensor.complete(3.125, slot=0)
            return (3.125,)

        trace = policy.run(observe, execute, budget=1, learn=True)
        sensor.complete(-8.)  # Later events cannot change issued snapshots.
        first, last = policy.settle(trace, 1.)
        self.assertNotIn("value", policy.bank.input_values(first.state))
        self.assertEqual(policy.bank.input_values(first.next_state)["value"], 3.125)
        self.assertIs(first.next_state, last.state)
        self.assertEqual(last.state.vector.tolist()[:3], [1., 1., 1.])
        self.assertNotIn(3.125, last.state.vector)

    def test_specialization_requires_opposite_utilities_in_both_windows(self):
        features = InternalSensing.features(1)
        positive = [((1, 1, 1, 1, 0), 1.)] * 4
        negative = [((1, 1, -1, -1, 0), -.5)] * 4
        window = positive + negative
        self.assertEqual(select_sensing(features, window * 2, len(window)),
                         ("slot.0.seen", "slot.0.valid", "slot.0.sign"))
        for other in (positive, positive + negative[:1], [(r, -g) for r, g in window]):
            self.assertEqual(select_sensing(features, window + other, len(window)), ())
        helpful = [(r, abs(g)) for r, g in window]
        self.assertEqual(select_sensing(features, helpful * 2, len(window)), ())
