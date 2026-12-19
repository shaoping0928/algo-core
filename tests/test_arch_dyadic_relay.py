"""A compressed motion endpoint must also carry the previous drives."""
import json
import unittest

import numpy as np

from core.arch import ExperienceTree, Signal, Transition, WindowMemory
from core.arch.dyadic_relay import DyadicRelay
from core.arch.dyadic_transition import DyadicTransition
from core.arch.node_circuit import NodeCircuitField
from core.arch.nodes import Node


class RelayTests(unittest.TestCase):
    def setUp(self):
        gen = np.random.RandomState(8)
        self.tree = ExperienceTree()
        for ep in range(8):
            x = gen.normal(size=2)
            past = 0
            for t, a in enumerate(gen.choice([-2, 4], 32)):
                y = .8*x + np.array([a, past])
                self.tree.append(Transition(x, a, y, Signal(done=t == 31), ep, t))
                x, past = y, a
        self.model = DyadicTransition(history_size=3, cache_size=8)
        self.model.fit(self.tree)
        self.memory = WindowMemory(2, history=2)
        self.memory.update(np.array([1., 2.]))
        self.nodes = [Node(1, "pair", "observed", 0, 2, True)]
        self.nodes += [Node(i, "latent", "latent", i, i+1, False) for i in range(2, 6)]
        self.nodes[2].active = False
        self.circuit = NodeCircuitField(len(self.nodes))
        self.circuit.R[:] = gen.uniform(1, 6, len(self.nodes))
        self.circuit.C[:] = gen.uniform(.5, 2, len(self.nodes))
        self.coupling = gen.uniform(-.04, .04, size=(len(self.nodes),)*2)
        self.actions = tuple(gen.choice([-2, 4], 32))
        self.history = (4, -2, 4)
        self.state = np.array([1., 2., 1., 2., 3., 4.])
        self.rc = gen.normal(size=20)

    def baseline(self, state, actions, rc, coupling):
        for x in self.model.path(state[:2], self.history, actions):
            memory = self.memory.advance_window(state[None, 2:], x[None])
            state = np.concatenate((x, memory[0]))
            rc = self.circuit.advance_batch(state[None], self.nodes, rc[None], coupling)[0]
        return state, rc

    def test_window_and_coupled_rc_compose_without_writes(self):
        before = self.state.copy(), self.rc.copy(), self.memory.vector(), self.circuit.snapshot()
        record = self.model.report()
        for coupling in (None, self.coupling):
            jump = DyadicRelay(self.model, self.memory, self.circuit, self.nodes, coupling)
            for h in (1, 2, 4, 6, 8, 13, 16, 32):
                word = self.actions[:h]
                state, rc = jump.predict(self.state, self.history, word, self.rc)
                expected, raw = self.baseline(self.state, word, self.rc, coupling)
                np.testing.assert_allclose(state, expected, atol=1e-12)
                np.testing.assert_allclose(rc, raw, atol=1e-12)
                np.testing.assert_array_equal(rc[8:12], np.zeros(4))
                state[:] = rc[:] = 99.
            self.assertLessEqual(jump.report()["cached"], self.model.cache_size)
            self.assertFalse(jump.report()["control"])
            json.dumps(jump.report(), allow_nan=False)
        self.assertEqual(record, self.model.report())
        after = self.state, self.rc, self.memory.vector(), self.circuit.snapshot()
        for old, new in zip(before, after):
            np.testing.assert_array_equal(old, new)

    def test_identical_observations_different_precursors(self):
        jump = DyadicRelay(self.model, self.memory, self.circuit, self.nodes, self.coupling)
        word = self.actions[:8]
        other = self.rc.copy()
        other[0] += 8.
        a, r = jump.predict(self.state, self.history, word, self.rc)
        b, s = jump.predict(self.state, self.history, word, other)
        self.assertGreater(jump.report()["hits"], 0)
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.max(np.abs(r-s)), .01)
        np.testing.assert_allclose(s, self.baseline(self.state, word, other, self.coupling)[1],
                                   atol=1e-12)

    def test_stale_bindings_abstain(self):
        def relay():
            return DyadicRelay(self.model, self.memory, self.circuit, self.nodes, self.coupling)

        def check_invalid(jump):
            self.assertEqual(jump.report()["reason"], "version_changed")
            self.assertIsNone(jump.predict(self.state, self.history, self.actions, self.rc))

        jump = relay()
        self.nodes[1].active = False
        check_invalid(jump)
        jump = relay()
        self.circuit.C[0] += .5
        check_invalid(jump)
        jump = relay()
        self.coupling[0, 1] += .01
        check_invalid(jump)
        jump = relay()
        self.model.fit(self.tree)
        check_invalid(jump)

    def test_unavailable_motion_or_extra_slots_refuse_relay(self):
        args = self.model, self.memory, self.circuit, self.nodes
        for jump in (DyadicRelay(DyadicTransition(), *args[1:]),
                     DyadicRelay(self.model, object(), *args[2:]),
                     DyadicRelay(*args, max_width=4),
                     DyadicRelay(*args, coupling=np.eye(6)),
                     DyadicRelay(self.model, WindowMemory(2, 3), *args[2:])):
            self.assertFalse(jump.report()["supported"])
            self.assertIsNone(jump.predict(self.state, self.history, self.actions, self.rc))
        jump = DyadicRelay(*args)
        self.assertIsNone(jump.predict(np.r_[self.state, 1.], self.history, self.actions, self.rc))
        self.assertIsNone(jump.predict(self.state, self.history, [0], self.rc))
        self.assertIsNone(jump.predict(self.state, self.history, self.actions, None))
        self.assertIsNone(jump.predict(self.state, self.history, self.actions*2, self.rc))


if __name__ == "__main__":
    unittest.main()
