import unittest
from dataclasses import replace

import numpy as np

from core.arch import RegisterConfig
from core.arch.concepts import ConceptGraph
from core.arch.decision_registers import DecisionRegisters
from core.arch.types import Signal, Transition
from probes.register_scope import SplitScope
from probes.register_transfer import CueControl, one_column, records, representations


class TransferTests(unittest.TestCase):
    def test_split_scope_only_redirects_write_contrast(self):
        node = DecisionRegisters(RegisterConfig(scope="node"), [(0, 0)])
        record = DecisionRegisters(RegisterConfig(scope="record"), [(0, 0)])
        a = ((0, 0, 1.),)
        q = ((0, 0, 2.),)
        node.queries = record.queries = {q}
        node.relevance[q, a[0]] = .3
        node.retention[a[0]] = .4
        record.relevance[q, a] = .7
        record.retention[a] = .8
        write = SplitScope(node, record)
        read = SplitScope(record, node)
        self.assertEqual((write.effect(a), write.effect(a, q)), (.8, .3))
        self.assertEqual((read.effect(a), read.effect(a, q)), (.4, .7))

    def test_feedback_changes_but_serial_transitions_are_identical(self):
        trials = []
        for rule in ("majority", "first", "last"):
            env = CueControl(1, "serial", rule)
            env.cue[:] = [1, 0, 0, 0, 0]
            x = [env.obs()]
            for _ in range(6):
                obs, signal, done = env.step(1)
                x.append(obs)
            self.assertTrue(done)
            trials.append((np.stack(x), signal.dopamine))
        self.assertEqual([r for _, r in trials], [0., 1., 0.])
        for x, _ in trials:
            np.testing.assert_array_equal(x, trials[0][0])

    def test_permuted_serial_prefix_shares_mean_but_not_circuit(self):
        x = np.array([[1., 0.], [0., 1.], [0., 2.], [0., 3.]])
        y = x.copy()
        y[:, 0] = [0., 0., 1., 0.]
        a, b = representations(x), representations(y)
        np.testing.assert_array_equal(a["mean"], b["mean"])
        self.assertFalse(np.array_equal(a["circuit"], b["circuit"]))

    def test_candidate_selection_cannot_use_validation_outcomes(self):
        def rows(reverse):
            data = []
            for ep, (x, y) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                data.append(Transition(np.array([x, y]), 0, np.zeros(2), Signal(), episode=ep))
                signal = Signal(done=True, dopamine=float(y if reverse else x))
                data.append(Transition(np.zeros(2), 0, np.ones(2), signal, episode=ep, step=1))
            return data
        pool = ConceptGraph()
        pool.roots = [pool.add("input", value=i) for i in (2, 3)]
        train = rows(False)
        a = one_column(pool, train, rows(False), 1e-4)
        b = one_column(pool, train, rows(True), 1e-4)
        self.assertEqual(a["selected"], pool.roots[0])
        self.assertEqual(a["selected"], b["selected"])
        self.assertLess(a["mse"], 1e-6)
        self.assertGreater(b["mse"], .4)
        with self.assertRaises(ValueError):
            list(records([replace(train[0], step=1)]))
        with self.assertRaises(ValueError):
            list(records(train[:-1]))
