"""Checks for the identical-exam meta-learning evaluation."""
from unittest import TestCase

import numpy as np

from probes.self_growing.v4_learning_age import CHECKS, exam, transfer
from probes.self_growing.v4_learning_age_report import contrast, metrics


class TestLearningAge(TestCase):
    def test_measurements_do_not_train_or_change_a_core(self):
        x, y, spec = exam(81, 0)
        parent = transfer.LearningCore().clone(seed_offset=81)
        one, two = parent.clone(), parent.clone()
        a = transfer.train(one, spec["agent_seed"], x, y, mechanisms=transfer.MECHANISMS)
        b = transfer.train(two, spec["agent_seed"], x, y, mechanisms=transfer.MECHANISMS,
                           learning_curve=True)
        self.assertEqual(parent.tasks_trained, 0)
        self.assertEqual(one.to_dict(), two.to_dict())
        for key in ("final", "online", "cost", "activity", "direct", "borrowed"):
            self.assertEqual(a[key], b[key])
        for t, row in a["checkpoints"].items():
            for k, value in row.items():
                self.assertEqual(value, b["checkpoints"][t][k])

    def test_exam_identity_and_unseen_forms(self):
        examples = [exam(81, i) for i in range(4)]
        self.assertEqual(len({d["inputs"] for _, _, d in examples}), 4)
        for i, (x, y, d) in enumerate(examples):
            self.assertEqual(d, exam(81, i)[2])
            original = transfer.instance(81, 10000 + i)[1]
            self.assertEqual(np.array_equal(original, y), i < 2)
            self.assertEqual(len(set(map(tuple, x))), transfer.TRAIN + transfer.TEST)

    def test_crossing_once_does_not_count_as_sustained(self):
        trial = dict(checkpoints={str(t): dict(mae=v, borrowed=0)
                                  for t, v in zip(CHECKS, [1., .5, .05, .05, .3, .01])},
                     final=.01, online=1., cost=1., direct=0, timing={})
        result = metrics(trial)
        self.assertEqual((result["stable64"], result["passed96"], result["regressed"]), (0, 1, 1))

    def test_resample_whole_histories(self):
        a = np.zeros((2, 2))
        b = np.array([[1, -1], [0, 0]])
        d = contrast(a, b, np.array([[0, 0], [1, 1]]))
        self.assertEqual(d["ci"], [0., 0.])
        self.assertEqual((d["less"], d["greater"], d["same"]), (1, 1, 2))
