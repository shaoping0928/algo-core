import unittest

import numpy as np

from stage_continuation_value import StageContinuationValue


class StageContinuationValueTests(unittest.TestCase):
    def test_lookahead_uses_later_feedback_and_terminal_is_absorbing(self):
        # Leaves 0 and 1 have equal immediate feedback. Only 0 reliably reaches
        # a state with more feedback next, while 1 terminates.
        counts = np.array([[0, 0, 1000, 0], [0, 0, 0, 1000],
                           [0, 0, 1000, 0], [0, 0, 0, 0]])
        value = StageContinuationValue().fit(
            [0, 0, 1, 2], counts, [0, 0, 1000, 0],
            steps=4, shrinkage=1.0, terminal=3,
        )
        self.assertAlmostEqual(value.interval_value[0], value.interval_value[1])
        self.assertGreater(value.value[0], value.value[1])
        self.assertEqual(value.value[3], 0.0)
        self.assertGreater(value.value[2], value.value[0])
