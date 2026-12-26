"""An inferred edit window must not change facts, timing or validation visibility."""
import unittest

import numpy as np

from core.self_growing.v4 import ActivityConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.edits import _build_history_matrices
from core.self_growing.v4.fit_history import select_fit_history
from core.self_growing.v4.graph import HistoryFrame


def frames(errors, port="y"):
    return [HistoryFrame(i, {"x": float(i)}, {port: 1.}, {port: float(e)})
            for i, e in enumerate(errors)]


class TestFitHistory(unittest.TestCase):
    def test_opt_in_only_changes_fit_view(self):
        for opt in (False, True):
            agent = UnifiedSelfGrowingAgent(["x"], ("y",), activity_config=ActivityConfig(adaptive_history=opt))
            data = frames([0.] * 36 + [1.] * 64)
            agent.graph.history.extend(data)
            self.assertEqual(agent.editor._fit_history("y"), data[36:] if opt else data)
            self.assertEqual(agent.graph.history, data)

    def test_stride_and_tail_holdouts_are_unread_even_if_a_cut_is_found(self):
        # Track actual lookups during selection, then use the production row
        # sampler to locate every edit's validation slice on the returned view.
        reads = set()

        class Log(dict):
            def get(self, key, default=None):
                reads.add(self["index"])
                return super().get(key, default)

        for n in (46, 72, 95, 96, 97, 127, 128, 129, 177, 256):
            for boundary in (n, n // 2):
                history = [HistoryFrame(i, {"x": 0.}, {"y": 0.}, Log(index=i, y=float(i >= boundary)))
                           for i in range(n)]
                reads.clear()
                rows = select_fit_history(history, "y")
                inspected = reads.copy()
                for cap, stride, fraction in ((96, True, .75), (72, False, .75),
                                               (96, False, .75), (128, False, .70)):
                    *_, valid = _build_history_matrices(rows, "y", ["x"], max_rows=cap, stride=stride)
                    split = int(fraction * len(valid))
                    self.assertTrue(inspected)
                    self.assertLess(max(inspected), valid[split].step)

    def test_change_with_outliers_and_missing_port(self):
        for unit in (1e-6, 1., 1e6):
            residuals = np.r_[np.ones(40), -4. * np.ones(60)] * unit
            residuals[30] = 100 * unit
            residuals[44] = 0.
            y = frames(residuals)
            other = frames(np.zeros(100), "z")
            stream = [item for pair in zip(y, other) for item in pair]
            before = list(stream)
            result = select_fit_history(stream, "y")
            self.assertEqual(stream, before)
            self.assertIs(result[0], y[40])
            self.assertEqual(result, stream[80:])
            self.assertIs(select_fit_history(stream, "z"), stream)

    def test_latest_boundary_only(self):
        data = frames([0.] * 24 + [2.] * 30 + [5.] * 74)
        self.assertEqual(select_fit_history(data, "y"), data[54:])

    def test_harder_but_still_predicted_region_keeps_older_evidence(self):
        data = frames([0.] * 32 + [1.] * 96)
        for i, row in enumerate(data):
            row.targets["y"] = 10. * (-1 if i % 2 else 1)
        self.assertIs(select_fit_history(data, "y"), data)
        for row in data[32:]:
            row.residuals["y"] = 2. * row.targets["y"]
        self.assertEqual(select_fit_history(data, "y"), data[32:])

    def test_roundoff_cannot_move_a_cut(self):
        data = frames([0.] * 39 + [4e-16] + [1.] * 60)
        self.assertEqual(select_fit_history(data, "y"), data[40:])

    def test_validation_suffix_does_not_trigger_or_hide_change(self):
        rows = frames([0.] * 70 + [1.] * 30)
        self.assertIs(select_fit_history(rows, "y"), rows)
        data = frames([0.] * 54 + [1.] * 16)
        for tail in ([0.] * 30, [10.] * 30, [float("nan")] * 30):
            rows = data + frames(tail)
            self.assertIs(select_fit_history(rows, "y")[0], data[54])

    def test_insufficient_or_unsettled_data(self):
        for data in ([], frames([1.] * 15 + [2.] * 30),
                     frames([0.] * 24 + [np.nan] + [1.] * 45)):
            self.assertIs(select_fit_history(data, "y"), data)
        rows = frames([0.] * 24 + [1.] * 45)
        rows[24].residuals.clear()
        self.assertIs(select_fit_history(rows, "y"), rows)

    def test_no_cut_for_isolated_error_improvement_or_stationary_noise(self):
        for errors in ([0.] * 32 + [100.] + [0.] * 95, [1.] * 64 + [0.] * 64,
                       [1.] * 128, np.random.default_rng(123).normal(size=128)):
            data = frames(errors)
            self.assertIs(select_fit_history(data, "y"), data)
