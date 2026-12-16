from collections import Counter
from types import SimpleNamespace
import unittest

from probes.stage_rule_horizons import HORIZONS, audit


def score(values, path, *, start=0, second_episode=None, cut=None):
    frames = []
    for i, v in enumerate(values):
        reset = second_episode is not None and i >= second_episode
        frames.append(SimpleNamespace(episode=int(reset), step=i-second_episode if reset else i,
                                      action=0, before=[0 if not i or i == second_episode else values[i-1]],
                                      after=[v], cut=i == cut))
    issued = [(None, ())] * len(frames)
    issued[start] = (SimpleNamespace(factor_id=0), [(a, [v], 0.) for a, v in path])
    bridge = SimpleNamespace(test_demand=lambda demand, x: x[:, 0] > 0)
    counts = {h: Counter() for h in HORIZONS}
    audit(frames, issued, bridge, counts, {})
    return counts


class RuleHorizonTests(unittest.TestCase):
    def test_replanning_is_not_a_failed_open_loop_prediction(self):
        rows = score([0, 1], [(0, 0), (1, 0)])
        self.assertEqual(rows[2]["changed_errors"], 1)
        self.assertEqual(rows[2]["aligned_errors"], 0)
        rows = score([0, 1], [(0, 0), (0, 0)], second_episode=1)
        self.assertEqual(rows[2]["missing"], 1)
        self.assertEqual(rows[2]["aligned"], 0)

    def test_no_source_includes_future_or_previous_episode(self):
        path = [(0, 0), (0, 0)]
        rows = score([0, 1], path, cut=0)
        self.assertEqual(rows[2]["crossed_errors"], 1)
        self.assertEqual(rows[2]["fixed"], 0)
        rows = score([0, 1, 0, 1], path, start=2, second_episode=2)
        self.assertEqual(rows[2]["unanimous"], 0)
        rows = score([1, 1, 0, 0, 1], path, start=3)
        self.assertEqual(rows[2]["fixed"], 1)
        rows = score([1, 1, 0, 0, 0], path, start=3)
        self.assertEqual(rows[2]["broken"], 1)

    def test_conflicting_historical_results_abstain(self):
        rows = score([0, 1, 0, 1], [(0, 0)], start=3)
        self.assertEqual(rows[1]["ambiguous"], 1)
        self.assertEqual(rows[1]["unanimous"], 0)

    def test_agreement_of_two_sources_can_still_break_a_good_prediction(self):
        rows = score([0, 0, 1], [(0, 1)], start=2)
        self.assertEqual(rows[1]["multiple_broken"], 1)
        self.assertEqual(rows[1]["single_broken"], 0)
