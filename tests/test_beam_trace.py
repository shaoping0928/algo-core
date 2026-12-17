"""Audit search forecasts against a tree with directly identifiable states."""
import unittest

import numpy as np

from core.arch import SequenceSearchPlanner, State
from tests.test_path_scoring import _Branches, _Values
from tests.test_search_monitor import make_monitor


class TraceWorld(_Branches):
    signal_weights = True
    signal_reference = (.5, .5)
    signal_version = 1


def plan(values, *, world=None, actions=(0, 1), depth=2, stride=1,
         aggregation="terminal", collecting=True, operations=True, sink=None, **kwargs):
    planner = SequenceSearchPlanner(
        horizon=depth, step_stride=stride, fine_steps=1, max_history=2, beam_width=2,
        value_weight=1., value_gamma=.5, value_aggregation=aggregation,
        max_horizon=kwargs.pop("max_horizon", depth), **kwargs)
    monitor = make_monitor()
    monitor.control = False
    monitor.operations = operations
    monitor.collecting = collecting
    planner.search_monitor = monitor
    planner.selected_path_sink = sink
    return planner.plan(State([1.]), world or TraceWorld(), _Values(values), None,
                        actions, np.array([5., 6.]))


class BeamTraceTests(unittest.TestCase):
    def test_equal_cost_pruning_only_counts_peers_with_selected_first_action(self):
        result = plan({100: 2., 101: 2., 110: 2., 111: 2.})
        trace = result.search_observation.trace
        self.assertEqual(trace.gamma, .5)
        self.assertEqual(trace.selected, (0, 0))
        self.assertEqual(set(trace.forecasts), {(0,), (0, 0), (0, 1)})
        kept, cut = (trace.forecasts[key] for key in ((0, 0), (0, 1)))
        self.assertEqual((kept.status, cut.status), ("kept", "cut_tie"))
        self.assertEqual((kept.ties, cut.ties), (1, 1))
        self.assertEqual((kept.rank, cut.rank), (result.cost, result.cost))
        self.assertEqual((cut.state, cut.value), ((101.,), 2.))

    def test_equal_cost_in_other_first_action_does_not_make_a_tie(self):
        # 111 scores exactly like retained 100. Its own sibling 110 is better.
        trace = plan({110: 1e-12}).search_observation.trace
        self.assertEqual(trace.selected, (1, 0))
        cut = trace.forecasts[(1, 1)]
        self.assertEqual((cut.status, cut.ties), ("cut_other", 0))
        self.assertGreater(cut.rank, trace.forecasts[(1, 0)].rank)

    def test_stride_tracks_all_physical_frames_through_beam_reordering(self):
        values = {10: .1, 11: .2, 1000: 40., 1111: 1., 111100: 12.}
        paths = []
        result = plan(values, depth=5, stride=2, sink=paths.append)
        trace = result.search_observation.trace
        self.assertEqual(trace.selected, (1, 1, 1, 0, 0))
        self.assertEqual(tuple(a for a, _, _ in paths[0]), trace.selected)
        self.assertEqual(set(trace.forecasts), {
            (1,), (1, 0), (1, 0, 0), (1, 1), (1, 1, 1),
            (1, 1, 1, 0), (1, 1, 1, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1, 1),
        })
        for key, row in trace.forecasts.items():
            position = int("1" + "".join(map(str, key)))
            self.assertEqual(row.state, (float(position),))
            self.assertEqual(row.value, values.get(position, 0.))
            if len(key) in (1, 2, 4):
                self.assertEqual((row.status, row.rank, row.ties), ("unpruned", None, 0))
            elif key == trace.selected[:len(key)]:
                self.assertEqual(row.status, "kept")
            else:
                self.assertEqual(row.status, "cut_other")

    def test_absorbing_path_excludes_padding_after_terminal_mid_stride(self):
        world = TraceWorld({100: 2.}, {100: 1.})
        trace = plan({}, world=world, depth=5, stride=2, actions=(0,),
                     aggregation="path").search_observation.trace
        self.assertEqual(trace.selected, (0, 0))
        self.assertEqual(set(trace.forecasts), {(0,), (0, 0)})
        self.assertEqual(trace.forecasts[(0, 0)].state, (100.,))

    def test_adaptive_stop_before_first_prune_has_no_future_forecasts(self):
        trace = plan({11: 1.}, depth=1, max_horizon=3, hop_steps=3, chunk_size=1,
                     adaptive_margin=0.).search_observation.trace
        self.assertEqual(trace.selected, (1,))
        self.assertEqual(set(trace.forecasts), {(1,)})
        self.assertEqual(trace.forecasts[(1,)].status, "unpruned")

    def test_only_observable_coordinates_and_no_credit_from_simulation(self):
        planner = SequenceSearchPlanner(horizon=2, step_stride=1, beam_width=2)
        monitor = make_monitor()
        monitor.control = False
        monitor.collecting = monitor.operations = True
        planner.search_monitor = monitor
        before = monitor.report()
        root = State([1., 7.], node_ids=[0, 1], observed_mask=[True, False])
        args = (root, TraceWorld(), _Values({}), None, (0, 1), np.array([5., 6.]))
        self.assertIsNone(planner.plan(*args, _shadow=True).search_observation.trace)
        chosen = planner.plan(*args)
        np.testing.assert_array_equal(chosen.states[0].vector, [10., 70.])
        forecasts = chosen.search_observation.trace.forecasts
        self.assertEqual(forecasts[(0,)].state, (10.,))
        self.assertEqual(forecasts[(0, 1)].state, (101.,))
        self.assertEqual(monitor.report(), before)
        self.assertFalse(monitor.kernel.episodes)

    def test_trace_is_read_only_and_absent_outside_collection(self):
        world = TraceWorld()
        values = {110: 2., 111: 2., 1000: 1., 1110: 9.}
        baseline = plan(values, world=world, depth=3, beam_tie_reserve=1, operations=False)
        self.assertIsNone(baseline.search_observation.trace)
        self.assertIsNone(plan(values, collecting=False).search_observation.trace)
        traced_world = TraceWorld()
        traced = plan(values, world=traced_world, depth=3, beam_tie_reserve=1)
        self.assertEqual(traced_world.widths, world.widths)
        self.assertEqual(traced_world.histories, world.histories)
        self.assertEqual(traced.actions, baseline.actions)
        self.assertEqual(traced.cost, baseline.cost)
        self.assertEqual(traced.components, baseline.components)
        trace = traced.search_observation.trace
        self.assertEqual(trace.selected, (1, 1, 0))
        self.assertEqual(trace.forecasts[(1, 0)].status, "kept")
        self.assertEqual(trace.forecasts[(1, 1)].status, "kept")
        traced.states[0].vector.fill(-1.)
        self.assertEqual(trace.forecasts[(1,)].state, (11.,))
