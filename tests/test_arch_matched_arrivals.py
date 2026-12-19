import unittest

from core.arch.stage_bridge import PassageCredit, StageBridge, StageMacroEdge
from core.arch.stage_memory import StageStep, Trajectory, build_passage_memory
from core.arch.stage_values import ArrivalValue, MatchedArrival, matched_arrivals


def path(*names, origin=None, complete=True):
    """A dash stays in the source and a bang closes with pain."""
    return Trajectory(tuple(
        StageStep(
            ((0, 0.),), () if name in ("-", "!") else (name,),
            "terminal" if complete and i == len(names) - 1 else "commit",
            pain=float(name == "!"),
        )
        for i, name in enumerate(names)
    ), origin)


def compare(paths, returns, minimum=1):
    admitted = {name: 1. for p in paths for step in p.steps for name in step.signals}
    return matched_arrivals(build_passage_memory(paths, admitted, (0,)), paths, returns, minimum)


class MatchedArrivalTests(unittest.TestCase):
    def test_late_crossing_uses_same_source_and_age_and_excludes_current_failure(self):
        matches = compare(
            (path("-", "x"), path("-", "y"), path("z", "y"), path("-", "!")),
            ([500., 7.], [900., 4.], [12., 1000.], [0., -100.]),
        )
        self.assertEqual(matches["start", "x"], MatchedArrival(3., 1, 1, True))
        self.assertEqual(matches["start", "y"], MatchedArrival(-3., 1, 1, False))
        self.assertEqual(matches["z", "y"], MatchedArrival(0., 0, 0, False))

    def test_later_success_can_be_a_peer_before_reaching_the_target(self):
        matches = compare(
            (path("x"), path("-", "x"), path("-", "-", "x")),
            ([6.], [3., 5.], [1., 3., 7.]),
        )
        # Gaps at elapsed steps 0 and 1 are 4 and 2. The last crossing has
        # no remaining peer, so it contributes neither a vote nor support.
        self.assertEqual(matches["start", "x"], MatchedArrival(3., 2, 2, True))

    def test_survival_alone_and_unfinished_episodes_cannot_supply_a_guard(self):
        matches = compare(
            (path("x"), path("!"), path("y", complete=False)),
            ([5.], [-10.], [-20.]),
        )
        self.assertEqual(matches, {("start", "x"): MatchedArrival(0., 0, 0, False)})

    def test_same_episode_never_controls_its_own_crossing_and_only_votes_once(self):
        # Repeated visits to x at age 0 in the first episode. Its competing
        # exit y must not leak into the control mean for x -> x.
        matches = compare(
            (path("x", "x", "x", "y"), path("x", "x"), path("x", "z")),
            ([0., 9., 7., 500.], [0., 6.], [0., 3.]), minimum=2,
        )
        self.assertEqual(matches["x", "x"], MatchedArrival(4., 2, 1, False))

    def test_distinct_episodes_required_on_both_sides_even_with_aliased_views(self):
        a = path("x", origin=(10, 0))
        b = path("y", origin=(11, 0))
        matches = compare((a, a, b, b), ([5.], [5.], [2.], [2.]), minimum=2)
        self.assertEqual(matches["start", "x"], MatchedArrival(3., 1, 1, False))
        matches = compare((a, b, path("y")), ([5.], [2.], [2.]), minimum=2)
        self.assertEqual(matches["start", "x"], MatchedArrival(3., 1, 2, False))

    def test_clipped_first_passage_has_unknown_age_until_a_real_cut(self):
        matches = compare(
            (path("x", "y", origin=(7, 100)), path("x", "z"), path("x", "z")),
            ([500., 4.], [1., 2.], [1., 2.]),
        )
        self.assertEqual(matches["start", "x"], MatchedArrival(0., 0, 0, False))
        self.assertEqual(matches["x", "y"], MatchedArrival(2., 1, 2, True))

    def test_a_tie_is_not_authorized_and_bad_return_alignment_fails(self):
        episodes = (path("x"), path("y"))
        self.assertFalse(compare(episodes, ([1.], [1.]))["start", "x"].eligible)
        for returns in (([1.],), ([2.], []), ([float("nan")], [1.])):
            with self.assertRaises(ValueError):
                compare(episodes, returns)

    def test_validated_guard_caps_same_source_price_without_rewarding_a_different_source(self):
        bridge = StageBridge(guard_stage_return=True, value_mode="validated",
                             split_credit=True, min_support=2, bonus_scale=.25)
        bridge._obs_dim = bridge._ext_dim = 1
        bridge._arrival_stats = {"x": (10, -1.)}
        bridge._matched_arrivals = compare(
            (path("x"), path("x"), path("other", "x"), path("other", "x"),
             path("other", "z"), path("other", "z")),
            ([3.], [3.], [1., 0.], [1., 0.], [1., 3.], [1., 3.]), minimum=2,
        )
        for source in ("start", "other"):
            bridge._stage_edges[source] = [
                StageMacroEdge(source, "x", 0, .5, True, 10., .5, 4, source_support=8,
                               safe_support=4, arrival=ArrivalValue(4, 10., 10.)),
            ]
            bridge._current_stage = source
            bridge.demand = bridge.plan_stage(source)
            self.assertIsNotNone(bridge.demand)
            self.assertEqual(bridge.demand_price(), 0.)  # Independent route credit is required.
            bridge.passage_credit[bridge.return_key()] = PassageCredit(4, 4, 4)
            self.assertAlmostEqual(bridge.demand_price(), .125 if source == "start" else 0.)
            bridge.guard_stage_return = False
            self.assertAlmostEqual(bridge.demand_price(), .625)
            bridge.guard_stage_return = True


if __name__ == "__main__":
    unittest.main()
