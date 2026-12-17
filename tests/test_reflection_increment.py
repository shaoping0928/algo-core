import unittest
from dataclasses import replace
from itertools import permutations
from statistics import mean

from core.arch import SearchMonitorConfig
from core.arch.search_monitor import ACTION, OFF, STATE
from core.arch.search_reflection import SearchReflection, _incremental_scores
from core.arch.transition_kernel import TransitionKernel
from probes.reflection_increment_probe import episode_metrics
from probes.reflection_support_probe import validation_boxes
from tests.test_search_monitor_integration import make_system


class IncrementalReflectionTests(unittest.TestCase):
    def test_stale_proposal_cancels_only_its_own_trial(self):
        router = SearchReflection(TransitionKernel(), incremental=True)
        heads = ((.5,), (.1,))
        proposal = router.propose(heads, router.context)
        stale = replace(proposal, baselines=((0., 0.), (0., 1.)))
        with self.assertRaisesRegex(RuntimeError, "changed"):
            router.open_trial(heads, stale)
        self.assertTrue(all(model.pending is None for model in router.learners.values()))
        router.open_trial(heads, proposal)
        with self.assertRaisesRegex(RuntimeError, "previous"):
            router.open_trial(heads, proposal)
        self.assertTrue(all(model.pending is not None for model in router.learners.values()))
        router.cancel()

    def test_baseline_is_not_a_verified_prediction(self):
        prior = (.1, .2)
        self.assertEqual(_incremental_scores(prior, (None, None), prior), (0., 0.))
        # A verified select rule can return its baseline branch.
        self.assertEqual(_incremental_scores(prior, ("select", "select"), prior), (0., 0.))
        self.assertEqual(_incremental_scores((.3, -.1), ("a", "b"), prior), (.3, 0.))
        self.assertEqual(_incremental_scores((.3, .2), ("a", None), prior), (.3, 0.))
        self.assertEqual(_incremental_scores((.25, .5), ("a", "b"), prior), (.25, .75))

    def test_gain_prior_is_causal_and_increment_is_not_paid_twice(self):
        kernel = TransitionKernel()
        router = SearchReflection(kernel, incremental=True)
        for t in range(50):
            delta = .25 if t % 2 == 0 else -.25
            heads = ((delta,), (0.,))
            proposal = router.propose(heads, router.context)
            self.assertEqual(proposal.baselines[0][0], .5 if t else 0.)
            self.assertAlmostEqual(proposal.baselines[0][1], .25 / t if t % 2 else 0.)
            if t < 48:
                self.assertEqual(proposal.modes, (OFF, OFF))
            else:
                self.assertEqual(proposal.modes, (ACTION if t == 48 else OFF, OFF))
                self.assertEqual(proposal.estimates[0], (.5, delta))
                self.assertEqual(proposal.expressions[0], (None, "copy(x0)"))
            router.open_trial(heads, proposal)
            fact = dict(version=1, action=0, reflection=vars(proposal),
                        reward=dict(state_improvement=.5, action_improvement=delta),
                        done=dict(state_improvement=0., action_improvement=0.))
            router.observe((0, t), fact)
        self.assertEqual(router.learners["reward", ACTION].history[-1].actual, -.25)
        self.assertEqual(kernel.stats("reflection.reward").gain_sum, .75)
        self.assertEqual(kernel.stats("reflection.control").feedback_count, 0)

    def test_validation_range_uses_only_the_two_post_proposal_windows(self):
        from types import SimpleNamespace
        from core.arch.search_reflection import _FIELDS
        rule = SimpleNamespace(status="active", rule_id="r", metadata={"born": 1})
        learner = SimpleNamespace(library=SimpleNamespace(macro_rules=lambda: [rule]), window=2,
                                  expressions={"r": ("add", ("copy", "x0"), ("mul", 3., "x8"))})
        history = [dict(reward=dict.fromkeys(_FIELDS, x), reflection=dict(context=(2*x,)))
                   for x in (99., 4., 2., 6., 3., -10.)]
        self.assertEqual(validation_boxes(learner, history, "reward"),
                         {"r": {0: (2., 6.), 8: (4., 12.)}})

    def test_budget_limits_only_discovery_and_freezes_during_evaluation(self):
        with self.assertRaises(ValueError):
            SearchMonitorConfig(reflection_incremental=True)
        for bad in (0, True, 5, 1.25):
            with self.assertRaises(ValueError):
                SearchMonitorConfig(reflection=True, reflection_budget=bad)
        system = make_system(SearchMonitorConfig(reflection=True, reflection_incremental=True,
                                                 reflection_budget=2))
        system.fit(system.collect_round(64))
        rows = system.collect_round(96)
        router = system.planner.search_monitor.reflection
        self.assertEqual([r.clock for r in router.learners.values()], [96] * 4)
        before = router.report()
        selected = sum(target["selected"] for target in before["discovery"].values())
        self.assertGreater(selected, 0)
        self.assertLessEqual(selected, 12)
        stored = system.experience_tree.frames[-1].search_feedback["reflection"]
        self.assertEqual(stored, rows[-1].info["search_feedback"]["reflection"])
        system.evaluate(worlds=2)
        self.assertEqual(router.report(), before)

    def test_within_episode_expectation_matches_all_permutations(self):
        labels = ((-.4, .2), (.2, -.1), (.1, .7))
        modes = (OFF, STATE, ACTION)

        def score(choices):
            return mean((0., s, s + d)[m] for (s, d), m in zip(labels, choices))

        samples = [(s, d, m, d) for (s, d), m in zip(labels, modes)]
        metrics = episode_metrics(samples)
        shuffled = mean(score(order) for order in permutations(modes))
        self.assertAlmostEqual(metrics["conditional_gain"], score(modes) - shuffled)
        self.assertGreater(metrics["delta_vs_frozen"], 0)
        constant = episode_metrics([(s, d, ACTION, .1) for s, d in labels])
        self.assertAlmostEqual(constant["conditional_gain"], 0.)
        self.assertAlmostEqual(constant["delta_vs_frozen"], 0.)
