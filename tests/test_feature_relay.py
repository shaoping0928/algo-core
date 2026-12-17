import pickle
from random import Random
import unittest

from core.arch import ConceptLink, FeaturePoint, PointerPath, PointerSearchConfig
from probes.feature_relay_probe import controller, example, interventions, train
from probes.pointer_search_probe import mount


class FeatureRelayTests(unittest.TestCase):
    def setUp(self):
        rng = Random(7)
        self.perm = rng.sample(range(5), 5)
        self.a, self.b = [[example(rng, self.perm, t) for _ in range(8)]
                          for t in (False, True)]

    def test_discovery_needs_fresh_confirmation_then_reuses_revision(self):
        model = controller()
        history = train(model, self.a[:4])
        self.assertTrue(history[0]["proposed"])
        self.assertEqual([h["verified"] > 0 for h in history], [False, False, True, True])
        self.assertEqual([h["predicted"] for h in history], [None]*3 + [self.a[3].answer])
        prior = set(model.rules.concepts.roots)
        train(model, self.b[:6])
        case = self.b[-1]
        mount(model, case.rows, case.order)
        saved = pickle.dumps(model.rules)
        result = model.forecast([case.query])
        self.assertEqual(result.value, case.answer)
        self.assertEqual(pickle.dumps(model.rules), saved)
        root = result.path.link.root
        self.assertNotIn(root, prior)
        nodes = model.rules.concepts.snapshot([root])["nodes"]
        self.assertTrue(prior.intersection(key for key, _ in nodes))
        self.assertEqual(interventions(model, [case], self.perm.index(4)),
                         dict(swap=1, collision=1, perturb=1))

    def test_inadequate_depth_and_missing_operands_abstain(self):
        for model in (controller(width=0), controller(width=4), controller(depth=1)):
            train(model, self.a[:5])
            self.assertFalse(model.rules.concepts.nodes)
        model = controller()
        train(model, self.a[:5])
        train(model, self.b[:5], block_reuse=True)
        case = self.b[-1]
        mount(model, case.rows, case.order)
        self.assertIsNone(model.predict([case.query]))

    def test_only_typed_points_can_enter_arithmetic(self):
        model = controller()
        for case in self.a:
            rows = [tuple(x.values if isinstance(x, FeaturePoint) else x for x in row)
                    for row in case.rows]
            mount(model, rows, case.order)
            model.forecast([case.query], learn=True)
            self.assertFalse(model.observe_result([case.query], case.answer).proposed)
        for args in ((), (float("nan"),), (float("inf"),)):
            with self.assertRaises(ValueError):
                FeaturePoint(args)
        with self.assertRaises(ValueError):
            PointerPath(-1, (1,), link=ConceptLink(1, "test", 2))
        with self.assertRaises(ValueError):
            PointerSearchConfig(relay_width=-1)

    def test_internal_feedback_is_factual_and_bounded(self):
        model = controller(terms=400, beam=8)
        policy = model.rules.relay_policy
        train(model, self.a[:1])
        self.assertFalse(policy.credit)
        self.assertLessEqual(len(policy.trace[0]["chosen"]), 8)
        train(model, self.a[1:3])
        self.assertEqual(policy.credit["mul"], (2, 2))
        case = self.a[3]
        mount(model, case.rows, case.order)
        saved = pickle.dumps(model.rules)
        self.assertEqual(model.forecast([case.query]).value, case.answer)
        self.assertEqual(saved, pickle.dumps(model.rules))
        model.forecast([case.query], learn=True)
        model.observe_result([case.query], -1)
        self.assertEqual(policy.credit["mul"], (1, 3))
        self.assertFalse(model.rules.concepts.roots)
        self.assertIsNone(model.predict([case.query]))

    def test_one_join_inside_longer_path_and_no_late_record(self):
        model = controller(terms=400, beam=8)
        for i, case in enumerate(self.a):
            rows = (*case.rows, ("origin", case.query))
            mount(model, rows, range(5))
            result = model.forecast(["origin"], learn=True)
            if i == 0:
                model.focus(model.group([model.tree.focus_id,
                                         model.remember_leaf(("origin", case.answer))]))
            added = model.observe_result(["origin"], case.answer).proposed
            self.assertTrue(all(path.link and path.link.hop == 2 for path in added))
        self.assertEqual(result.value, case.answer)
        self.assertEqual(len(result.trace), 3)

    def test_tentative_graph_is_a_private_copy_not_a_rebinding(self):
        from core.arch.concepts import ConceptGraph
        from core.arch.feature_relay import RelayIndex, RelayPolicy
        from core.arch.relay_control import RelayControlConfig
        config = PointerSearchConfig(
            relay_width=2, relay_beam=1,
            relay_control=RelayControlConfig(),
        )
        policy = RelayPolicy(config.relay_control)
        graph = ConceptGraph()
        root = graph.add("input", value=0)
        graph.roots = [root]
        nodes, roots = set(graph.nodes), list(graph.roots)
        index = RelayIndex({}, graph, 2, config, policy, False)
        self.assertIs(index.graph, graph)
        working = index._working_graph(())
        self.assertIsNot(index.graph, graph)
        self.assertIs(index.graph, working)
        self.assertEqual(set(graph.nodes), nodes)
        self.assertEqual(graph.roots, roots)
