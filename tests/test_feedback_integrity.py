import unittest

import numpy as np

from core.arch import (
    AtomicRule, ContextFeatureConfig, ContextFeatureLibrary, ContextFeatureNode,
    ContextProfile, ContextualSymbolConfig, FeatureCompositionTransition,
    FeatureProfiler, FeatureProposalConfig, FeatureProposalEngine,
    FeatureScanTransition, FeatureValidationTransition, FunctionTransition,
    MacroRuleController, StepResult, TransitionEpisodeMiner, TransitionKernel,
    TransitionResult, TransitionSpec, TransitionState,
)
from tests.test_macro_rules import build_library, compose_rule
from tests import test_contextual_symbol as symbols
from tests import test_stage_recall as stage


class FeedbackIntegrityTests(unittest.TestCase):
    def test_shadow_cannot_win_or_credit_children(self):
        lib = build_library()
        lib.register_macro(compose_rule(status="shadow"))
        controller = MacroRuleController(lib)
        p = controller.predict(ContextProfile(context={"ctx": (1., 0.)}),
                               {"x": 3}, baseline=0, learn=True)
        self.assertEqual(p.value, 0)
        self.assertFalse(controller.settle(8).updated)
        self.assertFalse(any(e.tries for e in lib.evidence.values()))
        with self.assertRaises(ValueError):
            lib.record_outcome("compose", 1, 1.)

    def test_verified_parent_pins_child(self):
        lib = build_library()
        lib.register_macro(compose_rule())
        controller = MacroRuleController(lib)
        profile = ContextProfile(context={"ctx": (1., 0.)})
        controller.predict(profile, {"x": 3}, baseline=0, learn=True)
        controller.settle(8)
        lib.register_atomic(AtomicRule("inc", ("x",), ("y",),
                                       lambda x, ctx: StepResult({"y": 101}), version=2))
        self.assertEqual(controller.predict(profile, {"x": 3}).value, 8)
        self.assertEqual(lib.evidence_for("inc", 2).tries, 0)

    def test_fuzzy_audit_and_near_match_credit(self):
        for y in (1., .99):
            r = stage.StageRecall(stage.StageRecallConfig(
                target="observation", fuzzy=stage.FuzzyPointerConfig()), 2, stage.StageBridge())
            tree = stage.ExperienceTree()

            def put(before, action, after):
                tree.append(stage.Transition(np.array(before), action, np.array(after),
                                             stage.Signal(done=False), 0, len(tree.frames)))

            put((.98, .2), 1, (1., 1.))
            put((-1., 0.), 1, (-1., -1.))
            put((0., -1.), 0, (1., 0.))
            q = r.prepare(tree, 0, stage.State([1., 0.]), stage.demand())
            q.begin(1, [0., 0.])
            put((1., 0.), 1, (y, 1.))
            q.settle(tree.frames[-1])
            self.assertTrue(q.audit["applied"])
            self.assertEqual(q.audit["correct"], y == 1.)
            self.assertAlmostEqual(max(v.gain_sum for v in r.fuzzy_scorer.table.entries.values()), y)

    def test_temporary_version_is_not_dispatchable(self):
        k = TransitionKernel()

        def make(v):
            return FunctionTransition(TransitionSpec("x", version=v),
                                      lambda s: TransitionResult(True, s))

        k.register(make(1))
        k.run(make(2), TransitionState())
        self.assertEqual(k.get("x").spec.version, 1)
        self.assertEqual(k.stats("x", 2).attempts, 1)

    def test_context_new_order(self):
        wrapper, _, tokens = symbols.ContextualSymbolTests._system()
        wrapper.reconfigure(ContextualSymbolConfig(context=ContextFeatureConfig(orders=(1,2,3))))
        self.assertTrue(np.isfinite(wrapper.predict_stream(tokens)).all())

    def setUp(self):
        self.lib = ContextFeatureLibrary()
        self.profiler = FeatureProfiler(self.lib, list("abcd"))
        self.stream = np.arange(100) % 4
        self.engine = FeatureProposalEngine(self.lib, self.profiler, config=FeatureProposalConfig(
            max_primitive_proposals=4, max_compositions=1))
        self.state = TransitionState(artifacts=dict(feature_engine=self.engine,
            feature_library=self.lib, train_stream=self.stream, discovery_stream=self.stream))

    def test_repeat_scan_and_snapshots(self):
        k = TransitionKernel()
        for _ in range(2):
            self.assertTrue(k.run(FeatureScanTransition(), self.state).success)
        first = k.episodes[0]
        self.assertEqual(len(first.state_before.artifacts["feature_library"].nodes()), 0)
        self.assertEqual(len(first.result.state.artifacts["feature_library"].nodes()), 4)

    def test_revisit_budget(self):
        self.engine.propose_primitives(self.stream, self.stream)
        for n in self.lib.nodes():
            self.lib.promote(n.feature_id)
        rows = self.engine.run_composition_rounds(self.stream, self.stream,
                                                  lambda p, i: None, max_rounds=6)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(self.engine._attempted_pairs), 6)

    def test_versions_and_negative_feedback(self):
        for version in (1, 2):
            self.lib.register(ContextFeatureNode("a", "symbol_offset",
                                                 {"offset": version}, version=version))
        k = TransitionKernel()
        k.run(FeatureValidationTransition(), self.state.with_values(
            dict(feature_id="a", version=1, nll_before=1., nll_after=1.5, tokens=20)))
        self.assertEqual(self.lib.get("a", 1).evidence.evaluations, 1)
        self.assertEqual(self.lib.get("a", 2).evidence.evaluations, 0)
        summary = next(iter(TransitionEpisodeMiner(k).summarize().values()))
        self.assertEqual((summary.successes, summary.mean_gain), (1, -.5))

    def test_atomic_registration_and_distinct_versions(self):
        for name, v in (("a", 1), ("a", 2), ("b", 1)):
            self.lib.register(ContextFeatureNode(name, "symbol_offset", {"offset": v}, version=v))
            self.lib.promote(name, version=v)
        self.lib.max_nodes = 4
        self.engine.config = FeatureProposalConfig(max_compositions=3)
        self.assertFalse(FeatureCompositionTransition().apply(self.state).success)
        self.assertEqual(len(self.lib.nodes()), 3)
        self.assertFalse(self.engine._attempted_pairs)
        self.lib.max_nodes = 10
        self.assertTrue(FeatureCompositionTransition().apply(self.state).success)
        self.assertEqual(len(self.lib.nodes()), 6)

    def test_saturated_right_parent_retains_left(self):
        for name, off in (("a", 0), ("b", 1)):
            self.lib.register(ContextFeatureNode(name, "symbol_offset", {"offset": off}))
            self.lib.promote(name)
        self.engine.config = FeatureProposalConfig(max_bucket_count=5)
        node = self.engine.propose_compositions(self.lib.active_nodes(), self.stream, self.stream)[0].node
        stream = np.array([1,1,1,2,1,3,1,0])
        folded = self.profiler.buckets(stream, node)
        self.assertGreater(len(set(folded[[1,3,5]])), 1)
        self.assertGreater(len(set(folded[[2,4,6]])), 1)
