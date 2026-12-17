import unittest

from core.arch import (
    AtomicRule,
    ContextProfile,
    MacroRule,
    MacroRuleController,
    MacroRuleExecutor,
    MacroRuleProposer,
    RuleEvidence,
    RuleLibrary,
    RuleProfile,
    RuleSlot,
    RuleStep,
    StepResult,
)


def inc(inputs, context):
    return StepResult({"y": inputs.get("x") + 1})


def double(inputs, context):
    return StepResult({"z": inputs.get("y") * 2})


def fixed_99(inputs, context):
    return StepResult({"value": 99})


def failing(inputs, context):
    return StepResult(success=False, reason="unresolved")


def build_library(min_confirmations=1):
    library = RuleLibrary(min_confirmations=min_confirmations)
    library.register_atomic(AtomicRule("inc", ("x",), ("y",), inc))
    library.register_atomic(AtomicRule("double", ("y",), ("z",), double))
    library.register_atomic(AtomicRule("other_step", (), ("value",), fixed_99))
    library.register_atomic(AtomicRule("fail_step", (), ("value",), failing))
    return library


def compose_rule(profile=None, *, status="active", rule_id="compose"):
    return MacroRule(
        rule_id,
        slots=(RuleSlot("x"),),
        steps=(
            RuleStep("s1", "inc", {"x": "x"}, {"y": "mid"}),
            RuleStep("s2", "double", {"y": "mid"}, {"z": "out"}),
        ),
        outputs=("out",),
        status=status,
        profile=RuleProfile([profile or ContextProfile(
            context={"ctx": (1.0, 0.0)},
        )]),
    )


class MacroRuleExecutionTests(unittest.TestCase):
    def test_two_atomic_steps_compose_and_bind(self):
        library = build_library()
        rule = compose_rule()
        library.register_macro(rule)
        result = MacroRuleExecutor(library).execute(rule, {"x": 3})
        self.assertTrue(result.success)
        self.assertEqual(result.value, 8)
        self.assertEqual(result.bindings.get("mid"), 4)
        self.assertEqual(result.bindings.get("out"), 8)
        self.assertEqual(len(result.trace), 2)
        self.assertEqual(result.used_rules, (("inc", 1), ("double", 1)))
        self.assertEqual(result.reason, "ok")

    def test_nested_macro_and_failure_paths(self):
        library = build_library(min_confirmations=1)
        child = compose_rule()
        library.register_macro(child)
        parent = MacroRule(
            "parent",
            slots=(RuleSlot("x"),),
            steps=(
                RuleStep("a", "compose", {"x": "x"}, {"out": "mid"}),
                RuleStep("b", "inc", {"x": "mid"}, {"y": "out"}),
            ),
            outputs=("out",),
            level=2,
            status="active",
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        library.register_macro(parent)
        result = MacroRuleExecutor(library).execute(parent, {"x": 3})
        self.assertTrue(result.success)
        self.assertEqual(result.value, 9)
        self.assertEqual(len(result.trace[0].trace), 2)
        self.assertIn(("compose", 1), result.used_rules)
        self.assertIn(("inc", 1), result.used_rules)
        self.assertIn(("double", 1), result.used_rules)

        with self.assertRaises(TypeError):
            MacroRuleExecutor(library).execute("inc", {})
        missing = MacroRuleExecutor(library).execute("compose", {})
        self.assertFalse(missing.success)
        self.assertIn("missing_binding", missing.reason)

        fail_macro = MacroRule(
            "fail_macro",
            slots=(RuleSlot("x", required=False),),
            steps=(RuleStep("s", "fail_step", {}, {"value": "out"}),),
            outputs=("out",),
            status="active",
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        library.register_macro(fail_macro)
        failed = MacroRuleExecutor(library).execute(fail_macro, {"x": 1})
        self.assertFalse(failed.success)
        self.assertEqual(failed.reason, "unresolved")

        guarded = MacroRule(
            "guarded",
            slots=(RuleSlot("x"),),
            steps=(RuleStep("s", "inc", {"x": "x"}, {"y": "out"}),),
            outputs=("out",),
            status="active",
            condition=lambda binding: binding.get("x", 0) > 0,
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        library.register_macro(guarded)
        rejected = MacroRuleExecutor(library).execute(guarded, {"x": -1})
        self.assertFalse(rejected.success)
        self.assertEqual(rejected.reason, "condition_failed")


class MacroRuleControllerTests(unittest.TestCase):
    def test_profile_recall_settle_and_child_credit(self):
        library = build_library(min_confirmations=1)
        macro = compose_rule(status="candidate")
        other = MacroRule(
            "other",
            slots=(RuleSlot("x"),),
            steps=(RuleStep("s", "other_step", {}, {"value": "out"}),),
            outputs=("out",),
            status="candidate",
            profile=RuleProfile([
                ContextProfile(context={"ctx": (0.0, 1.0)}),
            ]),
        )
        library.register_macro(macro)
        library.register_macro(other)
        controller = MacroRuleController(library)
        query = ContextProfile(context={"ctx": (1.0, 0.0)})
        self.assertEqual(controller.retrieve(query), ())

        prediction = controller.predict(
            query, {"x": 3}, baseline=0, learn=True,
        )
        self.assertEqual(prediction.reason, "selected")
        self.assertEqual(prediction.value, 8)
        self.assertEqual(prediction.rule.rule_id, "compose")
        self.assertEqual(len(prediction.candidates), 2)
        self.assertEqual(controller.library.evidence_for("compose").tries, 0)

        observation = controller.observe_result(8, prediction=prediction.value)
        self.assertEqual(observation.settled, 2)
        self.assertTrue(observation.updated)
        self.assertEqual(library.evidence_for("compose").hits, 1)
        self.assertEqual(library.evidence_for("compose").tries, 1)
        self.assertEqual(library.get_rule("compose").status, "active")
        self.assertEqual(library.evidence_for("other").tries, 1)
        self.assertEqual(library.evidence_for("other_step").tries, 0)
        self.assertEqual(library.evidence_for("inc").hits, 1)
        self.assertEqual(library.evidence_for("double").hits, 1)
        self.assertEqual(library.evidence_for("compose").validated, 1)
        self.assertEqual(len(macro.profile.contexts), 1)
        active = controller.retrieve(query)
        self.assertEqual(active[0].rule.rule_id, "compose")
        self.assertGreater(active[0].score.total, 0.0)
        frozen = controller.predict(query, {"x": 4}, baseline=0)
        self.assertEqual(frozen.value, 10)
        self.assertEqual(frozen.reason, "selected")

    def test_failed_candidates_and_conflict_are_audited(self):
        library = build_library(min_confirmations=1)
        failing_macro = MacroRule(
            "failing",
            slots=(RuleSlot("x"),),
            steps=(RuleStep("s", "fail_step", {}, {"value": "out"}),),
            outputs=("out",),
            status="active",
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        library.register_macro(failing_macro)
        controller = MacroRuleController(library)
        query = ContextProfile(context={"ctx": (1.0, 0.0)})
        prediction = controller.predict(query, {"x": 1}, baseline=0, learn=True)
        self.assertEqual(prediction.reason, "execution_failed")
        self.assertEqual(prediction.value, 0)
        observation = controller.observe_result(0)
        self.assertFalse(observation.updated)
        self.assertEqual(
            library.evidence_for("failing").execution_failures, 1,
        )

        # Two equally supported rules with different outputs conflict.
        library2 = build_library(min_confirmations=1)
        first = MacroRule(
            "first",
            slots=(),
            steps=(RuleStep("s", "other_step", {}, {"value": "out"}),),
            outputs=("out",),
            status="active",
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        second = MacroRule(
            "second",
            slots=(),
            steps=(RuleStep("s", "other_step", {}, {"value": "out"}),),
            outputs=("out",),
            status="active",
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        # Change the second rule's value without changing its structure.
        def fixed_101(inputs, context):
            return StepResult({"value": 101})
        library2.register_atomic(
            AtomicRule("other_101", (), ("value",), fixed_101),
        )
        second = MacroRule(
            "second",
            slots=(),
            steps=(RuleStep("s", "other_101", {}, {"value": "out"}),),
            outputs=("out",),
            status="active",
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        library2.register_macro(first)
        library2.register_macro(second)
        conflict = MacroRuleController(library2).predict(
            query, {}, baseline="fallback",
        )
        self.assertEqual(conflict.value, "fallback")
        self.assertEqual(conflict.reason, "conflict")
        self.assertEqual(len(conflict.candidates), 2)

    def test_step_confidence_propagates_and_gates(self):
        def uncertain(inputs, context):
            return StepResult({"y": inputs.get("x") + 1}, confidence=0.25)

        library = RuleLibrary(min_confirmations=1)
        library.register_atomic(AtomicRule(
            "uncertain", ("x",), ("y",), uncertain,
        ))
        library.register_atomic(AtomicRule(
            "double", ("y",), ("z",), double,
        ))
        profile = ContextProfile(context={"ctx": (1.0, 0.0)})
        rule = MacroRule(
            "low_conf",
            slots=(RuleSlot("x"),),
            steps=(
                RuleStep("s1", "uncertain", {"x": "x"}, {"y": "mid"}),
                RuleStep("s2", "double", {"y": "mid"}, {"z": "out"}),
            ),
            outputs=("out",),
            status="active",
            profile=RuleProfile([profile]),
        )
        library.register_macro(rule)
        result = MacroRuleExecutor(library).execute(rule, {"x": 2})
        self.assertEqual(result.value, 6)
        self.assertAlmostEqual(result.confidence, 0.25)
        self.assertAlmostEqual(result.trace[0].confidence, 0.25)
        self.assertAlmostEqual(result.trace[1].confidence, 1.0)
        controller = MacroRuleController(library)
        prediction = controller.predict(
            profile, {"x": 2}, baseline="fallback",
        )
        self.assertEqual(prediction.reason, "selected")
        self.assertAlmostEqual(prediction.confidence, 0.25)
        gated = MacroRuleController(library, min_confidence=0.5)
        blocked = gated.predict(
            profile, {"x": 2}, baseline="fallback",
        )
        self.assertEqual(blocked.reason, "low_evidence")
        self.assertEqual(blocked.value, "fallback")
        self.assertEqual(blocked.confidence, 0.0)
        with self.assertRaises(ValueError):
            MacroRuleController(library, min_confidence=1.5)
        with self.assertRaises(ValueError):
            StepResult(confidence=-0.1)
        with self.assertRaises(ValueError):
            StepResult(confidence=float("nan"))

    def test_nested_macro_tie_prefers_parent(self):
        library = build_library(min_confirmations=2)
        query = ContextProfile(context={"ctx": (1.0, 0.0)})
        inner = MacroRule(
            "inner",
            slots=(RuleSlot("x"),),
            steps=(RuleStep("a", "inc", {"x": "x"}, {"y": "out"}),),
            outputs=("out",),
            status="candidate",
            profile=RuleProfile([query]),
        )
        library.register_macro(inner)
        outer = MacroRule(
            "outer",
            slots=(RuleSlot("x"),),
            steps=(
                RuleStep("a", "inner", {"x": "x"}, {"out": "mid"}),
                RuleStep("b", "double", {"y": "mid"}, {"z": "out"}),
            ),
            outputs=("out",),
            level=2,
            status="candidate",
            profile=RuleProfile([query]),
        )
        library.register_macro(outer)
        controller = MacroRuleController(library)
        prediction = controller.predict(
            query, {"x": 3}, baseline="fallback", learn=True,
        )
        self.assertEqual(prediction.reason, "selected")
        self.assertEqual(prediction.rule.rule_id, "outer")
        self.assertEqual(prediction.value, 8)
        controller.observe_result(8, prediction=prediction.value)
        self.assertEqual(library.evidence_for("inner").hits, 1)
        self.assertEqual(library.evidence_for("inner").tries, 1)
        self.assertEqual(library.evidence_for("outer").hits, 1)
        self.assertEqual(library.evidence_for("outer").tries, 1)
        second = controller.predict(
            query, {"x": 4}, baseline="fallback", learn=True,
        )
        self.assertEqual(second.reason, "selected")
        self.assertEqual(second.rule.rule_id, "outer")
        self.assertEqual(second.value, 10)
        controller.observe_result(10, prediction=second.value)
        frozen = controller.predict(
            query, {"x": 5}, baseline="fallback",
        )
        self.assertEqual(frozen.reason, "selected")
        self.assertEqual(frozen.rule.rule_id, "outer")
        self.assertEqual(frozen.value, 12)

    def test_failure_penalty_zero_gain_and_shadow_credit(self):
        evidence = RuleEvidence()
        evidence.observe(0.0)
        self.assertEqual(evidence.validated, 1)
        self.assertEqual(evidence.zero_gain, 1)
        self.assertEqual(evidence.mean_gain, 0.0)
        evidence.observe(2.0)
        self.assertEqual(evidence.validated, 2)
        self.assertEqual(evidence.mean_gain, 1.0)

        library = build_library(min_confirmations=1)
        query = ContextProfile(context={"ctx": (1.0, 0.0)})
        first = MacroRule(
            "first", slots=(RuleSlot("x"),),
            steps=(RuleStep("s", "inc", {"x": "x"}, {"y": "out"}),),
            outputs=("out",), status="active",
            profile=RuleProfile([query]),
        )
        second = MacroRule(
            "second", slots=(RuleSlot("x"),),
            steps=(RuleStep("s", "inc", {"x": "x"}, {"y": "out"}),),
            outputs=("out",), status="active",
            profile=RuleProfile([query]),
        )
        library.register_macro(first)
        library.register_macro(second)
        library.record_outcome("first", 1, 1.0)
        library.record_outcome("second", 1, 1.0)
        library.record_failure("second", 1, "execution")
        controller = MacroRuleController(
            library, failure_penalty=0.5,
        )
        matches = controller.retrieve(query)
        scores = {item.rule.rule_id: item.score.total for item in matches}
        self.assertGreater(scores["first"], scores["second"])
        with self.assertRaises(ValueError):
            MacroRuleController(library, failure_penalty=1.5)

        shadow = MacroRule(
            "shadow_rule", slots=(RuleSlot("x"),),
            steps=(RuleStep("s", "inc", {"x": "x"}, {"y": "out"}),),
            outputs=("out",), status="shadow",
            profile=RuleProfile([query]),
        )
        library.register_macro(shadow)
        prediction = controller.predict(
            query, {"x": 3}, baseline="fallback", learn=True,
        )
        controller.observe_result(4, prediction=prediction.value)
        self.assertEqual(library.evidence_for("shadow_rule").tries, 0)

    def test_failure_driven_repair_proposal(self):
        library = build_library(min_confirmations=1)
        query = ContextProfile(context={"ctx": (1.0, 0.0)})
        fragile = MacroRule(
            "fragile",
            slots=(RuleSlot("x"),),
            steps=(RuleStep("s", "fail_step", {}, {"value": "out"}),),
            outputs=("out",),
            status="candidate",
            profile=RuleProfile([query]),
        )
        library.register_macro(fragile)
        controller = MacroRuleController(library)
        prediction = controller.predict(
            query, {"x": 1}, baseline="fallback", learn=True,
        )
        self.assertEqual(prediction.reason, "execution_failed")
        controller.observe_result("fallback", prediction=prediction.value)
        self.assertEqual(len(controller.failures), 1)
        failure = controller.failures[0]
        self.assertEqual(failure.failed_step, "s")
        self.assertEqual(failure.reason, "unresolved")
        proposer = MacroRuleProposer(library)
        replacement = library.get_rule("other_step")
        repaired = proposer.propose_from_failures(
            controller, replacements=[replacement],
        )
        self.assertEqual(len(repaired), 1)
        candidate = repaired[0]
        self.assertEqual(candidate.rule_id, "fragile_repair_other_step")
        self.assertEqual(candidate.status, "candidate")
        self.assertEqual(candidate.steps[0].rule_id, "other_step")
        result = MacroRuleExecutor(library).execute(candidate, {"x": 1})
        self.assertTrue(result.success)
        self.assertEqual(result.value, 99)
        with self.assertRaises(ValueError):
            proposer.propose_from_failures(controller, limit=0)

    def test_split_rolls_back_on_capacity_failure(self):
        library = RuleLibrary(min_confirmations=1, max_rules=3)
        library.register_atomic(AtomicRule(
            "fixed", (), ("value",), fixed_99,
        ))
        query = ContextProfile(context={"ctx": (1.0, 0.0)})
        base = MacroRule(
            "base",
            slots=(),
            steps=(RuleStep("s", "fixed", {}, {"value": "out"}),),
            outputs=("out",),
            status="active",
            profile=RuleProfile([query]),
        )
        library.register_macro(base)
        proposer = MacroRuleProposer(library)
        with self.assertRaises(ValueError):
            proposer.split(
                base, lambda binding: True,
                true_id="branch_true", false_id="branch_false",
            )
        self.assertEqual(proposer.proposals, [])
        with self.assertRaises(KeyError):
            library.get_rule("branch_true")
        with self.assertRaises(KeyError):
            library.get_rule("branch_false")
        self.assertEqual(len(library.evidence), 2)
        recovered = proposer.specialize(
            base, lambda binding: True, rule_id="recovered",
        )
        self.assertEqual(recovered.status, "candidate")
        self.assertEqual(len(library.evidence), 3)

    def test_library_validation_and_versions(self):
        library = build_library()
        with self.assertRaises(ValueError):
            library.register_atomic(
                AtomicRule("inc", ("x",), ("y",), inc, version=1),
            )
        with self.assertRaises(KeyError):
            library.register_macro(MacroRule(
                "bad_child",
                slots=(RuleSlot("x"),),
                steps=(RuleStep("s", "missing", {"x": "x"}, {"y": "out"}),),
                outputs=("out",),
            ))
        with self.assertRaises(ValueError):
            MacroRule(
                "bad",
                slots=(RuleSlot("x"),),
                steps=(RuleStep("s", "inc", {"x": "x"}, {"y": "out"}),),
                outputs=("out",),
                status="unknown",
            )
        with self.assertRaises(ValueError):
            RuleStep("s", "inc", {"x": "x"}, {"y": "out"}, version=0)
        with self.assertRaises(ValueError):
            RuleProfile([], capacity=0)
        with self.assertRaises(ValueError):
            MacroRuleController(library, prior_strength=0)
        with self.assertRaises(ValueError):
            MacroRuleController(library, adoption_threshold=2)
        with self.assertRaises(TypeError):
            MacroRuleController(library).predict(None, {})

    def test_atomic_exception_is_reported_as_failure(self):
        def broken(inputs, context):
            raise RuntimeError("boom")

        library = RuleLibrary(min_confirmations=1)
        library.register_atomic(AtomicRule(
            "broken", ("x",), ("y",), broken,
        ))
        rule = MacroRule(
            "uses_broken",
            slots=(RuleSlot("x"),),
            steps=(RuleStep("s", "broken", {"x": "x"}, {"y": "out"}),),
            outputs=("out",),
            status="active",
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        library.register_macro(rule)
        result = MacroRuleExecutor(library).execute(rule, {"x": 1})
        self.assertFalse(result.success)
        self.assertIn("atomic_exception:s:RuntimeError", result.reason)


if __name__ == "__main__":
    unittest.main()
