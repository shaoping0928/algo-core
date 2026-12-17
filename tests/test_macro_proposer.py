import unittest

from core.arch import (
    AtomicRule,
    ContextProfile,
    MacroRule,
    MacroRuleExecutor,
    MacroRuleProposer,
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


def plus_two(inputs, context):
    return StepResult({"y": inputs.get("x") + 2})


def plus_five(inputs, context):
    return StepResult({"b": inputs.get("a") + 5})


def add_two_inputs(inputs, context):
    return StepResult({"sum": inputs.get("a") + inputs.get("b")})


def text_echo(inputs, context):
    return StepResult({"out": inputs.get("text")})


def two_outputs(inputs, context):
    x = inputs.get("x")
    return StepResult({"a": x, "b": x})


def build_library(min_confirmations=2):
    library = RuleLibrary(min_confirmations=min_confirmations)
    library.register_atomic(AtomicRule(
        "inc", ("x",), ("y",), inc,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "double", ("y",), ("z",), double,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "plus_two", ("x",), ("y",), plus_two,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "plus_five", ("a",), ("b",), plus_five,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "add_two", ("a", "b"), ("sum",), add_two_inputs,
        input_kinds=("number", "number"), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "text_echo", ("text",), ("out",), text_echo,
        input_kinds=("text",), output_kinds=("text",),
    ))
    library.register_atomic(AtomicRule(
        "two_outputs", ("x",), ("a", "b"), two_outputs,
        input_kinds=("number",), output_kinds=("number", "number"),
    ))
    return library


def context(value):
    return ContextProfile(context={"ctx": value})


def advance_rule(library, *, rule_id="advance", status="active", profile=True):
    rule = MacroRule(
        rule_id,
        slots=(RuleSlot("x", kind="number"),),
        steps=(RuleStep("s", "inc", {"x": "x"}, {"y": "out"}),),
        outputs=("out",),
        output_kinds=("number",),
        status=status,
        profile=RuleProfile([context((1.0, 0.0))] if profile else []),
    )
    library.register_macro(rule)
    return rule


class ProposerChainTests(unittest.TestCase):
    def test_chain_auto_wires_interface_and_dedupes(self):
        library = build_library()
        proposer = MacroRuleProposer(library)
        query = context((1.0, 0.0))
        rule = proposer.chain(
            "inc", "double", rule_id="auto_chain",
            profile=query,
        )
        self.assertEqual(rule.status, "candidate")
        self.assertEqual(rule.level, 1)
        self.assertEqual(rule.version, 1)
        self.assertEqual([slot.name for slot in rule.slots], ["x"])
        self.assertEqual(rule.outputs, ("z",))
        self.assertEqual(rule.output_kinds, ("number",))
        self.assertEqual(rule.steps[0].outputs, {"y": "s1.y"})
        self.assertEqual(rule.steps[1].inputs, {"y": "s1.y"})
        self.assertEqual(rule.metadata["operator"], "chain")
        self.assertEqual(rule.profile.contexts, [query])
        result = MacroRuleExecutor(library).execute(rule, {"x": 3})
        self.assertTrue(result.success)
        self.assertEqual(result.value, 8)

        same = proposer.chain("inc", "double")
        self.assertIs(same, rule)
        self.assertEqual(len(proposer.proposals), 1)
        self.assertEqual(len(library.macro_rules()), 1)

    def test_chain_explicit_and_partial_connections(self):
        library = build_library()
        proposer = MacroRuleProposer(library)
        joined = proposer.chain(
            "add_two", "double", connect={"y": "sum"},
            rule_id="joined",
        )
        self.assertEqual(
            [slot.name for slot in joined.slots], ["a", "b"],
        )
        result = MacroRuleExecutor(library).execute(
            joined, {"a": 1, "b": 2},
        )
        self.assertEqual(result.value, 6)

        partial = proposer.chain(
            "inc", "add_two", connect={"a": "y"},
            rule_id="partial",
        )
        self.assertEqual(
            [slot.name for slot in partial.slots], ["x", "b"],
        )
        result = MacroRuleExecutor(library).execute(
            partial, {"x": 1, "b": 5},
        )
        # inc(x=1)=2, add_two(a=2,b=5)=7
        self.assertEqual(result.value, 7)

        with self.assertRaises(ValueError):
            proposer.chain("inc", "text_echo")
        with self.assertRaises(ValueError):
            proposer.chain("two_outputs", "inc")
        with self.assertRaises(ValueError):
            proposer.chain("inc", "double", connect={"z": "y"})
        with self.assertRaises(ValueError):
            proposer.chain("inc", "text_echo", connect={"text": "y"})
        with self.assertRaises(TypeError):
            proposer.chain("inc", "double", connect=["y"])

    def test_chain_preserves_optional_slot_requirement(self):
        library = build_library()
        optional = MacroRule(
            "optional_step",
            slots=(RuleSlot("x", kind="number", required=False),),
            steps=(RuleStep("s", "inc", {"x": "x"}, {"y": "out"}),),
            outputs=("out",),
            output_kinds=("number",),
            status="active",
        )
        library.register_macro(optional)
        proposer = MacroRuleProposer(library)
        chained = proposer.chain(
            optional, "double", rule_id="optional_chain",
        )
        self.assertEqual(chained.slots[0].name, "x")
        self.assertFalse(chained.slots[0].required)

    def test_proposal_budget_and_step_limit(self):
        library = build_library()
        proposer = MacroRuleProposer(library, max_proposals=1)
        first = proposer.chain("inc", "double")
        self.assertIs(proposer.chain("inc", "double"), first)
        with self.assertRaises(RuntimeError):
            proposer.chain("plus_two", "double")
        limited = MacroRuleProposer(library, max_steps=1)
        with self.assertRaises(ValueError):
            limited.chain("inc", "double")
        with self.assertRaises(ValueError):
            MacroRuleProposer(library, max_proposals=0)
        with self.assertRaises(ValueError):
            MacroRuleProposer(library, max_steps=0)


class ProposerEvolutionTests(unittest.TestCase):
    def test_reuse_extracts_subchain_and_inherits_profile(self):
        library = build_library()
        profile = RuleProfile([context((1.0, 0.0))])
        parent = MacroRule(
            "three_step",
            slots=(RuleSlot("x", kind="number"),),
            steps=(
                RuleStep("s1", "inc", {"x": "x"}, {"y": "m1"}),
                RuleStep("s2", "double", {"y": "m1"}, {"z": "m2"}),
                RuleStep("s3", "plus_two", {"x": "m2"}, {"y": "out"}),
            ),
            outputs=("out",),
            output_kinds=("number",),
            status="active",
            profile=profile,
        )
        library.register_macro(parent)
        proposer = MacroRuleProposer(library)
        sub = proposer.reuse(parent, 0, 2)
        self.assertIsInstance(sub, MacroRule)
        self.assertEqual(sub.status, "candidate")
        self.assertEqual(sub.steps, parent.steps[:2])
        self.assertEqual(sub.outputs, ("m2",))
        self.assertEqual([slot.name for slot in sub.slots], ["x"])
        self.assertEqual(sub.slots[0].kind, "number")
        self.assertEqual(sub.profile.contexts, profile.contexts)
        self.assertEqual(sub.metadata["operator"], "reuse")
        result = MacroRuleExecutor(library).execute(sub, {"x": 2})
        self.assertTrue(result.success)
        self.assertEqual(result.value, 6)

        selected = proposer.reuse(parent, 0, 2, outputs=("m1",), rule_id="first_step")
        result = MacroRuleExecutor(library).execute(selected, {"x": 2})
        self.assertEqual(result.value, 3)
        self.assertIs(proposer.reuse(parent, 0, 3), parent)
        with self.assertRaises(ValueError):
            proposer.reuse(parent, 2, 2)
        with self.assertRaises(ValueError):
            proposer.reuse(parent, 0, 2, outputs=("missing",))

    def test_specialize_and_generalize_versions(self):
        library = build_library()
        base = advance_rule(library)
        proposer = MacroRuleProposer(library)
        query_b = context((0.0, 1.0))
        specialized = proposer.specialize(
            base, lambda binding: binding.get("x", 0) > 0,
            contexts=[query_b],
        )
        self.assertEqual(specialized.rule_id, "advance")
        self.assertEqual(specialized.version, 2)
        self.assertEqual(specialized.status, "candidate")
        self.assertIsNotNone(specialized.condition)
        self.assertEqual(len(specialized.profile.contexts), 2)
        self.assertEqual(library.evidence_for("advance", 2).tries, 0)
        executor = MacroRuleExecutor(library)
        self.assertTrue(executor.execute(specialized, {"x": 1}).success)
        failed = executor.execute(specialized, {"x": -1})
        self.assertFalse(failed.success)
        self.assertEqual(failed.reason, "condition_failed")
        self.assertTrue(executor.execute(base, {"x": -1}).success)

        # Generalizing back to an already active equivalent returns it as-is.
        self.assertIs(proposer.generalize(specialized), base)
        library.retire(base.rule_id, base.version)
        query_c = context((0.5, 0.5))
        generalized = proposer.generalize(
            specialized, profile=query_c,
        )
        self.assertEqual(generalized.version, 3)
        self.assertEqual(generalized.status, "candidate")
        self.assertIsNone(generalized.condition)
        self.assertEqual(len(generalized.profile.contexts), 3)
        result = executor.execute(generalized, {"x": -1})
        self.assertTrue(result.success)
        with self.assertRaises(ValueError):
            proposer.generalize(base)

    def test_split_and_substitute(self):
        library = build_library()
        base = advance_rule(library)
        proposer = MacroRuleProposer(library)
        true_branch, false_branch = proposer.split(
            base, lambda binding: binding.get("x", 0) > 0,
        )
        self.assertEqual(true_branch.rule_id, "advance_true")
        self.assertEqual(false_branch.rule_id, "advance_false")
        self.assertEqual(true_branch.status, "candidate")
        executor = MacroRuleExecutor(library)
        self.assertTrue(executor.execute(true_branch, {"x": 1}).success)
        self.assertFalse(executor.execute(false_branch, {"x": 1}).success)
        self.assertTrue(executor.execute(false_branch, {"x": -1}).success)
        self.assertFalse(executor.execute(true_branch, {"x": -1}).success)

        composite = MacroRule(
            "composite",
            slots=(RuleSlot("x", kind="number"),),
            steps=(
                RuleStep("s1", "inc", {"x": "x"}, {"y": "mid"}),
                RuleStep("s2", "double", {"y": "mid"}, {"z": "out"}),
            ),
            outputs=("out",),
            output_kinds=("number",),
            status="active",
            profile=RuleProfile([context((1.0, 0.0))]),
        )
        library.register_macro(composite)
        replaced = proposer.substitute(composite, "s1", "plus_five")
        self.assertEqual(replaced.rule_id, "composite")
        self.assertEqual(replaced.version, 2)
        self.assertEqual(replaced.status, "candidate")
        self.assertEqual(replaced.steps[0].rule_id, "plus_five")
        self.assertEqual(replaced.steps[0].version, 1)
        self.assertEqual(replaced.metadata["operator"], "substitute")
        result = executor.execute(replaced, {"x": 1})
        # plus_five(1)=6, double(6)=12
        self.assertEqual(result.value, 12)
        self.assertEqual(executor.execute(composite, {"x": 1}).value, 4)

        remapped = proposer.substitute(
            composite, "s1", "plus_five", rule_id="remapped",
        )
        self.assertEqual(remapped.steps[0].inputs, {"a": "x"})
        self.assertEqual(remapped.steps[0].outputs, {"b": "mid"})
        self.assertEqual(executor.execute(remapped, {"x": 1}).value, 12)

        with self.assertRaises(ValueError):
            proposer.substitute(composite, "s1", "text_echo")
        with self.assertRaises(KeyError):
            proposer.substitute(composite, "missing", "inc")

    def test_merge_duplicates_combines_evidence_and_retires(self):
        library = build_library(min_confirmations=2)
        first = advance_rule(library, rule_id="copy_a")
        second = advance_rule(library, rule_id="copy_b")
        library.record_outcome("copy_a", 1, 1.0)
        library.record_outcome("copy_b", 1, 2.0)
        proposer = MacroRuleProposer(library)
        merged = proposer.merge(first, second)
        self.assertIs(merged, first)
        self.assertEqual(second.status, "retired")
        evidence = library.evidence_for("copy_a")
        self.assertEqual(evidence.tries, 2)
        self.assertEqual(evidence.hits, 2)
        self.assertAlmostEqual(evidence.gain_sum, 3.0)
        with self.assertRaises(ValueError):
            proposer.merge(first, second)
        different = MacroRule(
            "different",
            slots=(RuleSlot("x", kind="number"),),
            steps=(RuleStep("s", "plus_two", {"x": "x"}, {"y": "out"}),),
            outputs=("out",),
            output_kinds=("number",),
            status="candidate",
        )
        library.register_macro(different)
        with self.assertRaises(ValueError):
            proposer.merge(first, different)
        with self.assertRaises(ValueError):
            library.merge_into(first, different)

        library2 = build_library()
        advance_rule(library2, rule_id="dup_x")
        advance_rule(library2, rule_id="dup_y")
        proposer2 = MacroRuleProposer(library2)
        kept = proposer2.merge_duplicates()
        self.assertEqual(len(kept), 1)
        statuses = sorted(rule.status for rule in library2.macro_rules())
        self.assertEqual(statuses, ["active", "retired"])

    def test_equivalent_reproposal_merges_profile_contexts(self):
        library = build_library()
        proposer = MacroRuleProposer(library)
        ctx_a = context((1.0, 0.0))
        ctx_b = context((0.0, 1.0))
        existing = proposer.chain(
            "inc", "double", rule_id="merge_ctx", profile=ctx_a,
        )
        again = proposer.chain(
            "inc", "double", rule_id="merge_ctx", profile=ctx_b,
        )
        self.assertIs(existing, again)
        self.assertEqual(existing.profile.contexts, [ctx_a, ctx_b])
        self.assertEqual(len(proposer.proposals), 1)
        self.assertEqual(library.evidence_for("merge_ctx").tries, 0)

    def test_repeated_split_with_same_predicate_reuses_candidates(self):
        library = build_library()
        base = advance_rule(library)
        proposer = MacroRuleProposer(library)
        predicate = lambda binding: binding.get("x", 0) > 0
        first_true, first_false = proposer.split(base, predicate)
        second_true, second_false = proposer.split(base, predicate)
        self.assertIs(first_true, second_true)
        self.assertIs(first_false, second_false)
        self.assertEqual(len(proposer.proposals), 2)

        specialized = proposer.specialize(
            base, lambda binding: binding.get("x", 0) > -10,
        )
        guarded_true, guarded_false = proposer.split(specialized, predicate)
        guarded_again = proposer.split(specialized, predicate)
        self.assertIs(guarded_true, guarded_again[0])
        self.assertIs(guarded_false, guarded_again[1])

    def test_library_capacity_counts_versions(self):
        library = RuleLibrary(min_confirmations=1, max_rules=3)
        library.register_atomic(AtomicRule(
            "inc", ("x",), ("y",), inc,
            input_kinds=("number",), output_kinds=("number",),
        ))
        library.register_atomic(AtomicRule(
            "double", ("y",), ("z",), double,
            input_kinds=("number",), output_kinds=("number",),
        ))
        proposer = MacroRuleProposer(library)
        rule = proposer.chain("inc", "double")
        self.assertEqual(len(library.evidence), 3)
        with self.assertRaises(ValueError):
            proposer.specialize(rule, lambda binding: True)
        self.assertEqual(len(library.evidence), 3)

    def test_retire_and_equivalent_retired_reproposal(self):
        library = build_library()
        proposer = MacroRuleProposer(library)
        rule = proposer.chain("inc", "double", rule_id="chain_x")
        library.retire(rule.rule_id, rule.version)
        self.assertEqual(rule.status, "retired")
        replacement = proposer.chain("inc", "double", rule_id="chain_x")
        self.assertEqual(replacement.status, "candidate")
        self.assertEqual(replacement.version, 2)
        self.assertEqual(len(proposer.proposals), 2)


if __name__ == "__main__":
    unittest.main()
