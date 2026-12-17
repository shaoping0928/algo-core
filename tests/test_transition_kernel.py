import unittest

import numpy as np

from core.arch import (
    ArtifactChange,
    AtomicRule,
    ContextFeatureLibrary,
    ContextFeatureNode,
    ContextProfile,
    FeatureCompositionTransition,
    FeatureProposalConfig,
    FeatureProposalEngine,
    FeatureProfiler,
    FeatureRejectionTransition,
    FeatureScanTransition,
    FeatureValidationTransition,
    FunctionTransition,
    MacroChainProposalTransition,
    MacroFailureRepairTransition,
    MacroRule,
    MacroRuleController,
    MacroRulePredictTransition,
    MacroRuleProposer,
    MacroRuleSettleTransition,
    RuleLibrary,
    RuleOutcomeTransition,
    RuleProfile,
    RuleSlot,
    RuleStep,
    RuleTransition,
    SequenceTransition,
    StepResult,
    TransitionEpisodeMiner,
    TransitionKernel,
    TransitionResult,
    TransitionSession,
    TransitionSpec,
    TransitionState,
    compose_transitions,
)


def inc(inputs, context):
    return StepResult({"y": inputs.get("x") + 1})


def double(inputs, context):
    return StepResult({"z": inputs.get("y") * 2})


def fail(inputs, context):
    return StepResult(success=False, reason="boom")


def build_rule_library():
    library = RuleLibrary(min_confirmations=1)
    library.register_atomic(AtomicRule(
        "inc", ("x",), ("y",), inc,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "double", ("y",), ("z",), double,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "fail", ("x",), ("y",), fail,
        input_kinds=("number",), output_kinds=("number",),
    ))
    return library


class TransitionKernelTests(unittest.TestCase):
    def test_state_is_validated_and_helpers_are_immutable(self):
        base = TransitionState(
            values={"x": 1}, context=("a", "b"),
            artifacts={"library": "L"}, metadata={"src": "t"},
        )
        updated = base.with_values({"y": 2}).with_artifacts({"rule": "R"})
        self.assertEqual(base.values, {"x": 1})
        self.assertEqual(updated.values, {"x": 1, "y": 2})
        self.assertEqual(updated.artifacts, {"library": "L", "rule": "R"})
        self.assertEqual(updated.context, ("a", "b"))
        self.assertEqual(updated.metadata, {"src": "t"})
        self.assertIs(updated.with_context(None).context, None)
        clear = updated.with_values({"z": 3}, clear=True)
        self.assertEqual(clear.values, {"z": 3})
        with self.assertRaises(ValueError):
            TransitionState(values={"": 1})
        with self.assertRaises(TypeError):
            TransitionState(artifacts=["bad"])
        with self.assertRaises(ValueError):
            TransitionSpec("", inputs=("x",))
        with self.assertRaises(ValueError):
            TransitionSpec("t", inputs=("x",), input_kinds=("a", "b"))
        with self.assertRaises(ValueError):
            TransitionSpec("t", outputs=("x", "x"))
        with self.assertRaises(ValueError):
            TransitionResult(
                True, base, confidence=1.5,
            )
        with self.assertRaises(TypeError):
            TransitionResult(
                True, base, artifact_changes=(object(),),
            )
        with self.assertRaises(ValueError):
            ArtifactChange("", "a", "b")

    def test_composition_runs_as_a_new_atom_and_tracks_episode(self):
        add_one = FunctionTransition(
            TransitionSpec(
                "add_one", inputs=("x",), outputs=("y",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                True,
                state.with_values({"y": state.values["x"] + 1}),
                outputs={"y": state.values["x"] + 1},
            ),
        )
        times_two = FunctionTransition(
            TransitionSpec(
                "times_two", version=2, inputs=("y",), outputs=("z",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                True,
                state.with_values({"z": state.values["y"] * 2}),
                outputs={"z": state.values["y"] * 2},
                confidence=0.8,
            ),
        )
        composite = compose_transitions(
            (add_one, times_two), transition_id="add_then_double",
        )
        self.assertIsInstance(composite, SequenceTransition)
        self.assertEqual(composite.spec.level, 1)
        self.assertEqual(composite.spec.inputs, ("x",))
        self.assertEqual(composite.spec.outputs, ("z",))
        self.assertEqual(
            composite.spec.metadata["sources"],
            (("add_one", 1), ("times_two", 2)),
        )
        kernel = TransitionKernel(max_episodes=2)
        kernel.register(add_one)
        kernel.register(times_two)
        registered = kernel.compose(
            ("add_one", "times_two"), transition_id="seq_registered",
        )
        self.assertIs(kernel.get("seq_registered"), registered)
        state = TransitionState(values={"x": 3})
        result = kernel.run(registered, state)
        self.assertTrue(result.success)
        self.assertEqual(result.outputs, {"y": 4, "z": 8})
        self.assertEqual(result.state.values["z"], 8)
        self.assertAlmostEqual(result.confidence, 0.8)
        self.assertEqual(
            [trace.transition_id for trace in result.trace],
            ["add_one", "times_two"],
        )
        self.assertEqual(len(kernel.episodes), 1)
        episode = kernel.episodes[0]
        self.assertEqual(episode.transition_id, "seq_registered")
        self.assertEqual(episode.state_before, state)
        stats = kernel.stats("seq_registered")
        self.assertEqual(stats.attempts, 1)
        self.assertEqual(stats.successes, 1)
        feedback = kernel.observe_feedback(episode.episode_id, 2.5)
        self.assertEqual(feedback.transition_id, "seq_registered")
        self.assertEqual(kernel.stats("seq_registered").mean_gain, 2.5)
        self.assertEqual(kernel.stats("seq_registered").positive_rate, 1.0)
        kernel.observe_feedback(episode.episode_id, -0.5)
        self.assertEqual(kernel.stats("seq_registered").mean_gain, 1.0)
        self.assertAlmostEqual(
            kernel.stats("seq_registered").positive_rate, 0.5,
        )
        second = kernel.run(add_one, state)
        self.assertTrue(second.success)
        self.assertEqual(len(kernel.episodes), 2)
        third = kernel.run(add_one, state)
        self.assertTrue(third.success)
        self.assertEqual(len(kernel.episodes), 2)
        with self.assertRaises(KeyError):
            kernel.observe_feedback(episode.episode_id, 1.0)
        with self.assertRaises(ValueError):
            kernel.observe_feedback(
                kernel.episodes[-1].episode_id, float("nan"),
            )
        with self.assertRaises(ValueError):
            kernel.register(add_one)
        with self.assertRaises(KeyError):
            kernel.get("missing")
        with self.assertRaises(KeyError):
            kernel.resolve("add_one", version=2)
        with self.assertRaises(ValueError):
            TransitionKernel(max_transitions=0)

    def test_sequence_failure_keeps_trace_and_failed_step(self):
        add_one = FunctionTransition(
            TransitionSpec(
                "add_one", inputs=("x",), outputs=("y",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                True,
                state.with_values({"y": state.values["x"] + 1}),
                outputs={"y": state.values["x"] + 1},
            ),
        )
        broken = FunctionTransition(
            TransitionSpec(
                "broken", inputs=("y",), outputs=("z",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                False,
                state,
                reason="cannot_continue",
                confidence=0.25,
                failure_kind="execution",
                failed_step="broken_step",
            ),
        )
        composite = compose_transitions(
            (add_one, broken), transition_id="failing_sequence",
        )
        kernel = TransitionKernel()
        kernel.register(composite)
        result = kernel.run(
            "failing_sequence", TransitionState(values={"x": 3}),
        )
        self.assertFalse(result.success)
        self.assertEqual(result.reason, "cannot_continue")
        self.assertEqual(result.failure_kind, "execution")
        self.assertEqual(result.failed_step, "broken_step")
        self.assertAlmostEqual(result.confidence, 0.25)
        self.assertEqual(result.outputs, {"y": 4})
        self.assertEqual(len(result.trace), 2)
        self.assertEqual(result.state.values["y"], 4)
        self.assertEqual(kernel.stats("failing_sequence").failures, 1)
        self.assertFalse(kernel.episodes[0].result.success)
        with self.assertRaises(ValueError):
            compose_transitions(())
        with self.assertRaises(TypeError):
            compose_transitions((add_one, object()))
        with self.assertRaises(TypeError):
            FunctionTransition(TransitionSpec("empty"), object())

    def test_rule_transition_adapter_matches_macro_executor(self):
        library = build_rule_library()
        proposer = MacroRuleProposer(library)
        rule = proposer.chain(
            "inc", "double", rule_id="chain_inc_double",
        )
        adapter = RuleTransition(library, rule)
        self.assertEqual(adapter.spec.transition_id, "rule.chain_inc_double")
        self.assertEqual(adapter.spec.inputs, ("x",))
        self.assertEqual(adapter.spec.outputs, ("z",))
        self.assertEqual(adapter.spec.metadata["rule_kind"], "macro")
        kernel = TransitionKernel()
        kernel.register(adapter)
        result = kernel.run(adapter, TransitionState(values={"x": 3}))
        self.assertTrue(result.success)
        self.assertEqual(result.outputs["z"], 8)
        self.assertEqual(result.state.values["z"], 8)
        self.assertEqual(result.metadata["value"], 8)
        self.assertIn(("inc", 1), result.metadata["used_rules"])
        self.assertIn(("double", 1), result.metadata["used_rules"])
        self.assertEqual(len(result.trace), 2)
        self.assertEqual(result.trace[0].step_id, "s1")
        self.assertEqual(result.trace[1].step_id, "s2")

        atomic = RuleTransition(library, "inc")
        self.assertEqual(atomic.spec.metadata["rule_kind"], "atomic")
        atomic_result = kernel.run(
            atomic, TransitionState(values={"x": 3}),
        )
        self.assertTrue(atomic_result.success)
        self.assertEqual(atomic_result.outputs, {"y": 4})
        self.assertEqual(atomic_result.state.values["y"], 4)

        broken = MacroRule(
            "broken_macro",
            slots=(RuleSlot("x", kind="number"),),
            steps=(RuleStep("s", "fail", {"x": "x"}, {"y": "out"}),),
            outputs=("out",), output_kinds=("number",),
            status="active",
            profile=RuleProfile([ContextProfile(context={"ctx": (1.0, 0.0)})]),
        )
        library.register_macro(broken)
        failed = kernel.run(
            RuleTransition(library, broken),
            TransitionState(values={"x": 1}),
        )
        self.assertFalse(failed.success)
        self.assertEqual(failed.reason, "boom")
        self.assertEqual(failed.failure_kind, "execution")
        self.assertEqual(failed.failed_step, "s")
        self.assertEqual(len(failed.trace), 1)

        missing = kernel.run(
            RuleTransition(library, broken), TransitionState(values={}),
        )
        self.assertFalse(missing.success)
        self.assertEqual(missing.failure_kind, "applicability")
        self.assertIn("missing_binding", missing.reason)

    def test_meta_lifecycle_composition_and_session_feedback(self):
        library = build_rule_library()
        proposal = MacroChainProposalTransition(
            library, "inc", "double", rule_id="meta_lifecycle",
        )
        outcome = RuleOutcomeTransition()
        kernel = TransitionKernel()
        kernel.register(proposal)
        kernel.register(outcome)
        lifecycle = kernel.compose(
            (proposal, outcome),
            transition_id="meta.propose_and_record",
        )
        session = TransitionSession(kernel=kernel)
        with self.assertRaises(RuntimeError):
            session.feedback(1.0)
        result = session.run(
            lifecycle,
            TransitionState(
                values={"gain": 2.0},
                artifacts={"rule_library": library},
            ),
        )
        self.assertTrue(result.success)
        self.assertEqual(len(result.artifact_changes), 2)
        self.assertEqual(
            [change.key for change in result.artifact_changes],
            ["rule_library", "rule_library"],
        )
        self.assertEqual(
            result.artifact_changes[0].before["macro_rules"], (),
        )
        self.assertEqual(
            result.artifact_changes[0].after["macro_rules"],
            (("meta_lifecycle", 1, "candidate"),),
        )
        self.assertEqual(
            result.artifact_changes[1].after["macro_rules"],
            (("meta_lifecycle", 1, "active"),),
        )
        self.assertEqual(result.outputs["rule_id"], "meta_lifecycle")
        self.assertEqual(result.outputs["status"], "active")
        self.assertEqual(result.outputs["tries"], 1)
        self.assertEqual(result.outputs["hits"], 1)
        self.assertEqual(result.outputs["gain"], 2.0)
        self.assertEqual(
            [trace.transition_id for trace in result.trace],
            ["meta.macro_chain_proposal", "meta.rule_outcome"],
        )
        self.assertEqual(
            library.get_rule("meta_lifecycle").status, "active",
        )
        self.assertEqual(
            library.evidence_for("meta_lifecycle").tries, 1,
        )
        self.assertEqual(
            library.evidence_for("meta_lifecycle").hits, 1,
        )
        self.assertEqual(session.last_episode_id, 1)
        self.assertEqual(
            session.state.artifacts["last_updated_rule"].rule_id,
            "meta_lifecycle",
        )
        feedback = session.feedback(1.5)
        self.assertEqual(feedback.episode_id, 1)
        stats = session.stats("meta.propose_and_record")
        self.assertEqual(stats.attempts, 1)
        self.assertEqual(stats.feedback_count, 1)
        self.assertEqual(stats.mean_gain, 1.5)
        session.reset()
        self.assertIsNone(session.last_episode_id)
        self.assertEqual(session.state.values, {})
        with self.assertRaises(RuntimeError):
            session.feedback(1.0)

        # Missing target still fails safely without mutating evidence.
        missing = kernel.run(
            outcome,
            TransitionState(artifacts={"rule_library": library}),
        )
        self.assertFalse(missing.success)
        self.assertEqual(missing.failure_kind, "evidence")
        invalid_gain = kernel.run(
            outcome,
            TransitionState(
                values={"gain": float("nan")},
                artifacts={
                    "rule_library": library,
                    "last_proposed_rule": library.get_rule(
                        "meta_lifecycle",
                    ),
                },
            ),
        )
        self.assertFalse(invalid_gain.success)
        self.assertEqual(invalid_gain.failure_kind, "evidence")

    def test_feature_scan_composition_and_rejection_transitions(self):
        library = ContextFeatureLibrary(max_nodes=32, promotion_gain=0.0)
        profiler = FeatureProfiler(library, ["<UNK>", "a", "b"])
        engine = FeatureProposalEngine(
            library, profiler,
            config=FeatureProposalConfig(
                max_offset=2, max_primitive_proposals=2,
                windows=(2,), max_compositions=1,
                max_bucket_count=32, composition_mode="folded",
            ),
        )
        train = np.asarray([1, 2] * 120, dtype=np.int32)
        discovery = np.asarray([1, 2] * 40, dtype=np.int32)
        kernel = TransitionKernel()
        scan = FeatureScanTransition(engine)
        kernel.register(scan)
        state = TransitionState(artifacts={
            "train_stream": train,
            "discovery_stream": discovery,
        })
        scanned = kernel.run(scan, state)
        self.assertTrue(scanned.success)
        self.assertEqual(scanned.outputs["selected_count"], 2)
        self.assertEqual(len(scanned.outputs["selected_ids"]), 2)
        self.assertEqual(
            [change.key for change in scanned.artifact_changes],
            ["feature_library", "feature_engine"],
        )
        self.assertEqual(
            scanned.artifact_changes[0].before["nodes"], (),
        )
        self.assertEqual(len(scanned.artifact_changes[0].after["nodes"]), 2)
        self.assertGreater(
            scanned.artifact_changes[1].after["history"],
            scanned.artifact_changes[1].before["history"],
        )
        self.assertIn("last_feature_proposals", scanned.state.artifacts)
        self.assertEqual(len(library.nodes()), 2)

        selected_ids = list(scanned.outputs["selected_ids"])
        for feature_id in selected_ids:
            library.promote(feature_id)
        rejection = FeatureRejectionTransition()
        rejected = kernel.run(
            rejection,
            TransitionState(
                values={
                    "feature_id": selected_ids[0],
                    "reason": "probe_rejection",
                },
                artifacts={"feature_library": library},
            ),
        )
        self.assertTrue(rejected.success)
        self.assertEqual(rejected.outputs["rejections"], 1)
        self.assertEqual(
            rejected.artifact_changes[0].key, "feature_library",
        )
        self.assertEqual(
            library.get(selected_ids[0]).evidence.rejections, 1,
        )

        # promotion above keeps both active; compose from active nodes.
        composition = FeatureCompositionTransition(engine)
        composed = kernel.run(
            composition,
            TransitionState(
                values={"round_index": 1},
                artifacts={
                    "train_stream": train,
                    "discovery_stream": discovery,
                },
            ),
        )
        self.assertTrue(composed.success)
        self.assertEqual(composed.outputs["round_index"], 1)
        self.assertGreaterEqual(
            composed.outputs["selected_count"], 1,
        )
        self.assertEqual(
            kernel.episodes[-1].transition_id,
            "meta.feature_composition_round",
        )
        self.assertIn(
            "last_composition_round", composed.state.artifacts,
        )
        missing = kernel.run(
            FeatureScanTransition(),
            TransitionState(),
        )
        self.assertFalse(missing.success)
        self.assertEqual(missing.failure_kind, "applicability")

    def test_meta_repair_and_record_composed_lifecycle(self):
        library = build_rule_library()
        profile = ContextProfile(context={"ctx": (1.0, 0.0)})
        fragile = MacroRule(
            "fragile",
            slots=(RuleSlot("x", kind="number"),),
            steps=(RuleStep(
                "s", "fail", {"x": "x"}, {"y": "out"},
            ),),
            outputs=("out",), output_kinds=("number",),
            status="candidate",
            profile=RuleProfile([profile]),
        )
        library.register_macro(fragile)
        controller = MacroRuleController(library)
        prediction = controller.predict(
            profile, {"x": 1}, baseline="fallback", learn=True,
        )
        controller.observe_result("fallback", prediction=prediction.value)
        repair = MacroFailureRepairTransition()
        outcome = RuleOutcomeTransition(
            target_artifact="last_repair_candidates",
        )
        kernel = TransitionKernel()
        kernel.register(repair)
        kernel.register(outcome)
        lifecycle = kernel.compose(
            (repair, outcome), transition_id="meta.repair_and_record",
        )
        result = kernel.run(
            lifecycle,
            TransitionState(
                values={"gain": 1.0},
                artifacts={
                    "rule_library": library,
                    "rule_controller": controller,
                },
            ),
        )
        self.assertTrue(result.success)
        self.assertEqual(result.reason, "ok")
        self.assertGreaterEqual(result.outputs["candidate_count"], 1)
        self.assertEqual(result.outputs["status"], "active")
        self.assertGreaterEqual(result.outputs["tries"], 1)
        self.assertEqual(
            [trace.transition_id for trace in result.trace],
            ["meta.macro_failure_repair", "meta.rule_outcome"],
        )
        updated = result.state.artifacts["last_updated_rule"]
        self.assertEqual(updated.status, "active")

    def test_macro_predict_and_settle_meta_composition(self):
        library = build_rule_library()
        profile = ContextProfile(context={"ctx": (1.0, 0.0)})
        proposer = MacroRuleProposer(library)
        rule = proposer.chain(
            "inc", "double", rule_id="live_chain", profile=profile,
        )
        self.assertEqual(rule.status, "candidate")
        controller = MacroRuleController(library)
        predict = MacroRulePredictTransition()
        settle = MacroRuleSettleTransition()
        kernel = TransitionKernel()
        kernel.register(predict)
        kernel.register(settle)
        lifecycle = kernel.compose(
            (predict, settle), transition_id="meta.predict_and_settle",
        )
        session = TransitionSession(kernel=kernel)
        result = session.run(
            lifecycle,
            TransitionState(
                values={
                    "query_profile": profile,
                    "inputs": {"x": 3},
                    "baseline": 0,
                    "learn": True,
                    "actual": 8,
                },
                artifacts={
                    "rule_controller": controller,
                    "rule_library": library,
                },
            ),
        )
        self.assertTrue(result.success)
        self.assertEqual(result.outputs["value"], 8)
        self.assertEqual(result.outputs["selected"], True)
        self.assertEqual(result.outputs["reason"], "settled")
        self.assertEqual(result.outputs["settled"], 1)
        self.assertEqual(result.outputs["updated"], True)
        self.assertEqual(
            [trace.transition_id for trace in result.trace],
            ["meta.macro_predict", "meta.macro_settle"],
        )
        self.assertEqual(
            [change.key for change in result.artifact_changes],
            ["rule_controller", "rule_controller", "rule_library"],
        )
        self.assertEqual(
            result.artifact_changes[1].before["pending"], True,
        )
        self.assertEqual(
            result.artifact_changes[1].after["pending"], False,
        )
        self.assertEqual(
            library.get_rule("live_chain").status, "active",
        )
        self.assertEqual(
            library.evidence_for("live_chain").tries, 1,
        )
        self.assertEqual(
            library.evidence_for("live_chain").hits, 1,
        )
        self.assertIn(
            "last_macro_observation", session.state.artifacts,
        )
        self.assertEqual(session.last_episode_id, 1)
        self.assertEqual(
            kernel.stats("meta.predict_and_settle").attempts, 1,
        )
        missing_inputs = kernel.run(
            MacroRulePredictTransition(),
            TransitionState(
                artifacts={"rule_controller": controller},
            ),
        )
        self.assertFalse(missing_inputs.success)
        self.assertEqual(missing_inputs.failure_kind, "applicability")
        missing_actual = kernel.run(
            MacroRuleSettleTransition(),
            TransitionState(
                values={
                    "query_profile": profile,
                    "inputs": {"x": 3},
                    "baseline": 0,
                    "learn": False,
                },
                artifacts={
                    "rule_controller": controller,
                    "rule_library": library,
                },
            ),
        )
        self.assertFalse(missing_actual.success)
        self.assertEqual(missing_actual.failure_kind, "applicability")

    def test_episode_miner_proposes_replacement_from_failures(self):
        bad = FunctionTransition(
            TransitionSpec(
                "bad_op", inputs=("x",), outputs=("y",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                False, state, reason="bad_math", confidence=0.2,
                failure_kind="execution",
            ),
        )
        good = FunctionTransition(
            TransitionSpec(
                "good_op", inputs=("x",), outputs=("y",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                True,
                state.with_values({"y": state.values["x"] + 1}),
                outputs={"y": state.values["x"] + 1},
            ),
        )
        other_kind = FunctionTransition(
            TransitionSpec(
                "other_kind", inputs=("x",), outputs=("y",),
                input_kinds=("symbol",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                True, state.with_values({"y": 1}), outputs={"y": 1},
            ),
        )
        kernel = TransitionKernel()
        for transition in (bad, good, other_kind):
            kernel.register(transition)
        state = TransitionState(values={"x": 2})
        bad_episodes = []
        for _ in range(2):
            kernel.run(bad, state)
            bad_episodes.append(kernel.episodes[-1].episode_id)
        good_episodes = []
        for _ in range(2):
            kernel.run(good, state)
            good_episodes.append(kernel.episodes[-1].episode_id)
        kernel.run(other_kind, state)
        kernel.observe_feedback(bad_episodes[0], -1.0)
        kernel.observe_feedback(bad_episodes[1], -2.0)
        kernel.observe_feedback(good_episodes[0], 1.0)
        kernel.observe_feedback(good_episodes[1], 1.5)

        miner = TransitionEpisodeMiner(kernel)
        summaries = miner.summarize()
        bad_summary = summaries[("bad_op", 1)]
        self.assertEqual(bad_summary.attempts, 2)
        self.assertEqual(bad_summary.failures, 2)
        self.assertEqual(bad_summary.failure_reasons, {"bad_math": 2})
        self.assertEqual(bad_summary.mean_gain, -1.5)
        self.assertEqual(bad_summary.negative_feedback, 2)
        good_summary = summaries[("good_op", 1)]
        self.assertEqual(good_summary.success_rate, 1.0)
        self.assertEqual(good_summary.mean_gain, 1.25)
        proposals = miner.propose_from_outcomes()
        self.assertEqual(len(proposals), 1)
        proposal = proposals[0]
        self.assertEqual(proposal.kind, "substitute")
        self.assertEqual(proposal.source_transition_id, "bad_op")
        self.assertEqual(proposal.replacement_transition_id, "good_op")
        self.assertEqual(
            proposal.source_episodes, tuple(bad_episodes),
        )
        self.assertEqual(
            proposal.replacement_episodes, tuple(good_episodes),
        )
        self.assertEqual(proposal.status, "candidate")
        self.assertIn("failures=2", proposal.reason)
        self.assertIn("negative_feedback=2", proposal.reason)
        self.assertEqual(
            proposal.evidence["same_input_kinds"], ["number"],
        )
        self.assertEqual(
            proposal.evidence["same_output_kinds"], ["number"],
        )
        summary = proposal.summary()
        self.assertEqual(summary["status"], "candidate")
        self.assertEqual(len(kernel.transitions()), 3)
        self.assertEqual(kernel.get_spec("bad_op").version, 1)

    def test_episode_miner_negative_feedback_without_execution_failure(self):
        soft = FunctionTransition(
            TransitionSpec(
                "soft_op", inputs=("x",), outputs=("y",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                True, state.with_values({"y": state.values["x"]}),
                outputs={"y": state.values["x"]},
            ),
        )
        better = FunctionTransition(
            TransitionSpec(
                "better_op", inputs=("x",), outputs=("y",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                True, state.with_values({"y": state.values["x"] + 1}),
                outputs={"y": state.values["x"] + 1},
            ),
        )
        kernel = TransitionKernel()
        kernel.register(soft)
        kernel.register(better)
        state = TransitionState(values={"x": 1})
        for _ in range(2):
            kernel.run(soft, state)
            kernel.observe_feedback(
                kernel.episodes[-1].episode_id, -0.5,
            )
        for _ in range(2):
            kernel.run(better, state)
            kernel.observe_feedback(
                kernel.episodes[-1].episode_id, 0.5,
            )
        proposals = TransitionEpisodeMiner(
            kernel,
        ).propose_from_outcomes()
        self.assertEqual(len(proposals), 1)
        proposal = proposals[0]
        self.assertEqual(proposal.source_transition_id, "soft_op")
        self.assertEqual(proposal.replacement_transition_id, "better_op")
        self.assertEqual(
            proposal.source_episodes, (1, 2),
        )
        self.assertEqual(proposal.evidence["source"]["failures"], 0)
        self.assertEqual(
            proposal.evidence["source"]["negative_feedback"], 2,
        )
        none_kernel = TransitionKernel()
        bad = FunctionTransition(
            TransitionSpec(
                "only_bad", inputs=("x",), outputs=("y",),
                input_kinds=("number",), output_kinds=("number",),
            ),
            lambda state: TransitionResult(
                False, state, reason="fail",
            ),
        )
        none_kernel.register(bad)
        none_kernel.run(bad, state)
        self.assertEqual(
            TransitionEpisodeMiner(none_kernel).propose_from_outcomes(), (),
        )
        with self.assertRaises(TypeError):
            TransitionEpisodeMiner(object())

    def test_meta_adapters_operate_on_system_artifacts(self):
        library = build_rule_library()
        proposal = MacroChainProposalTransition(
            library, "inc", "double", rule_id="meta_chain",
        )
        kernel = TransitionKernel()
        kernel.register(proposal)
        result = kernel.run(
            proposal,
            TransitionState(artifacts={"rule_library": library}),
        )
        self.assertTrue(result.success)
        self.assertEqual(result.outputs["rule_id"], "meta_chain")
        self.assertEqual(result.outputs["status"], "candidate")
        self.assertEqual(
            result.state.artifacts["last_proposed_rule"].rule_id,
            "meta_chain",
        )
        self.assertEqual(
            library.evidence_for("meta_chain").tries, 0,
        )
        self.assertEqual(len(proposer_rule_ids(library)), 1)

        failing_rule = MacroRule(
            "fragile",
            slots=(RuleSlot("x", kind="number"),),
            steps=(RuleStep("s", "fail", {"x": "x"}, {"y": "out"}),),
            outputs=("out",), output_kinds=("number",),
            status="candidate",
            profile=RuleProfile([
                ContextProfile(context={"ctx": (1.0, 0.0)}),
            ]),
        )
        library.register_macro(failing_rule)
        controller = MacroRuleController(library)
        profile = ContextProfile(context={"ctx": (1.0, 0.0)})
        prediction = controller.predict(
            profile, {"x": 1}, baseline="fallback", learn=True,
        )
        controller.observe_result("fallback", prediction=prediction.value)
        repair = MacroFailureRepairTransition()
        repaired = kernel.run(
            repair,
            TransitionState(
                artifacts={
                    "rule_library": library,
                    "rule_controller": controller,
                },
            ),
        )
        self.assertTrue(repaired.success)
        self.assertEqual(repaired.reason, "proposed")
        self.assertGreaterEqual(repaired.outputs["candidate_count"], 1)
        self.assertGreaterEqual(len(library.macro_rules()), 2)

        feature_library = ContextFeatureLibrary(
            vocab_size=4, promotion_gain=0.0,
        )
        feature_library.register(ContextFeatureNode(
            "offset_test", "symbol_offset", {"offset": 1}, level=2,
        ))
        feature = FeatureValidationTransition()
        validated = kernel.run(
            feature,
            TransitionState(
                values={
                    "feature_id": "offset_test",
                    "nll_before": 1.0, "nll_after": 0.95, "tokens": 100,
                },
                artifacts={"feature_library": feature_library},
            ),
        )
        self.assertTrue(validated.success)
        self.assertEqual(validated.outputs["status"], "active")
        self.assertAlmostEqual(validated.outputs["gain"], 0.05)
        self.assertGreater(validated.outputs["size_penalty"], 0.0)
        self.assertEqual(
            feature_library.get("offset_test").status, "active",
        )
        self.assertEqual(len(kernel.episodes), 3)
        missing = kernel.run(
            FeatureValidationTransition(),
            TransitionState(values={}),
        )
        self.assertFalse(missing.success)
        self.assertEqual(missing.failure_kind, "applicability")


def proposer_rule_ids(library):
    return [rule.rule_id for rule in library.macro_rules()]


if __name__ == "__main__":
    unittest.main()
