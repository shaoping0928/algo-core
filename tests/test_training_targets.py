"""Partial training keeps the live graph, control policy and other heads fixed."""
from dataclasses import replace
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import (
    EdgeBank, RegisterConfig, SearchMonitorConfig, Signal, SlotNodeBank, SystemConfig,
    WindowMemory, build_reference_q_system, build_reference_system, build_search_system,
)
from core.arch.training_targets import fit_independent, independent_targets
from tests.test_search_monitor_integration import ActionWorld


def config(**kwargs):
    return SystemConfig(seed=38, max_episode_steps=4, horizon=2, **kwargs)


def search(**kwargs):
    cfg = config(experience_tree=True, provenance="targets")
    return build_search_system(ActionWorld, cfg, n_trees=3, ensemble_rounds=1, beam_width=3,
                               node_circuit_gpu=False, **kwargs)


class IndependentTargetTests(unittest.TestCase):
    def test_reference_fit_uses_unique_ordered_rows_and_preserves_live_memory(self):
        system = build_reference_system(ActionWorld, config(), memory=WindowMemory(1, 2))
        self.assertEqual(independent_targets(system), ("world", "value"))
        rows = system.collect_round(12)
        # Retain only the last copy of an address, even when replay is unsorted.
        stale = replace(rows[0], signal=Signal(pain=42.))
        replay = [stale, *reversed(rows)]
        system.memory.update(np.array([77.]))
        memory = system.memory.vector().copy()
        with patch.object(system.world, "fit", wraps=system.world.fit) as fit:
            fit_independent(system, "world", replay)
            fit.assert_called_once()
            encoded, = fit.call_args.args
            self.assertEqual([(r.episode, r.step, r.signal) for r in encoded],
                             [(r.episode, r.step, r.signal) for r in rows])
        self.assertIsNotNone(system.world.weights)
        self.assertIsNone(system.value.value_weights)
        world = pickle.dumps(system.world)
        fit_independent(system, "value", replay)
        self.assertEqual(world, pickle.dumps(system.world))
        np.testing.assert_array_equal(memory, system.memory.vector())
        control = build_reference_system(ActionWorld, config(), memory=WindowMemory(1, 2))
        control.fit(rows)
        np.testing.assert_array_equal(system.world.weights, control.world.weights)
        np.testing.assert_array_equal(system.value.value_weights, control.value.value_weights)

    def test_termination_can_fit_alone_and_empty_input_cannot_erase_it(self):
        system = build_reference_q_system(ActionWorld, config(), lookahead=True, termination=True)
        self.assertEqual(independent_targets(system), ("world", "value", "termination"))
        rows = system.collect_round(12)
        fit_independent(system, "termination", rows)
        self.assertEqual(set(system.termination.weights), {1, 2})
        self.assertIsNone(system.world.weights)
        self.assertIsNone(system.value.weights)
        saved = pickle.dumps(system.termination)
        with self.assertRaises(ValueError):
            fit_independent(system, "termination", [])
        fit_independent(system, "value", rows)
        self.assertIsNotNone(system.value.weights)
        self.assertIsNone(system.world.weights)
        self.assertEqual(pickle.dumps(system.termination), saved)

    def test_slots_edges_regions_and_growth_candidates_are_read_only(self):
        bank = SlotNodeBank(max_nodes=3, slot_dim=1, active=2,
                            kinds=["observed", "latent", "latent"])
        system = build_reference_q_system(
            ActionWorld, config(slot_growth=True), memory=WindowMemory(1, 2),
            node_bank=bank, edge_bank=EdgeBank(), feature_map="node", node_include_rbf=False)
        system.begin_training_round()
        rows = system.collect_round(16)
        graph = pickle.dumps((bank, system.edge_bank))
        fit_independent(system, "world", rows)
        fit_independent(system, "value", rows)
        self.assertEqual(graph, pickle.dumps((bank, system.edge_bank)))
        self.assertFalse(system._candidate_keys)
        self.assertEqual(bank.active_count, 2)
        system.value.request_feature_refit()
        self.assertEqual(independent_targets(system), ())

    def test_search_replays_never_publish_facts_or_mark_behavior_fitted(self):
        system = search(search_monitor=SearchMonitorConfig())
        self.assertEqual(independent_targets(system), ("world", "value"))
        rows = system.collect_round(16)
        log = system.experience_tree.provenance
        monitor = system.planner.search_monitor
        before = (log.dump(), monitor.report())
        fit_independent(system, "world", rows)
        world = pickle.dumps(system.world)
        self.assertFalse(system.value.field._snapshots)
        fit_independent(system, "value", rows)
        self.assertTrue(system.value.field._snapshots)
        self.assertEqual(world, pickle.dumps(system.world))
        self.assertFalse(system.behavior.fitted)
        self.assertEqual((log.dump(), monitor.report()), before)
        with system.evaluation_mode():
            self.assertEqual(independent_targets(system), ())
            with self.assertRaises(ValueError):
                fit_independent(system, "world", rows)

    def test_only_fitted_feature_layouts_require_refresh(self):
        system = build_reference_q_system(ActionWorld, config())
        system.value.request_feature_refit()
        system.fit(system.collect_round(8))
        self.assertEqual(independent_targets(system), ("world", "value"))
        for kind, targets in (("state", ("world", "value")), ("node", ("world",))):
            system = build_search_system(ActionWorld, config(edge_refresh=True), feature_readout=kind,
                                         node_circuit_gpu=False)
            self.assertEqual(independent_targets(system), targets)

    def test_coupled_targets_are_withheld_before_replay(self):
        cases = [
            (build_reference_q_system(ActionWorld, config(), registers=RegisterConfig()), ("world",)),
            (search(concept_growth=True), ("value",)),
            (search(adaptive_replay=True), ("value",)),
            (search(residual_rules=True), ("value",)),
            (search(fast_value=True), ("world",)),
            (search(concept_growth=True, shared_concept_slots=2), ()),
            (search(stage_search=True), ()),
            (search(search_monitor=SearchMonitorConfig(reflection=True)), ()),
            (search(residual_rules=True, world_rule_review=True), ()),
            (search(fast_risk=True), ()),
        ]
        for i, (system, targets) in enumerate(cases):
            with self.subTest(case=i):
                self.assertEqual(independent_targets(system), targets)
                with patch.object(system, "encode_transitions", side_effect=AssertionError("replay")):
                    for target in {"world", "value", "termination", "unknown"} - set(targets):
                        with self.assertRaisesRegex(ValueError, "unavailable"):
                            fit_independent(system, target, [])
