"""End-to-end contracts for perceptual features in the universal learner."""
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import SystemConfig, build_search_system, connect_world
from core.arch.input_adapter import NeuralPerceptualEncoder, NeuralTextFeatureAdapter, TextAdapterConfig
from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig
from core.arch.reference import IdentityEncoder
from core.arch.types import Signal, State
from core.legacy.env.text_corpus_env import TextCorpusSeqEnv


class PerceptualWiringTests(unittest.TestCase):
    def setUp(self):
        self.doc = np.array([1, 2, 3, 4, 5] * 16, dtype=np.int32)
        self.model = MemoryTreeQKV(vocab_size=6, config=MemoryTreeQKVConfig(
            dim=16, num_heads=2, num_hops=1, max_segment_len=8, seed=3,
        ))

    def test_perception_survives_removal_of_decoder(self):
        full = self.model.extract_document_signals(self.doc)
        decoded = {"probs", "logits", "base_entropy"}
        self.assertTrue(decoded <= full.keys())
        del self.model.params["W_out"], self.model.params["b_out"]
        perceptual = self.model.extract_perceptual_signals(self.doc)
        self.assertEqual(perceptual.keys(), full.keys() - decoded)
        for key in ("s_final", "retrieved_mem", "prev_passage", "tree_shift", "abstain_mass"):
            np.testing.assert_array_equal(perceptual[key], full[key])
        self.assertTrue(decoded.isdisjoint(self.model.extract_perceptual_signals([])))
        adapter = NeuralTextFeatureAdapter(self.model, TextAdapterConfig(
            k_state=4, k_mem=4, k_prev_seg=4,
        ))
        adapter.fit_unsupervised([self.doc])
        features, labels, _ = adapter.extract_document(self.doc)
        self.assertEqual(len(features), len(labels))
        self.assertGreater(len(features), 0)
        self.assertTrue(all(decoded.isdisjoint(row) for row in features))

    def test_one_symbol_frames_keep_real_repetitions_and_reset_at_boundary(self):
        encoder = NeuralPerceptualEncoder(self.model, vocab_size=6, ctx_len=1, proj_dim=4,
                                          obs_is_normalized=False, append_raw_tail=0)
        for token in (1, 2, 2):
            encoder.encode(np.array([token]), np.empty(0))
        self.assertEqual(encoder.snapshot_history(), (1, 2, 2))
        encoder.reset()
        state = encoder.encode(np.array([2]), np.empty(0))
        self.assertEqual(encoder.snapshot_history(), (2,))
        expected = self.model.extract_perceptual_signals([2, 1])["s_final"][0, :4]
        np.testing.assert_array_equal(state.vector[:4], expected)

    def test_projected_circuit_and_stage_inputs_match_full_and_cut_replay(self):
        del self.model.params["W_out"], self.model.params["b_out"]
        encoder = NeuralPerceptualEncoder(self.model, vocab_size=6, ctx_len=4, proj_dim=4,
                                          max_window=10, append_raw_tail=1)
        encoder.fit_unsupervised([self.doc[:40]])

        def factory(seed):
            env = TextCorpusSeqEnv(self.doc, vocab_size=6, seed=seed, ctx_len=4, cap=12)
            return connect_world(env, action_space=tuple(range(6)))

        cfg = SystemConfig(rounds=1, steps_per_round=24, max_episode_steps=12, horizon=1,
                           max_history=1, seed=5, experience_tree=True)
        system = build_search_system(factory, cfg, encoder=encoder, value_aggregation="path",
                                     circuit_memory=True, node_circuit_gpu=False, stage_search=True)
        with patch.object(encoder, "encode", wraps=encoder.encode) as observe:
            rows = system.collect_round(24)
            self.assertEqual(observe.call_count, 26)
            self.assertEqual(rows[0].obs.shape, (5,))
            self.assertEqual(rows[0].info["rc_memory"][0].shape, (encoder.dim,))
            self.assertEqual(len(rows[1].info["encoder_history"]), 4)
            self.assertEqual(len(rows[13].info["encoder_history"]), 4)
            self.assertEqual(len(rows[11].info["encoder_history"]), 10)
            observe.reset_mock()
            replay = system.encode_transitions(rows)
            self.assertEqual(observe.call_count, 26)
            for row, frame in zip(replay, system.experience_tree.frames):
                np.testing.assert_array_equal(row.state.as_array()[:encoder.dim], frame.before)
                np.testing.assert_array_equal(row.next_state.as_array()[:encoder.dim], frame.after)
            short = system.encode_transitions(rows[5:8])
            for a, b in zip(replay[5:8], short):
                np.testing.assert_array_equal(a.state.as_array(), b.state.as_array())
                np.testing.assert_array_equal(a.next_state.as_array(), b.next_state.as_array())
            with patch.object(system.stage_bridge, "fit", wraps=system.stage_bridge.fit) as fit:
                system.fit(rows)
                self.assertEqual(fit.call_args.args[0][0].obs.shape, (encoder.dim,))
                self.assertEqual(rows[0].obs.shape, (5,))
            observe.reset_mock()
            result = system.evaluate(worlds=2, seed_base=101)
            self.assertEqual(result["mean_steps"], 12)
            self.assertEqual(observe.call_count, 26)

    def test_same_width_transform_keeps_detached_frames_with_reused_buffers(self):
        class Environment:
            action_space = (0, 1)
            obs_dim = 1

            def reset(self):
                self.obs = np.zeros(1)
                return self.obs

            def step(self, action):
                self.obs += 1
                return self.obs, Signal(), bool(self.obs[0] == 4)

        class Transform(IdentityEncoder):
            def reset(self):
                self.buffer = np.zeros(1)

            def encode(self, obs, history):
                self.buffer[:] = obs + 10
                return State(self.buffer)

        system = build_search_system(lambda seed: Environment(), SystemConfig(
            experience_tree=True, max_episode_steps=4, horizon=1,
        ), encoder=Transform(1), node_circuit_gpu=False)
        rows = system.collect_round(4)
        np.testing.assert_array_equal([r.obs[0] for r in rows], [0, 1, 2, 3])
        frames = system.experience_tree.frames
        np.testing.assert_array_equal([r.before[0] for r in frames], [10, 11, 12, 13])
        replay = system.encode_transitions(rows)
        np.testing.assert_array_equal([r.state.vector[0] for r in replay], [10, 11, 12, 13])
        np.testing.assert_array_equal([r.next_state.vector[0] for r in replay], [11, 12, 13, 14])
