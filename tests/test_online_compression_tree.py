import unittest

import numpy as np

from tests.test_context_integrator import LearnableStateSpacePolicy
from online_compression_tree import HierarchicalObservationForecast


class OnlineCompressionTreeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.ids = rng.integers(0, 12, (4, 92), dtype=np.int32)
        features = rng.normal(size=(12, 5)).astype(np.float32)
        features[0] = 0
        self.forecast = HierarchicalObservationForecast(features, span=4, detail_levels=2)
        self.forecast.fit(self.ids[:, :60])

    def model(self, use_gpu=False):
        model = LearnableStateSpacePolicy(vocab_size=12, embed_dim=6, hidden_dim=8, num_layers=2,
                                          use_gpu=use_gpu, seed=17)
        model.init_params()
        model.configure_history_forecast(self.forecast)
        return model

    def test_incremental_directions_match_training_and_are_causal(self):
        history = self.forecast.block_directions(self.ids)
        changed = self.ids.copy()
        changed[:, 36:] = (changed[:, 36:] + 1) % 12
        np.testing.assert_array_equal(history[:, :10], self.forecast.block_directions(changed)[:, :10])
        for row, expected in zip(self.ids, history):
            tree = self.forecast.start()
            for index, token in enumerate(row):
                np.testing.assert_allclose(tree.direction, expected[index // 4], atol=5e-7, rtol=0)
                self.forecast.observe(tree, token)
            roots = sorted((root for root in tree.roots if root is not None), key=lambda n: n.start)
            self.assertEqual([node.start for node in roots], [0, *(node.end for node in roots[:-1])])
            self.assertEqual(roots[-1].end, 92)

    def test_fork_does_not_write_live_tree_and_commits_match(self):
        model = self.model()
        model.W_history_.fill(0.1)
        for token in self.ids[0, :15]:
            model.observe(token)
        live = model.state
        old_direction = live.history_tree.direction.copy()
        token = self.ids[0, 15]
        fork = model.fork_step(live, token)
        self.assertEqual(live.history_tree.steps, 15)
        self.assertEqual(fork.history_tree.steps, 16)
        np.testing.assert_array_equal(live.history_tree.direction, old_direction)
        model.observe(token, source="self")
        np.testing.assert_array_equal(live.s, fork.s)
        np.testing.assert_array_equal(live.s2, fork.s2)
        np.testing.assert_array_equal(live.history_tree.direction, fork.history_tree.direction)

    def test_history_projection_receives_matching_cpu_gpu_update(self):
        cpu, gpu = self.model(), self.model(use_gpu=True)
        incoming = np.ascontiguousarray(self.ids[:, :20].T)
        targets = np.ascontiguousarray(self.ids[:, 1:21].T)
        directions = self.forecast.block_directions(self.ids)
        history = np.ascontiguousarray(directions[:, np.arange(20) // 4].transpose(1, 0, 2))
        cpu._cpu_bptt_step(incoming, targets, history=history)
        self.assertGreater(np.linalg.norm(cpu.W_history_), 0.0)
        if not gpu._ensure_gpu_trainer(4, 20):
            self.skipTest("No OpenCL GPU available on this host")
        try:
            gpu._gpu_bptt_step(incoming, targets, history=history, reset_hidden=True)
            gpu._sync_weights_from_gpu()
            for name in cpu._param_names:
                np.testing.assert_allclose(getattr(cpu, f"{name}_"), getattr(gpu, f"{name}_"),
                                           atol=5e-4, rtol=0, err_msg=name)
        finally:
            gpu.close_gpu()

    def test_live_updates_match_the_conditioned_training_recurrence(self):
        model = self.model()
        model.W_history_[...] = np.random.default_rng(5).normal(scale=0.05, size=model.W_history_.shape)
        tokens = self.ids[:2]
        direction = self.forecast.block_directions(tokens)[:, np.arange(tokens.shape[1]) // 4]
        x = model.E_[tokens].copy()
        x[tokens == 0] = 0
        x += direction @ model.W_history_
        zeros = np.zeros((len(tokens), model.hidden_dim), dtype=np.float32)
        layer = model._cpu_gru_layer_fwd
        fast, _, _ = layer(x.transpose(1, 0, 2), model.W_x_, model.b_x_, model.U_s_, model.b_s_, zeros)
        slow, _, _ = layer(fast, model.W_x2_, model.b_x2_, model.U_s2_, model.b_s2_, zeros)
        for index, row in enumerate(tokens):
            model.reset_state()
            for step, token in enumerate(row):
                state = model.observe(token, source="self" if step % 2 else "external")
                np.testing.assert_allclose(state.s, fast[step, index], atol=1e-6, rtol=0)
                np.testing.assert_allclose(state.s2, slow[step, index], atol=1e-6, rtol=0)
