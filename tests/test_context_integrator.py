import os
import sys
import unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for dp, _, _ in os.walk(os.path.join(ROOT, "core")):
    if "__pycache__" not in dp:
        sys.path.insert(0, dp)

from context_integrator import ContextualIntegrator
from learnable_ssm_policy import LearnableStateSpacePolicy
from structural_memory import HierarchicalChunkMemory
from substrate_bundle import StructuralSubstrateBundle


class ContextualIntegratorTests(unittest.TestCase):
    def test_multi_cue_intersection_disambiguation_and_no_amnesia(self):
        # Synthetic two-domain stream where cue 10 is ambiguous between domain 1 (11 -> 20,21)
        # and domain 2 (12 -> 30,31), separated by long stretches of neutral filler (1..5).
        rng = np.random.RandomState(42)
        seq = []
        for _ in range(120):
            # Domain 1 episode: cues 10, 11 followed 15-35 steps later by targets 20, 21
            seq.extend([10, 1, 2, 11] + rng.randint(1, 6, size=18).tolist() + [20, 3, 21, 4, 22])
            # Domain 2 episode: cues 10, 12 followed 15-35 steps later by targets 30, 31
            seq.extend([10, 2, 3, 12] + rng.randint(1, 6, size=18).tolist() + [30, 4, 31, 1, 32])
        arr = np.asarray(seq, dtype=np.int32)

        ci = ContextualIntegrator(
            n_units=40, vocab_size=40, forward_window=36, min_cooc=5, min_pmi=0.4,
        ).fit_unit_stream(arr, stride=1, max_centers=50_000)

        # 1. Domain 1 context followed by 40 neutral filler steps -> early cues MUST survive!
        ci.reset()
        ci.observe_units([10, 11] + [1, 2, 3, 4] * 10, source="external")
        llr1 = ci.contextual_atom_llr()
        self.assertGreater(llr1.get(20, 0.0), llr1.get(30, 0.0))
        self.assertGreater(llr1.get(20, 0.0), 0.5)

        # 2. Domain 2 context disambiguates cue 10 toward target 30 instead of 20!
        ci.reset()
        ci.observe_units([10, 12] + [1, 2, 3, 4] * 10, source="external")
        llr2 = ci.contextual_atom_llr()
        self.assertGreater(llr2.get(30, 0.0), llr2.get(20, 0.0))

        # 3. Realization adaptation: once target 30 is self-emitted repeatedly, its drive drops
        #    while unexpressed domain-2 target 31 stays elevated!
        s30_before = llr2[30]
        s31_before = llr2.get(31, 0.0)
        for _ in range(3):
            ci.observe_units([30], source="self")
        llr2_after = ci.contextual_atom_llr()
        self.assertLess(llr2_after.get(30, 0.0), s30_before)
        self.assertGreater(llr2_after.get(31, 0.0), llr2_after.get(30, 0.0) * 0.8)
        self.assertGreater(s31_before, 0.0)

    def test_bundle_integrates_context_across_long_boundary(self):
        # Construct a 2-topic stream with distinct episodes separated by neutral gaps,
        # where both topics share the exact same local boundary [2, 3, 4, 5] before
        # diverging to topic-A continuation (20, 21) vs topic-B continuation (30, 31).
        rng = np.random.RandomState(7)
        seq = []
        for ep in range(160):
            # Inter-episode gap of neutral tokens (1..4) so Topic A & Topic B do not bleed
            seq.extend(rng.randint(1, 5, size=55).tolist())
            if ep % 2 == 0:
                seq.extend([10, 11, 1, 12, 13, 2, 3, 4, 1, 2, 3, 4, 5, 20, 21, 6, 7])
            else:
                seq.extend([14, 15, 1, 16, 17, 2, 3, 4, 1, 2, 3, 4, 5, 30, 31, 6, 7])
        arr = np.asarray(seq, dtype=np.int32)

        bundle = StructuralSubstrateBundle.fit_parallel(
            arr, vocab_size=40, n_workers=2, n_classes=12, n_singletons=4,
            feature_dim=8, max_chunks_per_level=32, n_chunk_classes=8,
            build_stage_model=False, post_fit_noise_prune=False, seed=42,
        )
        self.assertIsNotNone(bundle.context_integrator)
        ctrl = bundle.make_controller(use_arbitrator=False)

        # Prompt A ends with identical local context [2, 3, 4, 5] as Prompt B!
        prompt_a = [10, 11, 1, 12, 13, 2, 3, 4, 1, 2, 3, 4, 5]
        prompt_b = [14, 15, 1, 16, 17, 2, 3, 4, 1, 2, 3, 4, 5]

        bundle.temp_memory.reset()
        ha = np.zeros(8, dtype=float)
        for s in prompt_a:
            bundle.temp_memory.observe(s, source="external")
            ha = bundle.class_policy.update_slow_state(ha, s)
        acts_a, _, _ = ctrl.decide_distribution(prompt_a[-4:], ha, k=4)

        bundle.temp_memory.reset()
        hb = np.zeros(8, dtype=float)
        for s in prompt_b:
            bundle.temp_memory.observe(s, source="external")
            hb = bundle.class_policy.update_slow_state(hb, s)
        acts_b, _, _ = ctrl.decide_distribution(prompt_b[-4:], hb, k=4)

        # Identical last 4 tokens [2, 3, 4, 5], yet long-range integrated context selects 20 vs 30!
        self.assertEqual(acts_a[0], 20)
        self.assertEqual(acts_b[0], 30)

    def test_stateful_context_policy_kogge_stone_inplace_and_long_range_readout(self):
        from stateful_context_policy import StatefulContextPolicy, _kogge_stone_ema

        # 1. Verify vectorized Kogge-Stone EMA is bit-exact against serial recurrence
        rng = np.random.RandomState(123)
        X = rng.randn(512, 16).astype(np.float32)
        h0 = rng.randn(16).astype(np.float32)
        for g in (0.60, 0.90, 0.982):
            H_ks = _kogge_stone_ema(X, g, h0)
            H_ref = np.zeros_like(X)
            prev = h0.copy()
            for t in range(len(X)):
                prev = g * prev + (1.0 - g) * X[t]
                H_ref[t] = prev
            self.assertTrue(np.allclose(H_ks, H_ref, atol=2e-4))

        # 2. Verify standalone StatefulContextPolicy (ZERO n-gram lookup!) resolves
        #    two different macro-contexts ending with identical 6-step local bridge!
        seq = []
        for ep in range(200):
            seq.extend(rng.randint(1, 5, size=20).tolist())
            if ep % 2 == 0:
                seq.extend([10, 11, 12, 10, 11, 1, 2, 3, 4, 5, 6, 20, 21])
            else:
                seq.extend([15, 16, 17, 15, 16, 1, 2, 3, 4, 5, 6, 30, 31])
        arr = np.asarray(seq, dtype=np.int32)
        emb = rng.randn(40, 24).astype(np.float32)
        emb[0] = 0.0

        sp = StatefulContextPolicy(vocab_size=40, embed_dim=24, gate_dim=64, lr=0.025).fit_stream(
            arr, emb, sample_stride=1, max_samples=50_000,
        )
        # In-place mutation check: observe() keeps the SAME PersistentContextState object
        sp.reset_state()
        st_ref = sp.state
        for s in [10, 11, 12, 10, 11, 1, 2, 3, 4, 5, 6]:
            sp.observe(s, source="external")
        self.assertIs(sp.state, st_ref)
        pred_a = sp.predict_symbol_map(k=5)

        # Forked lookahead child modifies copy in-place without corrupting parent state
        snap_before = sp.state.h_fast.copy()
        child_st = sp.fork_step(sp.state, 20, is_self=True)
        self.assertTrue(np.allclose(sp.state.h_fast, snap_before))
        self.assertFalse(np.allclose(child_st.h_fast, snap_before))

        sp.reset_state()
        for s in [15, 16, 17, 15, 16, 1, 2, 3, 4, 5, 6]:
            sp.observe(s, source="external")
        pred_b = sp.predict_symbol_map(k=5)

        # Identical last 6 tokens [1, 2, 3, 4, 5, 6], yet persistent node state cleanly predicts 20 vs 30!
        self.assertGreater(pred_a.get(20, 0.0), pred_a.get(30, 0.0))
        self.assertGreater(pred_b.get(30, 0.0), pred_b.get(20, 0.0))

        # 3. Verify 2nd-order nonlinear XOR/bilinear context-gated transition interaction:
        #    (Ctx A, Local L1) -> 25,  (Ctx A, Local L2) -> 26
        #    (Ctx B, Local L1) -> 26,  (Ctx B, Local L2) -> 25
        #    Provably impossible for any 1st-order linear additive model, cleanly solved by
        #    our 2nd-order context gate q = tanh(x_loc P_loc) * sigmoid(z_ctx P_ctx)!
        xor_seq = []
        for ep in range(320):
            xor_seq.extend(rng.randint(1, 5, size=14).tolist())
            m = ep % 4
            if m == 0:
                xor_seq.extend([10, 11, 10, 11, 1, 2, 8, 25, 1])   # Ctx A + L1(8) -> 25
            elif m == 1:
                xor_seq.extend([10, 11, 10, 11, 1, 2, 9, 26, 1])   # Ctx A + L2(9) -> 26
            elif m == 2:
                xor_seq.extend([15, 16, 15, 16, 1, 2, 8, 26, 1])   # Ctx B + L1(8) -> 26
            else:
                xor_seq.extend([15, 16, 15, 16, 1, 2, 9, 25, 1])   # Ctx B + L2(9) -> 25
        sp_xor = StatefulContextPolicy(
            vocab_size=40, embed_dim=24, gate_dim=64, lr=0.025, seed=7,
        ).fit_stream(np.asarray(xor_seq, dtype=np.int32), emb, sample_stride=1, max_samples=50_000, epochs=25)

        for prefix, want, avoid in [
            ([10, 11, 10, 11, 1, 2, 8], 25, 26),
            ([10, 11, 10, 11, 1, 2, 9], 26, 25),
            ([15, 16, 15, 16, 1, 2, 8], 26, 25),
            ([15, 16, 15, 16, 1, 2, 9], 25, 26),
        ]:
            sp_xor.reset_state()
            for tok in prefix:
                sp_xor.observe(tok, source="external")
            p_map = sp_xor.predict_symbol_map(k=6)
            self.assertGreater(p_map.get(want, 0.0), p_map.get(avoid, 0.0))
            lbf = sp_xor.context_log_bayes_factor()
            self.assertIsNotNone(lbf)
            self.assertGreater(float(lbf[want]), float(lbf[avoid]))

    def test_selective_associative_scan_and_gpu_cpu_training_parity(self):
        from stateful_context_policy import StatefulContextPolicy, _selective_associative_scan

        # 1. Exact parity of parallel associative selective scan vs serial recurrence
        rng = np.random.RandomState(55)
        X = rng.randn(400, 16).astype(np.float32)
        wg = rng.uniform(0.01, 1.0, size=400).astype(np.float32)
        h0 = rng.randn(16).astype(np.float32)
        H_par = _selective_associative_scan(X, wg, base_alpha=0.22, h0=h0)
        H_ref = np.zeros_like(X)
        prev = h0.copy()
        for t in range(len(X)):
            w = float(np.clip(0.22 * wg[t], 0.0, 0.95))
            prev = (1.0 - w) * prev + w * X[t]
            H_ref[t] = prev
        self.assertTrue(np.allclose(H_par, H_ref, atol=2e-4))

        # 2. Exact CPU vs OpenCL GPU training parity on identical batch & seed
        emb = rng.randn(64, 16).astype(np.float32)
        emb[0] = 0.0
        sp_cpu = StatefulContextPolicy(vocab_size=64, embed_dim=16, gate_dim=32, batch_size=64, use_gpu=False, seed=9)
        sp_gpu = StatefulContextPolicy(vocab_size=64, embed_dim=16, gate_dim=32, batch_size=64, use_gpu=True, seed=9)
        sp_cpu.configure_embeddings(emb)
        sp_gpu.configure_embeddings(emb)
        if sp_gpu._ensure_gpu_trainer(64):
            Xl = rng.randn(64, sp_cpu.loc_dim).astype(np.float32) * 0.2
            Zc = rng.randn(64, sp_cpu.ctx_dim).astype(np.float32) * 0.2
            tc = rng.randint(1, 64, size=64, dtype=np.int32)
            tp = rng.randint(1, 64, size=64, dtype=np.int32)
            yb = rng.randint(1, 64, size=64, dtype=np.int32)
            for _ in range(3):
                lc = sp_cpu._cpu_train_batch(Xl, Zc, tc, tp, yb)
                lg = sp_gpu._gpu_train_batch(Xl, Zc, tc, tp, yb, read_loss=True)
                self.assertAlmostEqual(lc, lg, places=3)
            sp_gpu._sync_weights_from_gpu()
            for pname in ("E_dyn_", "P_loc_", "P_ctx_", "P_h2_", "P_ctx2_", "W_q_"):
                self.assertTrue(
                    np.allclose(getattr(sp_cpu, pname), getattr(sp_gpu, pname), atol=3e-4),
                    msg=f"GPU/CPU mismatch on {pname}",
                )
            sp_gpu.close_gpu()

    def test_whole_chunk_commitment_prevents_half_chunk_splice(self):
        # Verify ContextualIntegrator commits to completing multi-symbol chunk (20, 21)
        # once its context-promoted entry atom 20 is emitted in self-mode, and clears after 21.
        ci = ContextualIntegrator(n_units=45, vocab_size=40, forward_window=20, min_cooc=2, min_pmi=0.2)
        chunk_to_atoms = {i: (i,) for i in range(40)}
        chunk_to_atoms[40] = (20, 21)
        ci._configure_unit_metadata(chunk_to_atoms)
        ci.forward_graph_ = {10: [(40, 2.0)], 11: [(40, 2.0)]}
        ci.unit_salience_ = np.ones(45, dtype=np.float32)
        ci.is_salient_ = np.ones(45, dtype=bool)
        ci.is_salient_[0] = False
        ci._fitted = True

        ci.reset()
        ci.observe_units([10, 11], source="external")
        ci.update_chunk_commitment(20, is_self=True)
        nxt_a, c_str = ci.committed_continuation()
        self.assertEqual(nxt_a, 21)
        self.assertGreater(c_str, 0.5)

        # Emitting expected atom 21 completes and clears the commitment
        ci.update_chunk_commitment(21, is_self=True)
        nxt_after, _ = ci.committed_continuation()
        self.assertEqual(nxt_after, 0)

    def test_learnable_ssm_gpu_cpu_bptt_parity_and_long_range_memory(self):
        rng = np.random.RandomState(17)
        V, D, H, B, T = 48, 16, 32, 16, 8
        emb = rng.randn(V, D).astype(np.float32) * 0.5
        emb[0] = 0.0

        # 1. Exact CPU vs OpenCL GPU 8-step BPTT parity for 1-layer, 2-layer, & 3-layer
        for n_lay in (1, 2, 3):
            m_cpu = LearnableStateSpacePolicy(
                vocab_size=V, embed_dim=D, hidden_dim=H, num_layers=n_lay, bptt_len=T, batch_streams=B,
                lr=0.005, use_gpu=False, seed=13,
            )
            m_gpu = LearnableStateSpacePolicy(
                vocab_size=V, embed_dim=D, hidden_dim=H, num_layers=n_lay, bptt_len=T, batch_streams=B,
                lr=0.005, use_gpu=True, seed=13,
            )
            m_cpu.init_params(init_embeddings=emb)
            m_gpu.init_params(init_embeddings=emb)
            if m_gpu._ensure_gpu_trainer(B, T):
                self.assertIsNotNone(
                    m_gpu._gpu._k_gru_proj_fused,
                    msg="OpenCL BPTT parity test must exercise the fused recurrent forward kernel",
                )
                s1_cpu = np.zeros((B, H), dtype=np.float32)
                s2_cpu = np.zeros((B, H), dtype=np.float32) if n_lay >= 2 else None
                s3_cpu = np.zeros((B, H), dtype=np.float32) if n_lay >= 3 else None
                for step in range(3):
                    t_in = rng.randint(0, V, size=(T, B), dtype=np.int32)
                    t_tg = rng.randint(0, V, size=(T, B), dtype=np.int32)
                    t_tg[0, 0] = 0
                    t_tg[-1, -1] = 0
                    lc, s1_cpu, s2_cpu, s3_cpu, _ = m_cpu._cpu_bptt_step(
                        t_in, t_tg, s_init=s1_cpu, s2_init=s2_cpu, s3_init=s3_cpu,
                    )
                    lg = m_gpu._gpu_bptt_step(t_in, t_tg, reset_hidden=(step == 0), read_loss=True)
                    self.assertAlmostEqual(lc, lg, places=3)
                m_gpu._sync_weights_from_gpu()
                for pname in m_cpu._param_names:
                    attr = f"{pname}_"
                    self.assertTrue(
                        np.allclose(getattr(m_cpu, attr), getattr(m_gpu, attr), atol=5e-4),
                        msg=f"BPTT(L={n_lay}) GPU/CPU mismatch on {attr}: max_diff={np.max(np.abs(getattr(m_cpu, attr) - getattr(m_gpu, attr))):.6f}",
                    )
                m_gpu.close_gpu()

        # 2. Pure in-place state dynamics solve a 16-step delayed long-range context memory task!
        # Stream rule: Cue A (1) or Cue B (2), followed by 14 identical distractor tokens (5..8),
        # then trigger (3) -> must predict Target A (10) if Cue A or Target B (11) if Cue B!
        seq: list[int] = []
        distractors = [5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6]
        for _ in range(1200):
            cue = 1 if rng.rand() < 0.5 else 2
            tgt = 10 if cue == 1 else 11
            seq.append(cue)
            seq.extend(distractors)
            seq.append(3)
            seq.append(tgt)
        pol = LearnableStateSpacePolicy(
            vocab_size=16, embed_dim=16, hidden_dim=32,
            bptt_len=34, batch_streams=16, lr=0.015, use_gpu=True, seed=5,
        )
        pol.fit_stream(seq, epochs=24)
        pol.close_gpu()

        # Verify pure IN-PLACE state update & non-mutating fork_step
        for cue, expected_tgt in ((1, 10), (2, 11)):
            pol.reset_state()
            st_obj_id = id(pol.state)
            pol.observe(cue)
            for d_tok in distractors:
                pol.observe(d_tok)
            snap = pol.state.s.copy()
            child = pol.fork_step(pol.state, 3)
            self.assertEqual(id(pol.state), st_obj_id)
            self.assertTrue(np.allclose(pol.state.s, snap))
            pred_map = pol.predict_symbol_map(state=child, k=4)
            best_sym = max(pred_map.items(), key=lambda kv: kv[1])[0]
            self.assertEqual(best_sym, expected_tgt, msg=f"Failed 16-step memory for cue={cue}: {pred_map}")

    def test_future_observation_targets_and_training_parity(self):
        B, T, V = 8, 8, 24
        rng = np.random.default_rng(15)
        stream = rng.integers(1, V, size=(B, T + 4), dtype=np.int32)
        features = rng.normal(size=(V, 5)).astype(np.float32)
        baseline = LearnableStateSpacePolicy(V, embed_dim=8, hidden_dim=32, num_layers=2, use_gpu=False)
        probe = LearnableStateSpacePolicy(V, embed_dim=8, hidden_dim=32, num_layers=2, use_gpu=False)
        coupled = LearnableStateSpacePolicy(V, embed_dim=8, hidden_dim=32, num_layers=2, use_gpu=False)
        gpu = LearnableStateSpacePolicy(V, embed_dim=8, hidden_dim=32, num_layers=2, use_gpu=True)
        for model in (baseline, probe, coupled, gpu):
            model.init_params()
        for model in (probe, coupled, gpu):
            model.configure_future_observation_loss(features, positions_per_window=3, update_state=model is not probe)
        first, targets = coupled._future_targets(stream, 0, T, 2)
        self.assertEqual(first, 2 * B)
        expected = np.concatenate((features[stream[:, 4:7].T], features[stream[:, 6:9].T]), axis=-1)
        np.testing.assert_array_equal(targets, expected.reshape(-1, 10))
        self.assertIsNone(coupled._future_targets(stream, T, T, 0))
        center = np.arange(10, dtype=np.float32)
        scale = np.linspace(0.5, 2.0, 10, dtype=np.float32)
        for model in (probe, coupled, gpu):
            model.configure_future_observation_loss(
                features, span_starts=(1, 3), target_normalization=(center, scale),
                positions_per_window=3, update_state=model is not probe,
            )
        first, targets = coupled._future_targets(stream, 0, T, 2)
        pooled = np.stack([np.concatenate((features[stream[:, t + 1:t + 3]].mean(axis=1),
                                           features[stream[:, t + 3:t + 5]].mean(axis=1)), axis=1)
                           for t in range(2, 5)])
        self.assertEqual(first, 2 * B)
        np.testing.assert_allclose(targets, (pooled.reshape(-1, 10) - center) / scale, atol=1e-6)
        tokens, next_tokens = stream[:, :T].T.copy(), stream[:, 1:T + 1].T.copy()
        gpu_available = gpu._ensure_gpu_trainer(B, T)
        try:
            for _ in range(4):
                baseline._cpu_bptt_step(tokens, next_tokens)
                probe._cpu_bptt_step(tokens, next_tokens, future=(first, targets))
                coupled._cpu_bptt_step(tokens, next_tokens, future=(first, targets))
                if gpu_available:
                    gpu._gpu_bptt_step(tokens, next_tokens, reset_hidden=True, future=(first, targets))
            for name in baseline._param_names:
                np.testing.assert_array_equal(getattr(baseline, f"{name}_"), getattr(probe, f"{name}_"))
            self.assertFalse(np.array_equal(coupled.W_x_, probe.W_x_))
            if gpu_available:
                gpu._sync_weights_from_gpu()
                for name in coupled._param_names:
                    np.testing.assert_allclose(getattr(coupled, f"{name}_"), getattr(gpu, f"{name}_"), atol=5e-4)
        finally:
            gpu.close_gpu()

    def test_residual_swiglu_matches_reference_gradients(self):
        rng = np.random.default_rng(31)
        settings = dict(vocab_size=45, embed_dim=16, hidden_dim=32, num_layers=2,
                        fw_dim=16, chunk_vocab_size=6)
        baseline = LearnableStateSpacePolicy(**settings, use_gpu=False)
        cpu = LearnableStateSpacePolicy(**settings, ffn_dim=19, use_gpu=False)
        gpu = LearnableStateSpacePolicy(**settings, ffn_dim=19, use_gpu=True)
        for model in (baseline, cpu, gpu):
            model.init_params()
        probe = rng.normal(0, 0.5, (5, cpu.hidden_dim)).astype(np.float32)
        np.testing.assert_array_equal(cpu._ffn_forward(probe)[0], probe)
        for name in baseline._param_names:
            np.testing.assert_array_equal(getattr(baseline, f"{name}_"), getattr(cpu, f"{name}_"))
        cpu.W_ffn_out_[:] = gpu.W_ffn_out_[:] = rng.normal(0, 0.1, cpu.W_ffn_out_.shape)
        for token in (1, 2, 3, 4):
            old = baseline.observe(token, chunk_id=45)
            state = cpu.observe(token, chunk_id=45)
            expected, _ = cpu._ffn_forward(baseline._effective_readout_vec(old, self_mode=False))
            np.testing.assert_allclose(cpu._effective_readout_vec(state, self_mode=False), expected, atol=1e-7)

        steps, streams = 9, 8
        if not gpu._ensure_gpu_trainer(streams, steps):
            self.skipTest("No OpenCL GPU available on this host")
        try:
            tokens = rng.integers(0, cpu.vocab_size, size=(steps, streams), dtype=np.int32)
            targets = rng.integers(0, cpu.vocab_size, size=tokens.shape, dtype=np.int32)
            chunks = rng.integers(0, cpu.chunk_vocab_size, size=tokens.shape, dtype=np.int32)
            gpu_loss = gpu._gpu_bptt_step(tokens, targets, chk_in=chunks, reset_hidden=True, read_loss=True)
            cpu_loss, *_ = cpu._cpu_bptt_step(tokens, targets, chk_in=chunks)
            self.assertAlmostEqual(cpu_loss, gpu_loss, places=5)
            for name in ("W_ffn_in", "W_ffn_out", "W_out", "W_x", "W_x2", "W_fw_out"):
                moment = cpu._adam_m[name]
                self.assertGreater(float(np.linalg.norm(moment)), 0.0)
                actual = gpu._gpu.read_buffer(gpu._gpu_bufs[f"g_{name}"], np.empty_like(moment))
                np.testing.assert_allclose(actual, 10 * moment, atol=2e-6, rtol=2e-3)
        finally:
            gpu.close_gpu()

    def test_top_down_feedback_matches_live_state_and_gpu_bptt(self):
        rng = np.random.default_rng(17)
        steps, streams = 9, 8
        config = dict(vocab_size=64, embed_dim=16, hidden_dim=32, num_layers=2,
                      top_down_rank=7, fw_dim=16, fw_heads=4, fw_slow_heads=2,
                      chunk_vocab_size=5)
        cpu = LearnableStateSpacePolicy(**config, use_gpu=False)
        gpu = LearnableStateSpacePolicy(**config, use_gpu=True)
        cpu.init_params()
        gpu.init_params()
        # With both factors active, a stale upper state changes the lower trajectory.
        feedback = rng.normal(0, 0.09, cpu.W_top_down_out_.shape)
        cpu.W_top_down_out_[:] = gpu.W_top_down_out_[:] = feedback
        incoming = rng.integers(1, 64, size=(2, steps, streams), dtype=np.int32)
        labels = rng.integers(1, 64, size=incoming.shape, dtype=np.int32)
        chunks = rng.integers(0, 5, size=incoming.shape, dtype=np.int32)
        x = cpu.E_[incoming[0]] + cpu.E_chunk_[chunks[0]]
        zero = np.zeros((streams, cpu.hidden_dim), dtype=np.float32)
        s1_seq, s2_seq, _, _ = cpu._cpu_coupled_fwd(x, zero, zero)
        for t, (symbol, chunk) in enumerate(zip(incoming[0, :, 0], chunks[0, :, 0])):
            chunk_id = cpu.vocab_size + int(chunk) - 1 if chunk else 0
            fork = cpu.fork_step(cpu.state, int(symbol), chunk_id=chunk_id)
            live = cpu.observe(int(symbol), chunk_id=chunk_id)
            np.testing.assert_array_equal(fork.s, live.s)
            np.testing.assert_array_equal(fork.s2, live.s2)
            np.testing.assert_allclose(live.s, s1_seq[t, 0], atol=1e-6)
            np.testing.assert_allclose(live.s2, s2_seq[t, 0], atol=1e-6)

        if not gpu._ensure_gpu_trainer(streams, steps):
            self.skipTest("No OpenCL GPU available on this host")
        try:
            s1 = s2 = memory = None
            for step, (tokens, targets, chunk_ids) in enumerate(zip(incoming, labels, chunks)):
                cpu_loss, s1, s2, _, memory = cpu._cpu_bptt_step(
                    tokens, targets, s_init=s1, s2_init=s2, M_init=memory, chk_in=chunk_ids,
                )
                gpu_loss = gpu._gpu_bptt_step(
                    tokens, targets, chk_in=chunk_ids, reset_hidden=(step == 0), read_loss=True,
                )
                self.assertAlmostEqual(cpu_loss, gpu_loss, places=5)
                for name, expected in (("s_cur", s1), ("s2_cur", s2), ("M_cur", memory)):
                    actual = gpu._gpu.read_buffer(gpu._gpu_bufs[name], np.empty_like(expected))
                    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-3)
                if step == 0:
                    for name in ("W_top_down_in", "W_top_down_out", "W_x2", "U_s"):
                        moment = cpu._adam_m[name]
                        self.assertGreater(float(np.linalg.norm(moment)), 0.0)
                        grad = gpu._gpu.read_buffer(gpu._gpu_bufs[f"g_{name}"], np.empty_like(moment))
                        np.testing.assert_allclose(grad, 10 * moment, atol=2e-6, rtol=2e-3)
        finally:
            gpu.close_gpu()

    def test_fast_weight_gpu_cpu_parity_and_oneshot_associative_recall(self):
        rng = np.random.RandomState(29)
        V, D, H, B, T = 40, 16, 32, 16, 10
        emb = rng.randn(V, D).astype(np.float32) * 0.5
        emb[0] = 0.0

        # 1. Exact GPU vs CPU BPTT parity for Fast-Weight + Dual-Stream Chunk + 2L/3L
        for n_lay, fw_d, c_voc, heads, slow_heads in (
            (2, 16, 20, 1, 0), (3, 32, 0, 1, 0), (1, 24, 12, 1, 0), (2, 64, 20, 4, 2),
        ):
            decay = (0.98, 0.995) if slow_heads else (0.90, 0.995)
            m_cpu = LearnableStateSpacePolicy(
                vocab_size=V, embed_dim=D, hidden_dim=H,
                num_layers=n_lay, fw_dim=fw_d, chunk_vocab_size=c_voc, fw_heads=heads, fw_slow_heads=slow_heads,
                fw_slow_decay=decay,
                bptt_len=T, batch_streams=B, lr=0.005, use_gpu=False, seed=23,
            )
            m_gpu = LearnableStateSpacePolicy(
                vocab_size=V, embed_dim=D, hidden_dim=H,
                num_layers=n_lay, fw_dim=fw_d, chunk_vocab_size=c_voc, fw_heads=heads, fw_slow_heads=slow_heads,
                fw_slow_decay=decay,
                bptt_len=T, batch_streams=B, lr=0.005, use_gpu=True, seed=23,
            )
            m_cpu.init_params(init_embeddings=emb)
            m_gpu.init_params(init_embeddings=emb)
            if m_gpu._ensure_gpu_trainer(B, T):
                s1 = np.zeros((B, H), dtype=np.float32)
                s2 = np.zeros((B, H), dtype=np.float32) if n_lay >= 2 else None
                s3 = np.zeros((B, H), dtype=np.float32) if n_lay >= 3 else None
                M_c = np.zeros((B, *m_cpu.state.M.shape), dtype=np.float32)
                for step in range(3):
                    t_in = rng.randint(0, V, size=(T, B), dtype=np.int32)
                    t_tg = rng.randint(0, V, size=(T, B), dtype=np.int32)
                    t_tg[0, 0] = 0
                    c_in = rng.randint(0, c_voc, size=(T, B), dtype=np.int32) if c_voc > 0 else None
                    lc, s1, s2, s3, M_c = m_cpu._cpu_bptt_step(
                        t_in, t_tg, s_init=s1, s2_init=s2, s3_init=s3, M_init=M_c, chk_in=c_in,
                    )
                    lg = m_gpu._gpu_bptt_step(
                        t_in, t_tg, chk_in=c_in, reset_hidden=(step == 0), read_loss=True,
                    )
                    self.assertAlmostEqual(lc, lg, places=3, msg=f"Loss mismatch L={n_lay} fw={fw_d} C={c_voc}")
                    M_gpu = m_gpu._gpu.read_buffer(m_gpu._gpu_bufs["M_cur"], np.empty_like(M_c))
                    np.testing.assert_allclose(M_c, M_gpu, atol=5e-4)
                m_gpu._sync_weights_from_gpu()
                for pname in m_cpu._param_names:
                    attr = f"{pname}_"
                    diff = float(np.max(np.abs(getattr(m_cpu, attr) - getattr(m_gpu, attr))))
                    self.assertTrue(
                        np.allclose(getattr(m_cpu, attr), getattr(m_gpu, attr), atol=5e-4),
                        msg=f"FW-BPTT(L={n_lay},fw={fw_d},C={c_voc}) GPU/CPU mismatch on {attr}: max_diff={diff:.6f}",
                    )
                m_gpu.close_gpu()

        # 2. One-Shot Associative Recall benchmark: random key->value bindings per episode
        #    Keys in {1..6}, Values in {7..12}, Distractors in {13..16}, Sep=17.
        #    Static weights can only get 1/6 (16.7%); fast-weight M_t must learn one-shot recall!
        seq: list[int] = []
        keys_pool = np.arange(1, 7, dtype=np.int32)
        vals_pool = np.arange(7, 13, dtype=np.int32)
        for _ in range(1800):
            ks = rng.choice(keys_pool, size=3, replace=False).tolist()
            vs = rng.choice(vals_pool, size=3, replace=False).tolist()
            for k_i, v_i in zip(ks, vs):
                seq.extend([k_i, v_i])
            seq.extend([13, 14, 15, 16, 13, 14, 15, 16])
            q_idx = int(rng.randint(0, 3))
            seq.extend([17, ks[q_idx], vs[q_idx], 17])

        pol = LearnableStateSpacePolicy(
            vocab_size=20, embed_dim=16, hidden_dim=48,
            num_layers=1, fw_dim=24, bptt_len=36, batch_streams=16, lr=0.012, use_gpu=True, seed=7,
        )
        pol.fit_stream(seq, epochs=24)
        pol.close_gpu()

        # Evaluate on 40 fresh unseen random episodes + verify strict in-place M_t & non-mutating fork_step
        hits = 0
        for ep in range(40):
            ks = rng.choice(keys_pool, size=3, replace=False).tolist()
            vs = rng.choice(vals_pool, size=3, replace=False).tolist()
            q_idx = ep % 3
            pol.reset_state()
            st_id = id(pol.state)
            for k_i, v_i in zip(ks, vs):
                pol.observe(k_i)
                pol.observe(v_i)
            for d_tok in (13, 14, 15, 16, 13, 14, 15, 16, 17):
                pol.observe(d_tok)
            M_snap = pol.state.M.copy()
            child = pol.fork_step(pol.state, ks[q_idx])
            self.assertEqual(id(pol.state), st_id)
            self.assertTrue(np.allclose(pol.state.M, M_snap))
            self.assertFalse(np.allclose(child.M, M_snap))
            pred_map = pol.predict_symbol_map(state=child, k=4)
            best_sym = max(pred_map.items(), key=lambda kv: kv[1])[0]
            if best_sym == vs[q_idx]:
                hits += 1
        self.assertGreaterEqual(hits, 34, msg=f"One-shot associative recall too low: {hits}/40")

    def test_fast_weight_slow_heads_retain_state_and_fork_independently(self):
        model = LearnableStateSpacePolicy(
            vocab_size=16, fw_dim=64, fw_heads=4, fw_slow_heads=2,
            fw_anchor_blend=0.3, use_gpu=False,
        )
        model.init_params()
        model.W_qvg_.fill(0)
        model.b_qvg_.reshape(4, -1)[:, -3:] = (0.0, -100.0, 0.0)
        model.b_k_.fill(0)
        model.W_k_.fill(0)
        model.b_qvg_.reshape(4, -1)[:, 0] = 1.0
        st = model.state
        matrices = st.M
        matrices[:] = np.eye(16, dtype=np.float32)
        child = model.fork_step(st, 1)
        np.testing.assert_array_equal(matrices, np.broadcast_to(np.eye(16), matrices.shape))
        self.assertFalse(np.shares_memory(child.M, matrices))
        self.assertIs(model.observe(1), st)
        self.assertIs(st.M, matrices)
        np.testing.assert_array_equal(st.M, child.M)
        np.testing.assert_allclose(st.M[:, 0, 0], [0.5, 0.5, 0.9475, 0.9475], atol=1e-6)
        model.pin_macro_anchor()
        self.assertTrue(np.isfinite(model._effective_readout_vec(st, self_mode=True)).all())
        for _ in range(47):
            model.observe(1)
        self.assertLess(float(st.M[0, 0, 0]), 1e-12)
        self.assertGreater(float(st.M[-1, 0, 0]), 0.07)
        model.reset_state()
        self.assertFalse(model.state.M.any())

    def test_dual_stream_chunk_matching_exact_equivalence(self):
        # Verify HierarchicalChunkMemory.match_stream_chunks matches match_suffix_units at every step
        rng = np.random.RandomState(41)
        motifs = [
            [2, 3, 4], [5, 6, 7, 8], [9, 10], [11, 12, 13], [14, 15],
        ]
        stream: list[int] = []
        for _ in range(400):
            m = motifs[int(rng.randint(0, len(motifs)))]
            stream.extend(m)
            if rng.rand() < 0.25:
                stream.append(int(rng.randint(0, 18)))
        cm = HierarchicalChunkMemory(
            vocab_size=20, max_levels=2, max_chunks_per_level=24,
            min_pair_count=4, min_pmi=0.8, max_chunk_len=4,
            enable_chunk_classes=False, seed=41,
        ).fit(stream)
        self.assertGreater(cm.n_multi_chunks, 0)

        test_seq = stream[:260]
        vec_out = cm.match_stream_chunks(test_seq, slice_len=37)
        self.assertEqual(len(vec_out), len(test_seq))
        expected = np.zeros(len(test_seq), dtype=np.int32)
        for i in range(len(test_seq)):
            mu = cm.match_suffix_units(test_seq[max(0, i - 5) : i + 1])
            if mu and mu[0] >= cm.vocab_size:
                expected[i] = int(mu[0] - cm.vocab_size + 1)
        self.assertTrue(
            np.array_equal(vec_out, expected),
            msg=f"Mismatch positions: {np.flatnonzero(vec_out != expected)[:10].tolist()}",
        )
        self.assertGreater(int(np.count_nonzero(vec_out)), 50)


if __name__ == "__main__":
    unittest.main()
