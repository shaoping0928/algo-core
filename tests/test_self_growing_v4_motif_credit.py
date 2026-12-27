"""Regression cases for transfer credit, holdout references and motif recovery."""
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import LearningCore, UnifiedSelfGrowingAgent
from core.self_growing.v4.edits import _build_wire_prev_program, _split_balanced_sign
from core.self_growing.v4.graph import GraphNode
from core.self_growing.v4.learning_core import LiftedMotifBank


def _distance(a="a", b="b"):
    diff = ExprNode("call", "sub", (ExprNode("var", a), ExprNode("var", b)))
    return ExprNode("call", "abs", (diff,))


class TestMotifCredit(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)
        self.bank = LiftedMotifBank()
        self.ag = UnifiedSelfGrowingAgent(
            ["x", "a", "b"], ("y",), learning_core=LearningCore(motifs=self.bank), seed=123
        )

    def _seed_motif(self):
        mid = self.bank.harvest_from_expr(_distance())[0]
        for _ in range(3):
            self.bank.record_outcome(mid, True, 0.35)
        return mid

    def _install(self, *, stateful=False, source="x"):
        expr = ExprNode("var", source)
        if stateful:
            prog, deps, _ = _build_wire_prev_program("add_accum", None, 0.0)
        else:
            prog = RuleProgram.compile(expr, bias=1.5, limit=64)
            deps = (source,)
        nid = self.ag.graph.allocate_node_id()
        origin = self.ag.kernel.charge_cost(0.0, phase="edit", kind="compose", target=nid)
        node = GraphNode(
            node_id=nid, target_port="y", program=prog, image=prog.tape, deps=deps,
            edit_kind="wire_prev" if stateful else "compose", origin_ref=origin,
            canonical_key="incumbent_" + source, expr_tree=None if stateful else expr,
            status="consolidated", stateful=stateful, bias=0.0 if stateful else 1.5,
        )
        self.assertTrue(self.ag.graph.register_node(node))
        return nid

    def _feed(self, steps, *, noise=0.0, use_residual=False):
        for _ in range(steps):
            a, b, z = self.rng.normal(size=3)
            if use_residual:
                x = z
                y = x + 1.5 + 0.4 * abs(a - b)
            else:
                x = abs(a - b) + noise * z
                y = 2 * x + 1
            self.ag.settle(self.ag.predict((x, a, b)), float(y), allow_edits=False)

    def test_calibration_winner_does_not_pay_or_credit_unused_residual(self):
        mid = self._seed_motif()
        self._install()
        self._feed(54)
        editor = self.ag.editor
        with patch.object(editor, "_register_stateless_candidate", wraps=editor._register_stateless_candidate) as register:
            node = editor._edit_tune("y")
        self.assertTrue(editor._last_motif_seeds)
        self.assertEqual(register.call_args.kwargs["extra_min_rel_gain"], 0.0)
        self.assertEqual(node.deps, ("x",))
        self.assertNotIn(node.node_id, editor.pending_motifs)
        self.assertNotIn(node.node_id, editor.pending_chunk_motifs)
        self._feed(24)
        self.assertTrue(node.is_active)
        self.assertEqual(self.bank.motifs[mid].uses, 3)

    def test_actual_residual_gets_credit_once_after_promotion(self):
        mid = self._seed_motif()
        self._install()
        self._feed(54, use_residual=True)
        node = self.ag.editor._edit_tune("y")
        self.assertEqual(self.ag.editor.pending_motifs[node.node_id], mid)
        self.assertEqual(self.bank.motifs[mid].wins, 3)
        self._feed(24, use_residual=True)
        self.assertTrue(node.is_active)
        self.assertEqual(self.bank.motifs[mid].wins, 4)

    def test_unwireable_incumbent_still_competes_on_identical_holdout(self):
        self._feed(40, noise=0.02)
        editor = self.ag.editor
        inc = editor._edit_compose("y")
        self._feed(14, noise=0.02)
        self.assertEqual(inc.status, "provisional")
        self._seed_motif()
        with patch.object(editor, "_register_stateless_candidate", wraps=editor._register_stateless_candidate) as register:
            self.assertIsNone(editor._edit_compose("y"))
        self.assertEqual(register.call_count, 1)
        mat_tr, _, mat_va, y_va = register.call_args.args[5:9]
        self.assertNotIn(inc.node_id, mat_tr)
        np.testing.assert_allclose(mat_va[inc.node_id], y_va)

    def test_stateful_reference_uses_only_recorded_outputs_on_balanced_rows(self):
        nid = self._install(stateful=True)
        for i in range(32):
            self.ag.settle(self.ag.predict((i, 0, 0)), -1.0 if i < 16 else 1.0, allow_edits=False)
        frames = self.ag.graph.history
        mat = {"x": np.arange(len(frames))}
        y = np.asarray([f.targets["y"] for f in frames])
        refs = self.ag.editor._validation_only("y", frames, mat)
        tr, _, _, va, _ = _split_balanced_sign(mat, y, y, validation_only=refs)
        self.assertNotIn(nid, tr)
        np.testing.assert_allclose(va[nid], [frames[i].node_values[nid] for i in va["x"]])
        # A missing historical prediction cannot be reconstructed with today's live register.
        frames[-1].node_values.pop(nid)
        refs = self.ag.editor._validation_only("y", frames, mat)
        self.assertTrue(np.isnan(refs[nid][-1]))

    def test_late_stateless_dependencies_are_replayed_without_changing_history(self):
        self._feed(14)
        frames = self.ag.graph.history
        before = [dict(f.node_values) for f in frames]
        parent = self._install()
        child = self._install(source=parent)
        refs = self.ag.editor._validation_only("y", frames, {})
        np.testing.assert_allclose(refs[child], [row["x"] + 3.0 for row in before])
        self.assertEqual([f.node_values for f in frames], before)

    def test_one_circuit_counts_once_and_rediscovery_requires_fresh_validation(self):
        mid = self._seed_motif()
        self.assertEqual(self.bank.motifs[mid].harvest_count, 1)
        for _ in range(4):
            self.bank.record_outcome(mid, False, -0.02)
        self.assertEqual(self.bank.motifs[mid].status, "dormant")
        rediscovery = ExprNode("call", "add", (_distance("u", "v"), _distance("q", "r")))
        self.assertEqual(self.bank.harvest_from_expr(rediscovery).count(mid), 1)
        motif = self.bank.motifs[mid]
        self.assertEqual((motif.harvest_count, motif.wins, motif.uses), (2, 3, 7))
        self.assertEqual(motif.status, "provisional")
        self.assertIn(motif, self.bank.top_motifs())
        saved = LiftedMotifBank.from_dict(self.bank.to_dict())
        saved.record_outcome(mid, True, 0.35)
        self.assertEqual(saved.motifs[mid].status, "provisional")
        saved.record_outcome(mid, True, 0.35)
        self.assertEqual(saved.motifs[mid].status, "consolidated")
