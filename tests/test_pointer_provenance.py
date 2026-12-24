import pickle
import unittest
from dataclasses import replace
from unittest.mock import patch

from core.arch import InternalControlConfig, ReferenceRuleController
from core.arch.provenance import ProvenanceLog
from core.arch.stage_recall import _Successor, _stage_symbol
from probes.pointer_condition_probe import _controller, _issue, _samples
from probes.pointer_subgoal_transfer import _examples
from tests.test_internal_control import discovery
from tests.test_pointer_retention import learner
from tests.test_pointer_search import controller, load, teach


def tracked():
    config = _controller(True).rules.config
    options = config.discovery
    control = replace(options.control, provenance="queries")
    return ReferenceRuleController(path_search=replace(
        config, discovery=replace(options, control=control)))


class PointerProvenanceTests(unittest.TestCase):
    def test_reversal_links_two_versions_without_changing_predictions_or_credit(self):
        model, plain = tracked(), _controller(True)
        for rows, context, actual in _samples(7, "reversal", 128):
            self.assertEqual(_issue(model, rows, context, learn=True),
                             _issue(plain, rows, context, learn=True))
            self.assertEqual(model.observe_result(context, actual),
                             plain.observe_result(context, actual))
            a, b = model.rules.internal_control, plain.rules.internal_control
            self.assertEqual((a.last, a.credits), (b.last, b.credits))
        self.assertIsNone(b.provenance)
        self.assertEqual((a.stats, a.effects), (b.stats, b.effects))
        self.assertEqual(model.rules.discovery_state.study, plain.rules.discovery_state.study)
        log = a.provenance
        first, second = (next(r for r in log.events(i) if r.kind == "study") for i in (18, 98))
        self.assertEqual((first.version, second.version), (18, 98))
        self.assertEqual(first.details["expression"], second.details["expression"])
        self.assertEqual((first.phase, first.work, first.details["gain"]), ("review", 32, 0))
        self.assertEqual([p.fact.index for p in first.parents if p.lane == "pointer.read"],
                         [i for i in range(3, 19) for _ in range(2)])
        checks = log.users(first.ref)
        self.assertEqual([r.ref.fact.index for r in checks], list(range(19, 83)))
        self.assertEqual([r.ref.fact.index for r in log.users(second.ref)], list(range(99, 129)))
        self.assertEqual(checks[15].details["status_after"], "supported")
        self.assertEqual(checks[-1].details["status_before"], "supported")
        self.assertEqual(checks[-1].details["status_after"], "rejected")
        self.assertFalse(checks[-1].details["hit"])
        check = checks[0]
        self.assertEqual(check.details["inputs"], [["F", "P"], ["F", "U"]])
        self.assertEqual(check.details["selected"], 1)
        self.assertTrue(check.details["hit"])
        reads = [log.get(p) for p in check.parents if p.lane == "pointer.read"]
        self.assertEqual([r.details["prediction"] for r in reads], check.details["parent_values"])
        self.assertTrue(all(not r.details["voted"] for r in reads))
        answer = log.get(log.fact(19).op("pointer.answer", 0))
        self.assertIn(answer.ref, check.parents)
        self.assertEqual(answer.details["prediction"], -1)
        self.assertEqual(answer.details["actual"], check.details["prediction"])

    def test_masked_study_has_work_and_inputs_but_no_rule_version(self):
        model = tracked()
        for rows, context, actual in _samples(7, "masked", 19):
            _issue(model, rows, context, learn=True)
            model.observe_result(context, actual)
        log = model.rules.internal_control.provenance
        event, = [r for r in log.events(18) if r.kind == "study"]
        self.assertIsNone(event.version)
        self.assertEqual(event.details["result"], "no_candidate")
        self.assertEqual(event.work, 32)
        self.assertEqual(sum(p.lane == "pointer.read" for p in event.parents), 32)
        self.assertFalse(log.users(event.ref))

    def test_unseen_cue_abstains_even_though_both_parents_were_observed(self):
        model = tracked()
        for step, (rows, context, actual) in enumerate(_samples(7, "alias", 19), 1):
            if step == 19:
                context = (*context[:2], "?")
            _issue(model, rows, context, learn=True)
            model.observe_result(context, actual)
        log = model.rules.internal_control.provenance
        event = log.get(log.fact(19).op("pointer.condition", 0))
        self.assertEqual(event.status, "abstained")
        self.assertEqual(event.details["scores"], [.5, .5])
        self.assertEqual(len(event.details["parent_values"]), 2)
        self.assertIsNone(event.details["selected"])
        self.assertIsNone(event.details["hit"])

    def test_failed_shadow_has_no_receipt_and_retry_records_only_live_query(self):
        config = learner("shadow").rules.config
        options = config.discovery
        control = replace(options.control, provenance="live")
        model = ReferenceRuleController(max_rules=8, path_search=replace(
            config, discovery=replace(options, control=control)))
        for step, (rows, ctx, actual) in enumerate(_examples(17, None, None), 1):
            _issue(model, rows, ctx, learn=True)
            preview = getattr(model.rules.pending[0], "retention_preview", None)
            if preview is not None:
                break
            model.observe_result(ctx, actual)
        self.assertIsNotNone(preview)
        with patch.object(preview.internal_control.ledger, "append", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                model.observe_result(ctx, actual)
        self.assertFalse(model.rules.internal_control.provenance.events(step))
        model.observe_result(ctx, actual)
        self.assertTrue(model.rules.internal_control.provenance.events(step))
        self.assertFalse(preview.internal_control.provenance.events(step))

    def test_retry_restore_no_reexecution_or_invented_parent(self):
        model = tracked()
        for rows, context, actual in _samples(7, "alias", 18):
            _issue(model, rows, context, learn=True)
            model.observe_result(context, actual)
        _issue(model, [(999, 0)], context, learn=True)
        rules = pickle.loads(pickle.dumps(model.rules))
        study = rules.discovery_state.study
        with patch.object(type(study), "predict", side_effect=AssertionError):
            with patch.object(ProvenanceLog, "appended", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    rules.settle(context, actual)
            self.assertFalse(rules.internal_control.provenance.events(19))
            self.assertIs(rules.discovery_state.study, study)
            rules.settle(context, actual)
        log = rules.internal_control.provenance
        check = log.get(log.fact(19).op("pointer.condition", 0))
        self.assertEqual((check.status, check.reason), ("unobserved", "missing_parent"))
        self.assertIsNone(check.details["hit"])
        self.assertEqual((check.details["checked"], check.details["compared"]), (1, 0))
        self.assertFalse(any(p.lane == "pointer.read" for p in check.parents))
        self.assertEqual(log.get(check.parents[0]).kind, "study")
        with self.assertRaises(RuntimeError):
            rules.settle(context, actual)
        rules.forecast(model.tree, context)
        rules.audit_condition(model.tree, context)
        self.assertIs(log, rules.internal_control.provenance)
        self.assertFalse(log.events(20))

    def test_host_uses_sparse_frame_addresses_and_no_second_log(self):
        model = tracked()
        log = ProvenanceLog("frames", capacity=2)
        for step, (rows, context, actual) in enumerate(_samples(7, "alias", 21), 1):
            _issue(model, rows, context, learn=True)
            batch = log.collect(step * 5)
            batch.addresses = {node: step * 5 - 1 for node in model.rules.pending[0].records}
            model.rules.settle(context, actual, provenance=batch)
            log.commit(batch)
            if step == 19:
                check = log.get(log.fact(95).op("pointer.condition", 0))
                self.assertEqual(check.parents[0].fact.index, 90)
                self.assertEqual(check.version, 18)
                self.assertEqual(log.get(check.parents[0]).kind, "study")
                read = log.get(log.fact(95).op("pointer.read", 0))
                self.assertEqual(read.reads, ((94, 95),))
        self.assertFalse(model.rules.internal_control.provenance.events(21))
        check = log.get(log.fact(105).op("pointer.condition", 0))
        self.assertTrue(check.details["source_unavailable"])
        self.assertEqual(check.details["source_step"], 18)
        self.assertTrue(all(p.fact.index == 105 for p in check.parents))

    def test_host_without_control_preserves_the_actual_route(self):
        model = controller(min_confirmations=1)
        value = _Successor((1.25, 0.))
        for key in ("a", "b"):
            load(model, (key, value))
            teach(model, [key], value)
        leaf, = load(model, ("c", value))
        rules = model.rules
        rules.forecast(model.tree, ["c"], learn=True, record_reads=True)
        log = ProvenanceLog("host")
        batch = log.collect(11)
        batch.addresses[leaf] = 8
        batch.symbol = _stage_symbol
        rules.settle(["c"], value, provenance=batch)
        log.commit(batch)
        read, answer = log.events(11)
        self.assertEqual(read.reads, ((8, 9),))
        self.assertIn(read.ref, answer.parents)
        self.assertEqual(read.details["prediction"], [1.25, 0.])
        self.assertEqual(answer.details["actual"], [1.25, 0.])
        self.assertTrue(answer.details["hit"])
        self.assertIsNone(batch.clock)

    def test_delay_cost_and_evicted_sources_do_not_require_reflection(self):
        model = controller(min_confirmations=1, discovery=discovery(
            provenance="tiny", log_capacity=2, cost=.001))
        for step, actual in enumerate((7, 7, 7, 0), 1):
            load(model, (step, 7))
            teach(model, [step], actual, 0)
        policy = model.rules.internal_control
        self.assertFalse(policy.ledger.facts)
        log = policy.provenance
        issued = [r for r in log.events(4) if r.ref.lane == "pointer"]
        delayed = [r for r in log.events(4) if r.kind == "credit"]
        self.assertEqual(len(delayed), 3)
        self.assertEqual(sum(r.details["gain"] for r in issued + delayed), -1)
        self.assertEqual([r.cost for r in issued], [op.cost for op in policy.last])
        for record, credit in zip(delayed, policy.credits, strict=True):
            ref = log.fact(credit.step).op("pointer", credit.index)
            self.assertIn(ref, record.parents)
            self.assertEqual(log.status(ref), "expired")

    def test_cancel_and_skip_do_not_invent_reads(self):
        for invalid in (" ", True):
            with self.assertRaises(ValueError):
                InternalControlConfig(provenance=invalid)
        model = controller(discovery=discovery(provenance="skips", budget=0))
        load(model, ("a", "x"))
        model.forecast(["a"], learn=True)
        load(model, ("b", "y"))
        self.assertFalse(model.rules.internal_control.provenance.events(1))
        teach(model, ["b"], "y", 0)
        stop, answer = model.rules.internal_control.provenance.events(1)
        self.assertEqual((stop.kind, stop.reason, stop.work), ("stop", "budget", 0))
        self.assertEqual((answer.status, answer.parents), ("skipped", (stop.ref,)))
        self.assertEqual(answer.details["trials"], 0)
