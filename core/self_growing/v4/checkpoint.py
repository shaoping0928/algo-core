"""Versioned, F1-safe JSON Checkpointing for v4 Agents and Persistent Meta-Controllers.

Supports full round-trip persistence and seamless resume of:
  - ``MetaControlAgent`` (grown ``Tape`` meta-rules, 4-quadrant slow history, steady-state gate, RNG)
  - ``UnifiedSelfGrowingAgent`` (unified DAG, ``Tape`` bytecodes + stateful ``image``s,
    ``EpisodicMemoryBank``, ``EditScheduler``, ``ActivityField``, ``PassiveField`` and deferred forecasts,
    ``SelfPlasticityController``)
  - ``UnifiedControlAgent`` (embedded unified agent, System-1/System-2 utility EMAs,
    control mask, online scale trackers, F5 episode ratchet history, RNG)

Every checkpoint writes an atomic ``.tmp`` -> replace JSON file stamped with a format/version
header plus a human-inspectable ``learned_summary`` section showing learned rules and meta-rules.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from core.arch.provenance import FactRef, OperationRecord, OperationRef

from ..ledger import GrowthCreditStats, ProvenanceLedger
from ..operators import ExprNode
from ..program import RuleProgram
from ..tape import Tape
from .activity import ActivityConfig, ActivityField, _Site
from .edits import AtomicGraphEditor, EditScheduler, _ArmStats
from .graph import GraphNode, HistoryFrame, UnifiedGraph
from .kernel import UnifiedKernel, UnifiedKernelConfig, _DeferredPrediction
from .contract import StandardOutcomeContract
from .rule_experience import RuleFact, RuleRun
from .learning_core import ContextualMetaStrategy, LearningCore, LiftedMotifBank
from .lifted import LiftedOperatorBank
from .memory import EpisodicMemoryBank, MemoryCase, WritePolicy
from .metacontrol import (
    INTERNAL_FEATURE_NAMES,
    InternalStateMonitor,
    MetaControlAgent,
    MetaControlConfig,
    SelfPlasticityConfig,
    SelfPlasticityController,
    audit_meta_rules,
)
from .passive import PassiveConfig, PassiveField, PassiveSite, PassiveTrace, PassiveTrial

if TYPE_CHECKING:
    from .agent import UnifiedControlAgent, UnifiedControlConfig, UnifiedSelfGrowingAgent


CHECKPOINT_FORMAT = "algo_core.self_growing.v4.checkpoint"
CHECKPOINT_VERSION = 1


# ---------------------------------------------------------------------------
# Low-level lossless codecs
# ---------------------------------------------------------------------------

def _enc_rng(rng: np.random.Generator) -> Dict[str, Any]:
    return rng.bit_generator.state


def _dec_rng(state: Mapping[str, Any]) -> np.random.Generator:
    rng = np.random.default_rng()
    rng.bit_generator.state = dict(state)
    return rng


def _enc_tuple_key(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_enc_tuple_key(x) for x in obj]
    return obj


def _dec_tuple_key(obj: Any) -> Any:
    if isinstance(obj, list):
        return tuple(_dec_tuple_key(x) for x in obj)
    return obj


def _enc_expr(expr: Optional[ExprNode]) -> Optional[Dict[str, Any]]:
    if expr is None:
        return None
    val = _enc_tuple_key(expr.value)
    return {
        "kind": expr.kind,
        "value": val,
        "args": [_enc_expr(a) for a in expr.args],
    }


def _dec_expr(data: Optional[Mapping[str, Any]]) -> Optional[ExprNode]:
    if data is None:
        return None
    return ExprNode(
        kind=str(data["kind"]),
        value=_dec_tuple_key(data["value"]),
        args=tuple(_dec_expr(a) for a in data.get("args", ())),  # type: ignore[misc]
    )


def _enc_tape(tape: Tape) -> Dict[str, Any]:
    return {"cells": list(tape.cells), "base": int(tape.base)}


def _dec_tape(data: Mapping[str, Any]) -> Tape:
    return Tape(tuple(data["cells"]), int(data["base"]))


def _enc_program(prog: RuleProgram) -> Dict[str, Any]:
    return {
        "tape": _enc_tape(prog.tape),
        "inputs": [[str(nm), int(pos)] for nm, pos in prog.inputs],
        "output": int(prog.output),
        "split": int(prog.split),
        "limit": int(prog.limit),
    }


def _dec_program(data: Mapping[str, Any]) -> RuleProgram:
    return RuleProgram(
        tape=_dec_tape(data["tape"]),
        inputs=tuple((str(nm), int(pos)) for nm, pos in data["inputs"]),
        output=int(data["output"]),
        split=int(data["split"]),
        limit=int(data["limit"]),
    )


def _enc_fact_ref(ref: FactRef) -> Dict[str, Any]:
    return {"stream": ref.stream, "index": int(ref.index)}


def _dec_fact_ref(data: Mapping[str, Any]) -> FactRef:
    return FactRef(str(data["stream"]), int(data["index"]))


def _enc_op_ref(ref: OperationRef) -> Dict[str, Any]:
    return {"fact": _enc_fact_ref(ref.fact), "lane": ref.lane, "index": int(ref.index)}


def _dec_op_ref(data: Mapping[str, Any]) -> OperationRef:
    return FactRef(str(data["fact"]["stream"]), int(data["fact"]["index"])).op(
        str(data["lane"]), int(data["index"])
    )


def _enc_op_record(rec: OperationRecord) -> Dict[str, Any]:
    return {
        "ref": _enc_op_ref(rec.ref),
        "kind": rec.kind,
        "phase": rec.phase,
        "status": rec.status,
        "parents": [_enc_op_ref(p) for p in rec.parents],
        "reads": [list(r) for r in rec.reads],
        "layout": rec.layout,
        "target": rec.target,
        "version": rec.version,
        "reason": rec.reason,
        "work": rec.work,
        "cost": rec.cost,
        "details": dict(rec.details),
    }


def _dec_op_record(data: Mapping[str, Any]) -> OperationRecord:
    return OperationRecord(
        ref=_dec_op_ref(data["ref"]),
        kind=str(data["kind"]),
        phase=str(data["phase"]),
        status=str(data["status"]),
        parents=tuple(_dec_op_ref(p) for p in data.get("parents", ())),
        reads=tuple((int(a), int(b)) for a, b in data.get("reads", ())),
        layout=data.get("layout"),
        target=data.get("target"),
        version=data.get("version"),
        reason=data.get("reason"),
        work=data.get("work"),
        cost=data.get("cost"),
        details=dict(data.get("details", {})),
    )


# ---------------------------------------------------------------------------
# Graph, Memory, Ledger, Scheduler, ActivityField, Editor codecs
# ---------------------------------------------------------------------------

def _enc_node(nd: GraphNode) -> Dict[str, Any]:
    return {
        "node_id": nd.node_id,
        "target_port": nd.target_port,
        "program": _enc_program(nd.program),
        "image": _enc_tape(nd.image),
        "deps": list(nd.deps),
        "edit_kind": nd.edit_kind,
        "origin_ref": _enc_op_ref(nd.origin_ref),
        "canonical_key": nd.canonical_key,
        "expr_tree": _enc_expr(nd.expr_tree),
        "scale": float(nd.scale),
        "bias": float(nd.bias),
        "stateful": bool(nd.stateful),
        "label": nd.label,
        "status": nd.status,
        "shadow_trials": int(nd.shadow_trials),
        "shadow_util_gain_sum": float(nd.shadow_util_gain_sum),
        "shadow_err_sum": float(nd.shadow_err_sum),
        "shadow_ref_err_sum": float(nd.shadow_ref_err_sum),
        "shadow_cost_sum": float(nd.shadow_cost_sum),
        "shadow_gains": [float(v) for v in nd.shadow_gains],
        "live_uses": int(nd.live_uses),
        "live_gain_sum": float(nd.live_gain_sum),
        "live_cost_sum": float(nd.live_cost_sum),
        "royalty_gain": float(nd.royalty_gain),
        "recent_err_ema": float(nd.recent_err_ema),
        "recent_util_ema": float(nd.recent_util_ema),
        "recent_errs": [float(v) for v in nd.recent_errs],
        "selection_losses": [[float(loss), float(base)] for loss, base in nd.selection_losses],
        "live_window_gains": [float(v) for v in nd.live_window_gains],
        "consolidated_windows": int(nd.consolidated_windows),
        "wake_count": int(nd.wake_count),
        "bad_streak": int(nd.bad_streak),
        "created_step": int(nd.created_step),
        "faults": int(nd.faults),
        **({"workspace_updates": [
            [name, _enc_expr(expr)] for name, expr in nd.workspace_updates
        ]} if nd.workspace_updates else {}),
    }


def _dec_node(data: Mapping[str, Any]) -> GraphNode:
    target_port = data.get("target_port")
    return GraphNode(
        node_id=str(data["node_id"]),
        target_port=None if target_port is None else str(target_port),
        program=_dec_program(data["program"]),
        image=_dec_tape(data["image"]),
        deps=tuple(str(d) for d in data["deps"]),
        edit_kind=str(data["edit_kind"]),
        origin_ref=_dec_op_ref(data["origin_ref"]),
        canonical_key=str(data["canonical_key"]),
        expr_tree=_dec_expr(data.get("expr_tree")),
        scale=float(data["scale"]),
        bias=float(data["bias"]),
        stateful=bool(data["stateful"]),
        label=str(data.get("label", "")),
        status=str(data["status"]),
        shadow_trials=int(data["shadow_trials"]),
        shadow_util_gain_sum=float(data["shadow_util_gain_sum"]),
        shadow_err_sum=float(data["shadow_err_sum"]),
        shadow_ref_err_sum=float(data["shadow_ref_err_sum"]),
        shadow_cost_sum=float(data["shadow_cost_sum"]),
        shadow_gains=[float(v) for v in data.get("shadow_gains", ())],
        live_uses=int(data["live_uses"]),
        live_gain_sum=float(data["live_gain_sum"]),
        live_cost_sum=float(data["live_cost_sum"]),
        royalty_gain=float(data["royalty_gain"]),
        recent_err_ema=float(data["recent_err_ema"]),
        recent_util_ema=float(data["recent_util_ema"]),
        recent_errs=[float(v) for v in data.get("recent_errs", ())],
        selection_losses=[(float(loss), float(base)) for loss, base in data.get("selection_losses", ())],
        live_window_gains=[float(v) for v in data.get("live_window_gains", ())],
        consolidated_windows=int(data["consolidated_windows"]),
        wake_count=int(data["wake_count"]),
        bad_streak=int(data["bad_streak"]),
        created_step=int(data["created_step"]),
        faults=int(data.get("faults", 0)),
        workspace_updates=tuple(
            (str(name), _dec_expr(expr))
            for name, expr in data.get("workspace_updates", ())
        ),
    )


def _enc_memory(mem: EpisodicMemoryBank) -> Dict[str, Any]:
    return {
        "max_slots": int(mem.max_slots),
        "write_cost": float(mem.write_cost),
        "read_cost": float(mem.read_cost),
        "rent_per_step": float(mem.rent_per_step),
        "grace_steps": int(mem.grace_steps),
        "royalty_to_case": float(mem.royalty_to_case),
        "royalty_to_policy": float(mem.royalty_to_policy),
        "_next_policy_num": int(mem._next_policy_num),
        "_next_case_num": int(mem._next_case_num),
        "policies": [
            {
                "policy_id": p.policy_id,
                "target_port": p.target_port,
                "key_names": list(p.key_names),
                "key_scale": [float(v) for v in p.key_scale.tolist()],
                "payload_kind": p.payload_kind,
                "gate_kind": p.gate_kind,
                "gate_threshold": float(p.gate_threshold),
                "match_radius": float(p.match_radius),
                "origin_ref": _enc_op_ref(p.origin_ref),
                "canonical_key": p.canonical_key,
                "status": p.status,
                "created_step": int(p.created_step),
                "shadow_hits": int(p.shadow_hits),
                "shadow_steps": int(p.shadow_steps),
                "shadow_gains": [float(v) for v in p.shadow_gains],
                "live_hits": int(p.live_hits),
                "live_steps": int(p.live_steps),
                "live_gains": [float(v) for v in p.live_gains],
                "writes_made": int(p.writes_made),
                "write_cost_paid": float(p.write_cost_paid),
                "royalty_earned": float(p.royalty_earned),
                "consolidate_windows": int(p.consolidate_windows),
                "_window_gain_sum": float(p._window_gain_sum),
                "_window_hits": int(p._window_hits),
            }
            for p in mem.policies.values()
        ],
        "cases": [
            {
                "case_id": c.case_id,
                "port": c.port,
                "policy_id": c.policy_id,
                "key_names": list(c.key_names),
                "key_vec": [float(v) for v in c.key_vec.tolist()],
                "value": float(c.value),
                "payload_kind": c.payload_kind,
                "created_step": int(c.created_step),
                "last_hit_step": int(c.last_hit_step),
                "hits": int(c.hits),
                "credit": float(c.credit),
                "rent_paid": float(c.rent_paid),
                "net_gain_sum": float(c.net_gain_sum),
            }
            for c in mem.cases.values()
        ],
    }


def _dec_memory(data: Mapping[str, Any]) -> EpisodicMemoryBank:
    mem = EpisodicMemoryBank(
        max_slots=int(data["max_slots"]),
        write_cost=float(data["write_cost"]),
        read_cost=float(data["read_cost"]),
        rent_per_step=float(data["rent_per_step"]),
        grace_steps=int(data["grace_steps"]),
        royalty_to_case=float(data["royalty_to_case"]),
        royalty_to_policy=float(data["royalty_to_policy"]),
    )
    mem._next_policy_num = int(data["_next_policy_num"])
    mem._next_case_num = int(data["_next_case_num"])
    for pd in data.get("policies", ()):
        pol = WritePolicy(
            policy_id=str(pd["policy_id"]),
            target_port=str(pd["target_port"]),
            key_names=tuple(str(k) for k in pd["key_names"]),
            key_scale=np.asarray(pd["key_scale"], dtype=np.float64),
            payload_kind=str(pd["payload_kind"]),
            gate_kind=str(pd["gate_kind"]),
            gate_threshold=float(pd["gate_threshold"]),
            match_radius=float(pd["match_radius"]),
            origin_ref=_dec_op_ref(pd["origin_ref"]),
            canonical_key=str(pd["canonical_key"]),
            status=str(pd["status"]),
            created_step=int(pd["created_step"]),
            shadow_hits=int(pd["shadow_hits"]),
            shadow_steps=int(pd["shadow_steps"]),
            shadow_gains=[float(v) for v in pd.get("shadow_gains", ())],
            live_hits=int(pd["live_hits"]),
            live_steps=int(pd["live_steps"]),
            live_gains=[float(v) for v in pd.get("live_gains", ())],
            writes_made=int(pd["writes_made"]),
            write_cost_paid=float(pd["write_cost_paid"]),
            royalty_earned=float(pd["royalty_earned"]),
            consolidate_windows=int(pd["consolidate_windows"]),
            _window_gain_sum=float(pd.get("_window_gain_sum", 0.0)),
            _window_hits=int(pd.get("_window_hits", 0)),
        )
        mem.policies[pol.policy_id] = pol
    for cd in data.get("cases", ()):
        mc = MemoryCase(
            case_id=str(cd["case_id"]),
            port=str(cd["port"]),
            policy_id=str(cd["policy_id"]),
            key_names=tuple(str(k) for k in cd["key_names"]),
            key_vec=np.asarray(cd["key_vec"], dtype=np.float64),
            value=float(cd["value"]),
            payload_kind=str(cd["payload_kind"]),
            created_step=int(cd["created_step"]),
            last_hit_step=int(cd["last_hit_step"]),
            hits=int(cd["hits"]),
            credit=float(cd["credit"]),
            rent_paid=float(cd["rent_paid"]),
            net_gain_sum=float(cd["net_gain_sum"]),
        )
        mem.cases[mc.case_id] = mc
    return mem


def _enc_workspace(workspace) -> Dict[str, Any]:
    data = workspace.to_dict()
    for row in data["slots"]:
        slot = workspace.slots[row["name"]]
        row["origin_ref"] = (
            _enc_op_ref(slot.origin_ref) if slot.origin_ref is not None else None
        )
    return data


def _dec_workspace(data: Mapping[str, Any]):
    from .workspace import Workspace
    ws = Workspace.from_dict(data)
    for row in data.get("slots", ()):
        if row.get("origin_ref") is not None:
            ws.slots[str(row["name"])].origin_ref = _dec_op_ref(row["origin_ref"])
    return ws


def _enc_graph(graph: UnifiedGraph) -> Dict[str, Any]:
    return {
        "input_names": list(graph.input_names),
        "target_names": list(graph.target_names),
        "max_history": int(graph.max_history),
        "balance_history": graph.balance_history,
        "ema_decay": float(graph.ema_decay),
        "_next_node_num": int(graph._next_node_num),
        "experience": graph.experience.export(),
        "port_mean": {k: float(v) for k, v in graph.port_mean.items()},
        "port_count": {k: int(v) for k, v in graph.port_count.items()},
        "port_err_ema": {k: float(v) for k, v in graph.port_err_ema.items()},
        "port_base_err_ema": {k: float(v) for k, v in graph.port_base_err_ema.items()},
        "port_abs_target_ema": {k: float(v) for k, v in graph.port_abs_target_ema.items()},
        "port_base_losses": {k: [float(x) for x in v] for k, v in graph.port_base_losses.items()},
        "nodes": [[nid, _enc_node(nd)] for nid, nd in graph.nodes.items()],
        "memory": _enc_memory(graph.memory),
        **({"workspace": _enc_workspace(graph.workspace)} if graph.workspace.slots else {}),
        "history": [
            {
                "step": int(f.step),
                "origin_step": f.origin_step,
                "event_kind": f.event_kind,
                "signals": f.signals,
                **({"rules": [asdict(r) for r in f.rules]} if f.rules else {}),
                "node_values": {k: float(v) for k, v in f.node_values.items()},
                "targets": {k: float(v) for k, v in f.targets.items()},
                "residuals": {k: float(v) for k, v in f.residuals.items()},
                **({"responses": {k: [_enc_expr(e) for e in exprs] for k, exprs in f.responses.items()}}
                   if f.responses else {}),
            }
            for f in graph.history
        ],
    }


def _dec_graph(data: Mapping[str, Any]) -> UnifiedGraph:
    mem = _dec_memory(data["memory"])
    g = UnifiedGraph(
        data["input_names"],
        data["target_names"],
        max_history=int(data["max_history"]),
        ema_decay=float(data["ema_decay"]),
        memory=mem,
    )
    g.balance_history = bool(data.get("balance_history", False))
    g._next_node_num = int(data["_next_node_num"])
    g.port_mean = {str(k): float(v) for k, v in data["port_mean"].items()}
    g.port_count = {str(k): int(v) for k, v in data["port_count"].items()}
    g.port_err_ema = {str(k): float(v) for k, v in data["port_err_ema"].items()}
    g.port_base_err_ema = {str(k): float(v) for k, v in data["port_base_err_ema"].items()}
    g.port_abs_target_ema = {str(k): float(v) for k, v in data["port_abs_target_ema"].items()}
    g.port_base_losses = {
        str(k): [float(x) for x in data.get("port_base_losses", {}).get(k, ())]
        for k in g.target_names
    }
    for k, values in data.get("port_base_losses", {}).items():
        g.port_base_losses.setdefault(str(k), [float(x) for x in values])
    for nid, ndata in data.get("nodes", ()):
        g.nodes[str(nid)] = _dec_node(ndata)
    if "workspace" in data:
        g.workspace = _dec_workspace(data["workspace"])
    g.invalidate_topo()
    for fd in data.get("history", ()):
        g.history.append(
            HistoryFrame(
                step=int(fd["step"]),
                origin_step=fd.get("origin_step"),
                event_kind=str(fd.get("event_kind", "frame")),
                signals=dict(fd.get("signals", {})),
                rules=tuple(RuleFact.decode(r) for r in fd.get("rules", ())),
                node_values={str(k): float(v) for k, v in fd["node_values"].items()},
                targets={str(k): float(v) for k, v in fd["targets"].items()},
                residuals={str(k): float(v) for k, v in fd["residuals"].items()},
                responses={str(k): tuple(_dec_expr(e) for e in exprs)
                           for k, exprs in fd.get("responses", {}).items()},
            )
        )
    if "experience" in data:
        g.experience.restore(data["experience"])
    else:
        for frame in g.history:
            g.experience.append(frame)
    return g


def _enc_ledger(
    ledger: ProvenanceLedger,
    *,
    keep_from: int = 0,
    extra_roots: Sequence[OperationRef] = (),
) -> Dict[str, Any]:
    k_from = max(0, min(int(keep_from), len(ledger.ordered_refs)))
    kept_refs = ledger.ordered_refs[k_from:]
    needed_refs: set[OperationRef] = set(kept_refs)
    needed_refs.update(ledger.growth_stats.keys())
    needed_refs.update(extra_roots)
    stack = list(needed_refs)
    while stack:
        cur = stack.pop()
        rec = ledger.records.get(cur)
        if rec is None:
            continue
        for par in rec.parents:
            if par not in needed_refs:
                needed_refs.add(par)
                stack.append(par)

    kept_records = [
        _enc_op_record(rec)
        for ref, rec in ledger.records.items()
        if ref in needed_refs
    ]
    return {
        "stream": ledger.stream,
        "royalty_decay": float(ledger.royalty_decay),
        "royalty_share": float(ledger.royalty_share),
        "keep_from": k_from,
        "ordered_refs": [_enc_op_ref(r) for r in kept_refs],
        "records": kept_records,
        "_lane_counters": [[int(idx), str(lane), int(cnt)] for (idx, lane), cnt in ledger._lane_counters.items()],
        "growth_stats": [
            {
                "origin_ref": _enc_op_ref(st.origin_ref),
                "growth_kind": st.growth_kind,
                "initial_cost": float(st.initial_cost),
                "royalty_earned": float(st.royalty_earned),
                "credit_events": int(st.credit_events),
                "unique_facts_credited": int(st.unique_facts_credited),
            }
            for st in ledger.growth_stats.values()
        ],
        "_credited_pairs": [[_enc_op_ref(o), _enc_fact_ref(f)] for o, f in ledger._credited_pairs],
        "kind_cost": {str(k): float(v) for k, v in ledger.kind_cost.items()},
        "kind_royalty": {str(k): float(v) for k, v in ledger.kind_royalty.items()},
        "kind_count": {str(k): int(v) for k, v in ledger.kind_count.items()},
    }


def _dec_ledger(data: Mapping[str, Any]) -> ProvenanceLedger:
    led = ProvenanceLedger(
        stream=str(data["stream"]),
        royalty_decay=float(data["royalty_decay"]),
        royalty_share=float(data["royalty_share"]),
    )
    for rdata in data.get("records", ()):
        rec = _dec_op_record(rdata)
        led.records[rec.ref] = rec
    led.ordered_refs = [_dec_op_ref(r) for r in data.get("ordered_refs", ())]
    for idx, lane, cnt in data.get("_lane_counters", ()):
        led._lane_counters[(int(idx), str(lane))] = int(cnt)
    for gsd in data.get("growth_stats", ()):
        oref = _dec_op_ref(gsd["origin_ref"])
        led.growth_stats[oref] = GrowthCreditStats(
            origin_ref=oref,
            growth_kind=str(gsd["growth_kind"]),
            initial_cost=float(gsd["initial_cost"]),
            royalty_earned=float(gsd["royalty_earned"]),
            credit_events=int(gsd["credit_events"]),
            unique_facts_credited=int(gsd["unique_facts_credited"]),
        )
    for o_d, f_d in data.get("_credited_pairs", ()):
        led._credited_pairs.add((_dec_op_ref(o_d), _dec_fact_ref(f_d)))
    for k, v in data.get("kind_cost", {}).items():
        led.kind_cost[str(k)] = float(v)
    for k, v in data.get("kind_royalty", {}).items():
        led.kind_royalty[str(k)] = float(v)
    for k, v in data.get("kind_count", {}).items():
        led.kind_count[str(k)] = int(v)
    return led


def _enc_deferred(record: _DeferredPrediction) -> Dict[str, Any]:
    fields = asdict(record)
    for key in ("rule_runs", "credit_runs", "alternatives", "local_changes"):
        if not fields[key]:
            del fields[key]
    if record.passive is None:
        del fields["passive"]
    return fields


def _dec_passive_fields(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Restore the expression nested by asdict in a site or frozen trial."""
    expr = _dec_expr(data["expr"])
    if expr is None:
        raise ValueError("Passive checkpoint entry requires an expression")
    return {**data, "expr": expr}


def _dec_deferred(record: Mapping[str, Any]) -> _DeferredPrediction:
    fields = dict(record)
    for key in ("rule_runs", "credit_runs"):
        fields[key] = tuple(RuleRun.decode(r) for r in fields.get(key, ()))
    for key in ("alternatives", "local_changes"):
        fields[key] = tuple(tuple(r) for r in fields.get(key, ()))
    fields["study_forecasts"] = tuple(tuple(r) for r in fields.get("study_forecasts", ()))
    fields["versions"] = tuple(tuple(r) for r in fields.get("versions", ()))
    fields["readout_changes"] = tuple(tuple(r) for r in fields.get("readout_changes", ()))
    for name in ("node_values", "active", "shadows"):
        fields[name] = tuple(tuple(row) for row in fields[name])
    fields["unavailable_shadows"] = tuple(fields.get("unavailable_shadows", ()))
    if fields.get("paired") is not None:
        fields["paired"] = tuple(fields["paired"])
    trace = fields.get("passive")
    if trace is not None:
        # Use just the trials frozen before the label, even if sites have since changed.
        fields["passive"] = PassiveTrace(
            trials=tuple(PassiveTrial(**_dec_passive_fields(t)) for t in trace["trials"]),
            cost=float(trace["cost"]),
            attempts=int(trace["attempts"]),
        )
    return _DeferredPrediction(**fields)


def _enc_kernel(kernel: UnifiedKernel, *, keep_from: int = 0, extra_roots: Sequence[OperationRef] = ()) -> Dict[str, Any]:
    kernel.ensure_ready()
    # A subclass may override loss/bounded. Saving just the dataclass fields
    # would silently replace that behavior with the standard scorer on load.
    if type(kernel.contract) is not StandardOutcomeContract:
        raise ValueError("Checkpointing custom outcome contracts is not supported yet")
    config = asdict(kernel.config)
    overrides = {}
    if (kernel.contract.probability_ports != kernel.config.probability_ports
            or kernel.contract.output_bounds != kernel.config.output_bounds):
        overrides["outcome_contract"] = asdict(kernel.contract)
    # Preserve the serialized identity of previously frozen learning cores.
    if not config["enable_split_recombination"]:
        del config["enable_split_recombination"]
    if not config["enable_rule_experience"]:
        del config["enable_rule_experience"]
    for key in ("enable_path_credit", "enable_local_evidence", "enable_resource_feedback",
                "enable_capsules", "enable_capacity_shadow", "enable_long_credit",
                "enable_shared_computations", "enable_lifted_operators"):
        if not config[key]:
            del config[key]
    return {
        "config": config,
        **overrides,
        "use_shadow_evidence": bool(kernel.use_shadow_evidence),
        "step_clock": int(kernel.step_clock),
        "_next_deferred_id": kernel._next_deferred_id,
        **({"origin_credit": kernel.origin_credit.export()} if kernel.origin_credit is not None else {}),
        **({"research": kernel.research.export()} if kernel.research is not None else {}),
        **({"contribution": kernel.contribution.summary()} if kernel.contribution else {}),
        **({"paired_readout": kernel.paired_readout.export()} if kernel.paired_readout is not None else {}),
        **({"fair_review": kernel.fair_review.export()} if kernel.fair_review is not None else {}),
        **({"capacity_review": kernel.capacity_review.export()} if kernel.capacity_review is not None else {}),
        "_deferred": [[key, _enc_deferred(fr)] for key, fr in kernel._deferred.items()],
        "total_cost_spent": float(kernel.total_cost_spent),
        "dormant_wait_steps": {str(k): int(v) for k, v in kernel.dormant_wait_steps.items()},
        "ledger": _enc_ledger(kernel.ledger, keep_from=keep_from, extra_roots=extra_roots),
    }


def _dec_kernel(data: Mapping[str, Any], graph: UnifiedGraph) -> UnifiedKernel:
    kcfg = UnifiedKernelConfig(**data["config"])
    contract = None
    if "outcome_contract" in data:
        fields = data["outcome_contract"]
        if not isinstance(fields, Mapping) or set(fields) != {"probability_ports", "output_bounds"}:
            raise ValueError("Invalid checkpoint outcome contract")
        contract = StandardOutcomeContract(**fields)
    led = _dec_ledger(data["ledger"])
    kernel = UnifiedKernel(
        graph,
        kcfg,
        stream=led.stream,
        use_shadow_evidence=bool(data["use_shadow_evidence"]),
        outcome_contract=contract,
    )
    kernel.ledger = led
    kernel.step_clock = int(data["step_clock"])
    kernel._next_deferred_id = int(data.get("_next_deferred_id", 0))
    for key, record in data.get("_deferred", ()):
        kernel._deferred[int(key)] = _dec_deferred(record)
    kernel.total_cost_spent = float(data["total_cost_spent"])
    if kernel.research is not None and "research" in data:
        kernel.research.restore(data["research"])
    if kernel.contribution is not None:
        kernel.contribution.stats.update(data.get("contribution", {}))
    kernel.dormant_wait_steps = {str(k): int(v) for k, v in data["dormant_wait_steps"].items()}
    if kernel.paired_readout is not None and "paired_readout" in data:
        kernel.paired_readout.restore(data["paired_readout"])
    if kernel.fair_review is not None and "fair_review" in data:
        kernel.fair_review.restore(data["fair_review"])
    if kernel.capacity_review is not None and "capacity_review" in data:
        kernel.capacity_review.restore(data["capacity_review"])
    if "origin_credit" in data:
        from .origin_credit import OriginCredit
        kernel.origin_credit = OriginCredit()
        kernel.origin_credit.restore(data["origin_credit"])
    return kernel


def _enc_scheduler(sched: EditScheduler) -> Dict[str, Any]:
    return {
        "rng": _enc_rng(sched.rng),
        "eps_explore": float(sched.eps_explore),
        "decay": float(sched.decay),
        "temperature": float(sched.temperature),
        "arms": [
            [str(p), str(a), int(st.pulls), float(st.reward_ema)]
            for (p, a), st in sched.arms.items()
        ],
        "node_salience": [[str(k), float(v)] for k, v in sched.node_salience.items()],
        **({"resources": sched.resources.export()} if sched.resources is not None else {}),
    }


def _dec_scheduler(data: Mapping[str, Any]) -> EditScheduler:
    sched = EditScheduler(
        eps_explore=float(data["eps_explore"]),
        decay=float(data["decay"]),
        temperature=float(data["temperature"]),
    )
    sched.rng = _dec_rng(data["rng"])
    if "resources" in data:
        from .resource_policy import ResourcePolicy
        sched.resources = ResourcePolicy(data["resources"]["capacity"])
        sched.resources.restore(data["resources"])
    for p, a, pulls, rema in data.get("arms", ()):
        sched.arms[(str(p), str(a))] = _ArmStats(pulls=int(pulls), reward_ema=float(rema))
    for k, v in data.get("node_salience", ()):
        sched.node_salience[str(k)] = float(v)
    return sched


def _enc_activity(field: Optional[ActivityField]) -> Optional[Dict[str, Any]]:
    if field is None:
        return None
    return {
        "config": asdict(field.config),
        "rng": _enc_rng(field.rng),
        "sites": [
            [
                str(port),
                [
                    {
                        "key": _enc_tuple_key(sk),
                        "expr": _enc_expr(site.expr),
                        "excitation": float(site.excitation),
                        "credit": float(site.credit),
                        "effort": float(site.effort),
                    }
                    for sk, site in pool.items()
                ],
            ]
            for port, pool in field.sites.items()
        ],
        "unconfirmed": {str(k): float(v) for k, v in field.unconfirmed.items()},
        "match_allowance": {str(k): float(v) for k, v in field.match_allowance.items()},
        "pending": [
            [str(nid), _enc_node(nd), _enc_op_ref(sref)]
            for nid, (nd, sref) in field.pending.items()
        ],
        "counters": {
            "searches": int(field.searches),
            "trials": int(field.trials),
            "recalled": int(field.recalled),
            "expired": int(field.expired),
            "accepted": int(field.accepted),
            "rejected": int(field.rejected),
            "contexts": int(field.contexts),
            "associations": int(field.associations),
            "transferred": int(field.transferred),
            "match_searches": int(field.match_searches),
        },
    }


def _dec_activity(data: Optional[Mapping[str, Any]], graph_nodes: Mapping[str, GraphNode]) -> Optional[ActivityField]:
    if data is None:
        return None
    cfg = ActivityConfig(**data["config"])
    field = ActivityField(cfg)
    field.rng = _dec_rng(data["rng"])
    for port, entries in data.get("sites", ()):
        pool: Dict[tuple, _Site] = {}
        for ed in entries:
            expr = _dec_expr(ed["expr"])
            assert expr is not None
            key = _dec_tuple_key(ed["key"])
            pool[key] = _Site(
                expr=expr,
                excitation=float(ed["excitation"]),
                credit=float(ed["credit"]),
                effort=float(ed["effort"]),
            )
        field.sites[str(port)] = pool
    field.unconfirmed = {str(k): float(v) for k, v in data.get("unconfirmed", {}).items()}
    field.match_allowance = {str(k): float(v) for k, v in data.get("match_allowance", {}).items()}
    for nid, nd_d, sr_d in data.get("pending", ()):
        nd = graph_nodes[nid] if nid in graph_nodes else _dec_node(nd_d)
        field.pending[str(nid)] = (nd, _dec_op_ref(sr_d))
    cnt = data.get("counters", {})
    field.searches = int(cnt.get("searches", 0))
    field.trials = int(cnt.get("trials", 0))
    field.recalled = int(cnt.get("recalled", 0))
    field.expired = int(cnt.get("expired", 0))
    field.accepted = int(cnt.get("accepted", 0))
    field.rejected = int(cnt.get("rejected", 0))
    field.contexts = int(cnt.get("contexts", 0))
    field.associations = int(cnt.get("associations", 0))
    field.transferred = int(cnt.get("transferred", 0))
    field.match_searches = int(cnt.get("match_searches", 0))
    return field


def _enc_passive(field: PassiveField) -> Dict[str, Any]:
    # Preserve site iteration order. Each expression determines its own tuple key.
    return {
        "config": asdict(field.config),
        "sites": {
            port: [asdict(site) for site in pool.values()]
            for port, pool in field.sites.items()
        },
        "fatigue": {str(k): int(v) for k, v in field.fatigue.items()},
        "counters": dict(field.counters),
    }


def _apply_passive_state(ag: "UnifiedSelfGrowingAgent", data: Mapping[str, Any]) -> None:
    ag.enable_passive(PassiveConfig(**data["config"]))
    field = ag.passive
    assert field is not None
    for port, entries in data["sites"].items():
        pool = {}
        for entry in entries:
            site = PassiveSite(**_dec_passive_fields(entry))
            pool[site.expr.canonical_key()] = site
        field.sites[port] = pool
    field.fatigue = {str(k): int(v) for k, v in data.get("fatigue", {}).items()}
    field.counters.update(data["counters"])


def _enc_editor(editor: AtomicGraphEditor) -> Dict[str, Any]:
    return {
        "min_history": int(editor.min_history),
        "min_rel_val_gain": float(editor.min_rel_val_gain),
        "conditional_gates": bool(editor.conditional_gates),
        "reuse_branches": bool(editor.reuse_branches),
        "forbidden_inputs_by_port": {k: list(v) for k, v in editor.forbidden_inputs_by_port.items()},
        "non_temporal_ports": sorted(editor.non_temporal_ports),
        "balanced_sign_ports": sorted(editor.balanced_sign_ports),
        "isolate_target_ports": bool(editor.isolate_target_ports),
        "inferred_gate_only": {k: list(v) for k, v in editor.inferred_gate_only.items()},
        "gate_only_inputs_by_port": {k: list(v) for k, v in editor.gate_only_inputs_by_port.items()},
        "pending_motifs": {str(k): str(v) for k, v in editor.pending_motifs.items()},
        "pending_chunk_motifs": {str(k): list(v) for k, v in editor.pending_chunk_motifs.items()},
        "pending_entity_contexts": {
            str(eid): [float(x) for x in ctx.tolist()]
            for eid, ctx in editor.pending_entity_contexts.items()
        },
        "pending_strategy_receipts": dict(editor.pending_strategy_receipts),
        **({
            "lifted_bank": editor.lifted_bank.to_dict(_enc_expr, _enc_op_ref),
            "pending_lifted_ops": {
                str(k): list(v) for k, v in editor.pending_lifted_ops.items()
            },
        } if editor.lifted_bank.operators or editor.pending_lifted_ops else {}),
    }


def _apply_editor_state(editor: AtomicGraphEditor, data: Mapping[str, Any]) -> None:
    editor.min_history = int(data["min_history"])
    editor.min_rel_val_gain = float(data["min_rel_val_gain"])
    editor.conditional_gates = bool(data.get("conditional_gates", True))
    editor.reuse_branches = bool(data.get("reuse_branches", True))
    editor.forbidden_inputs_by_port = {str(k): tuple(str(x) for x in v) for k, v in data["forbidden_inputs_by_port"].items()}
    editor.non_temporal_ports = {str(x) for x in data["non_temporal_ports"]}
    editor.balanced_sign_ports = {str(x) for x in data["balanced_sign_ports"]}
    editor.isolate_target_ports = bool(data.get("isolate_target_ports", False))
    editor.inferred_gate_only = {str(k): tuple(v) for k, v in data.get("inferred_gate_only", {}).items()}
    editor.gate_only_inputs_by_port = {str(k): tuple(str(x) for x in v) for k, v in data["gate_only_inputs_by_port"].items()}
    editor.pending_motifs = {str(k): str(v) for k, v in data.get("pending_motifs", {}).items()}
    editor.pending_chunk_motifs = {
        str(k): tuple(str(m) for m in v)
        for k, v in data.get("pending_chunk_motifs", {}).items()
    }
    editor.pending_entity_contexts = {
        str(eid): np.asarray(vec, dtype=np.float64)
        for eid, vec in data.get("pending_entity_contexts", {}).items()
    }
    editor.pending_strategy_receipts = {
        str(eid): int(key) for eid, key in data.get("pending_strategy_receipts", {}).items()
    }
    if "lifted_bank" in data:
        editor.lifted_bank = LiftedOperatorBank.from_dict(
            data["lifted_bank"], _dec_expr, _dec_op_ref
        )
    editor.pending_lifted_ops = {
        str(eid): tuple(str(op) for op in ops)
        for eid, ops in data.get("pending_lifted_ops", {}).items()
    }
    if "pending_strategy_receipts" not in data:
        # Old checkpoints lack proposal-time forecasts. Keep local promotion
        # evidence, but never score today's strategy against a pre-upgrade edit.
        editor.pending_entity_contexts.clear()


# ---------------------------------------------------------------------------
# Meta-Control & Agent codecs
# ---------------------------------------------------------------------------

def _enc_monitor(mon: InternalStateMonitor) -> Dict[str, Any]:
    return {
        "port": mon.port,
        "max_familiar": int(mon.max_familiar),
        "_settled_errs": [float(v) for v in mon._settled_errs],
        "_spreads": [float(v) for v in mon._spreads],
        "_familiar_obs": [[float(x) for x in arr.tolist()] for arr in mon._familiar_obs],
        "_recent_xr": [[[float(x) for x in arr.tolist()], float(r)] for arr, r in mon._recent_xr],
        "_unproductive_streak": float(mon._unproductive_streak),
    }


def _dec_monitor(data: Mapping[str, Any], agent: "UnifiedSelfGrowingAgent") -> InternalStateMonitor:
    mon = InternalStateMonitor(agent, port=str(data["port"]), max_familiar=int(data["max_familiar"]))
    mon._settled_errs = [float(v) for v in data.get("_settled_errs", ())]
    mon._spreads = [float(v) for v in data.get("_spreads", ())]
    mon._familiar_obs = [np.asarray(row, dtype=np.float64) for row in data.get("_familiar_obs", ())]
    mon._recent_xr = [
        (np.asarray(pair[0], dtype=np.float64), float(pair[1]))
        for pair in data.get("_recent_xr", ())
    ]
    mon._unproductive_streak = float(data.get("_unproductive_streak", 0.0))
    return mon


def _enc_meta_control(meta: MetaControlAgent) -> Dict[str, Any]:
    return {
        "config": asdict(meta.config),
        "rng": _enc_rng(meta.rng),
        "meta_agent": _enc_streaming_agent(meta.meta_agent),
        "_open_decisions": dict(meta._open_decisions),
        "_window_clock": dict(meta._window_clock),
        **({"_long_keys": sorted(meta._long_keys)} if getattr(meta, "_long_keys", None) else {}),
        "_probe_sources": [[key, born, sorted(ids)] for key, (born, ids) in meta._probe_sources.items()],
        "_pending_bursts": [
            [
                str(bk),
                [[dict(obs), float(cost), key] for obs, cost, key in items],
            ]
            for bk, items in meta._pending_bursts.items()
        ],
        "_probe_bursts": [
            [
                str(bk),
                [[dict(obs), float(cost), key] for obs, cost, key in items],
            ]
            for bk, items in meta._probe_bursts.items()
        ],
        "settled_count": int(meta.settled_count),
        "pos_count": int(meta.pos_count),
        "neg_count": int(meta.neg_count),
        "noise_neg_count": int(meta.noise_neg_count),
        "fam_neg_count": int(meta.fam_neg_count),
        "_meta_sign_hits": [float(v) for v in meta._meta_sign_hits],
        "_meta_surprise_streak": int(meta._meta_surprise_streak),
        "_in_steady_state": bool(meta._in_steady_state),
        "meta_edits_suppressed": int(meta.meta_edits_suppressed),
        "meta_edits_woken": int(meta.meta_edits_woken),
        "_replay_frames": [
            [{str(k): float(v) for k, v in obs.items()}, float(y)]
            for obs, y in meta._replay_frames
        ],
    }


def _dec_meta_control(data: Mapping[str, Any]) -> MetaControlAgent:
    cfg = MetaControlConfig(**data["config"])
    meta = MetaControlAgent(cfg)
    meta.rng = _dec_rng(data["rng"])
    bounds = meta.meta_agent.kernel.config.output_bounds
    # Upgrade old bounds before the kernel derives its scoring contract.
    agent_data = data["meta_agent"]
    kernel_data = agent_data["kernel"]
    if bounds and not kernel_data["config"].get("output_bounds"):
        config = {**kernel_data["config"], "output_bounds": bounds}
        agent_data = {**agent_data, "kernel": {**kernel_data, "config": config}}
    meta.meta_agent = _dec_streaming_agent(agent_data)
    # Meta-control inputs are a fixed named feature vector; absent legacy
    # feature keys mean "no signal" for that row, not the main public API.
    meta.meta_agent.sparse_inputs = True
    # Internal channels are append-only. Existing expressions use named inputs and
    # retain their meaning. Historical rows stay sparse: an unseen signal is not zero.
    graph = meta.meta_agent.graph
    extra = tuple(name for name in INTERNAL_FEATURE_NAMES if name not in graph.input_names)
    if extra:
        graph.input_names += extra
        graph.invalidate_topo()
    meta._open_decisions = {str(p): int(key) for p, key in data.get("_open_decisions", {}).items()}
    meta._window_clock = {str(p): int(i) for p, i in data.get("_window_clock", {}).items()}
    meta._long_keys = set(data.get("_long_keys", ()))
    meta._probe_sources = {
        int(key): (int(born), set(ids)) for key, born, ids in data.get("_probe_sources", ())
    }

    def decode_burst(items):
        return [
            ({str(k): float(v) for k, v in obs.items()}, float(cost), ref[0] if ref else None)
            for obs, cost, *ref in items
        ]

    meta._pending_bursts = {
        str(bk): decode_burst(items)
        for bk, items in data.get("_pending_bursts", ())
    }
    meta._probe_bursts = {
        str(bk): decode_burst(items)
        for bk, items in data.get("_probe_bursts", ())
    }
    for port in meta._probe_bursts:
        meta._expire_probes(port)
    meta.settled_count = int(data["settled_count"])
    meta.pos_count = int(data["pos_count"])
    meta.neg_count = int(data["neg_count"])
    meta.noise_neg_count = int(data.get("noise_neg_count", 0))
    meta.fam_neg_count = int(data.get("fam_neg_count", 0))
    meta._meta_sign_hits = [float(v) for v in data.get("_meta_sign_hits", ())]
    meta._meta_surprise_streak = int(data.get("_meta_surprise_streak", 0))
    meta._in_steady_state = bool(data.get("_in_steady_state", False))
    meta.meta_edits_suppressed = int(data.get("meta_edits_suppressed", 0))
    meta.meta_edits_woken = int(data.get("meta_edits_woken", 0))
    meta._replay_frames = [
        ({str(k): float(v) for k, v in obs.items()}, float(y))
        for obs, y in data.get("_replay_frames", ())
    ]
    return meta


def _enc_plasticity(ctrl: Optional[SelfPlasticityController], *, keep_from: int = 0) -> Optional[Dict[str, Any]]:
    if ctrl is None:
        return None
    return {
        "config": asdict(ctrl.config),
        "rng": _enc_rng(ctrl.rng),
        "meta": _enc_meta_control(ctrl.meta),
        "monitors": [[str(p), _enc_monitor(m)] for p, m in ctrl.monitors.items()],
        "plasticity": {str(p): float(v) for p, v in ctrl.plasticity.items()},
        "_win_steps": {str(p): int(v) for p, v in ctrl._win_steps.items()},
        "_win_obs": {
            str(p): ({str(k): float(val) for k, val in obs.items()} if obs is not None else None)
            for p, obs in ctrl._win_obs.items()
        },
        "_win_ledger_start": {str(p): max(0, int(v) - keep_from) for p, v in ctrl._win_ledger_start.items()},
        "_credited_nids": sorted(ctrl._credited_nids),
        "_credited_pids": sorted(ctrl._credited_pids),
        "_win_promoted_nids": {str(p): sorted(s) for p, s in ctrl._win_promoted_nids.items()},
        "_win_promoted_pids": {str(p): sorted(s) for p, s in ctrl._win_promoted_pids.items()},
        "_win_proposed": {p: sorted(s) for p, s in ctrl._win_proposed.items()},
        "_probe_owned": {p: sorted(s) for p, s in ctrl._probe_owned.items()},
        "_win_task_bonus": {str(p): float(v) for p, v in ctrl._win_task_bonus.items()},
        "_win_rejected": {str(p): bool(v) for p, v in ctrl._win_rejected.items()},
        "_win_is_probe": {str(p): bool(v) for p, v in ctrl._win_is_probe.items()},
        "idle_steps": int(ctrl.idle_steps),
        "local_steps": int(ctrl.local_steps),
        "deep_steps": int(ctrl.deep_steps),
        "total_promotions_credited": int(ctrl.total_promotions_credited),
        "skipped_zero_work_windows": int(ctrl.skipped_zero_work_windows),
        "skipped_confirmed_probes": int(ctrl.skipped_confirmed_probes),
        "throttled_saturated_negatives": int(ctrl.throttled_saturated_negatives),
    }


def _dec_plasticity(
    data: Optional[Mapping[str, Any]],
    agent: "UnifiedSelfGrowingAgent",
) -> Optional[SelfPlasticityController]:
    if data is None:
        return None
    cfg = SelfPlasticityConfig(**data["config"])
    meta = _dec_meta_control(data["meta"])
    ctrl = SelfPlasticityController.__new__(SelfPlasticityController)
    ctrl.agent = agent
    ctrl.config = cfg
    ctrl.rng = _dec_rng(data["rng"])
    ctrl.meta = meta
    ctrl.monitors = {str(p): _dec_monitor(md, agent) for p, md in data["monitors"]}
    ctrl.plasticity = {str(p): float(v) for p, v in data["plasticity"].items()}
    ctrl._win_steps = {str(p): int(v) for p, v in data["_win_steps"].items()}
    ctrl._win_obs = {
        str(p): ({str(k): float(val) for k, val in obs.items()} if obs is not None else None)
        for p, obs in data["_win_obs"].items()
    }
    ctrl._win_ledger_start = {str(p): int(v) for p, v in data["_win_ledger_start"].items()}
    ctrl._credited_nids = {str(x) for x in data.get("_credited_nids", ())}
    ctrl._credited_pids = {str(x) for x in data.get("_credited_pids", ())}
    ctrl._win_promoted_nids = {str(p): {str(x) for x in s} for p, s in data["_win_promoted_nids"].items()}
    ctrl._win_promoted_pids = {str(p): {str(x) for x in s} for p, s in data["_win_promoted_pids"].items()}
    ctrl._win_proposed = {p: set(data.get("_win_proposed", {}).get(p, ())) for p in ctrl.monitors}
    ctrl._probe_owned = {p: set(data.get("_probe_owned", {}).get(p, ())) for p in ctrl.monitors}
    ctrl._win_task_bonus = {str(p): float(v) for p, v in data["_win_task_bonus"].items()}
    ctrl._win_rejected = {str(p): bool(v) for p, v in data["_win_rejected"].items()}
    ctrl._win_is_probe = {str(p): bool(v) for p, v in data["_win_is_probe"].items()}
    ctrl.idle_steps = int(data["idle_steps"])
    ctrl.local_steps = int(data["local_steps"])
    ctrl.deep_steps = int(data["deep_steps"])
    ctrl.total_promotions_credited = int(data["total_promotions_credited"])
    ctrl.skipped_zero_work_windows = int(data["skipped_zero_work_windows"])
    ctrl.skipped_confirmed_probes = int(data["skipped_confirmed_probes"])
    ctrl.throttled_saturated_negatives = int(data["throttled_saturated_negatives"])
    return ctrl


def _enc_streaming_agent(ag: "UnifiedSelfGrowingAgent") -> Dict[str, Any]:
    ag.kernel.ensure_ready()
    if ag.plasticity_ctrl is not None and ag.plasticity_ctrl._win_ledger_start:
        keep_from = min(ag.plasticity_ctrl._win_ledger_start.values())
    else:
        keep_from = len(ag.kernel.ledger.ordered_refs)
    extra_roots: List[OperationRef] = [nd.origin_ref for nd in ag.graph.nodes.values()]
    extra_roots.extend(pol.origin_ref for pol in ag.graph.memory.policies.values())
    if ag.activity is not None:
        extra_roots.extend(sref for _, sref in ag.activity.pending.values())
        extra_roots.extend(nd.origin_ref for nd, _ in ag.activity.pending.values())
    data = {
        "graph": _enc_graph(ag.graph),
        "kernel": _enc_kernel(ag.kernel, keep_from=keep_from, extra_roots=extra_roots),
        "scheduler": _enc_scheduler(ag.scheduler),
        "activity": _enc_activity(ag.activity),
        "editor": _enc_editor(ag.editor),
        "shortcut_ports": sorted(ag.shortcut_ports),
        "sparse_inputs": bool(getattr(ag, "sparse_inputs", False)),
        "edit_history": [[int(st), str(p), str(act)] for st, p, act in ag.edit_history],
        "plasticity_ctrl": _enc_plasticity(ag.plasticity_ctrl, keep_from=keep_from),
        "learning_core": (
            _enc_learning_core_entry(ag)
            if ag.learning_core is not None
            else None
        ),
    }
    policy = ag.kernel.regulation
    if policy is not None:
        data["regulation"] = {
            "model": _enc_streaming_agent(policy.model), "rng": _enc_rng(policy.rng),
            "pending": policy.pending, "plans": policy.plans, "counts": policy.counts,
            "verified": [[*key, value] for key, value in policy.verified.items()],
            "evidence": policy.evidence, "last": policy.last,
            **({"paired_study": policy.study.export()} if policy.study is not None else {}),
        }
    if ag.passive is not None:
        data["passive"] = _enc_passive(ag.passive)
    if ag.long_credit is not None:
        data["long_credit"] = ag.long_credit.to_dict()
    return data


def _enc_learning_core_entry(ag: "UnifiedSelfGrowingAgent") -> Dict[str, Any]:
    assert ag.learning_core is not None
    shares_meta = (
        ag.plasticity_ctrl is not None
        and ag.learning_core.meta is ag.plasticity_ctrl.meta
    )
    return {
        "strategy": ag.learning_core.strategy.to_dict(),
        "motifs": ag.learning_core.motifs.to_dict(),
        "tasks_trained": int(ag.learning_core.tasks_trained),
        "shares_plasticity_meta": bool(shares_meta),
        "has_own_meta": bool(not shares_meta),
        "meta": None if shares_meta else _enc_meta_control(ag.learning_core.meta),
    }


def _dec_streaming_agent(data: Mapping[str, Any]) -> "UnifiedSelfGrowingAgent":
    from .agent import UnifiedSelfGrowingAgent

    ag = UnifiedSelfGrowingAgent.__new__(UnifiedSelfGrowingAgent)
    ag.graph = _dec_graph(data["graph"])
    ag.sparse_inputs = bool(data.get("sparse_inputs", False))
    ag.kernel = _dec_kernel(data["kernel"], ag.graph)
    ag.long_credit = None
    if ag.kernel.config.enable_long_credit:
        from .long_credit import LongCreditBook
        ag.long_credit = LongCreditBook.from_dict(data["long_credit"])
    ag.scheduler = _dec_scheduler(data["scheduler"])
    ag.activity = _dec_activity(data.get("activity"), ag.graph.nodes)
    ed_d = data["editor"]
    ag.editor = AtomicGraphEditor(
        ag.graph,
        ag.kernel,
        ag.scheduler,
        min_history=int(ed_d["min_history"]),
        min_rel_val_gain=float(ed_d["min_rel_val_gain"]),
        activity=ag.activity,
    )
    _apply_editor_state(ag.editor, ed_d)
    ag.shortcut_ports = {str(x) for x in data.get("shortcut_ports", ())}
    ag.edit_history = [(int(st), str(p), str(act)) for st, p, act in data.get("edit_history", ())]
    ag.plasticity_ctrl = _dec_plasticity(data.get("plasticity_ctrl"), ag)
    lc_d = data.get("learning_core")
    if lc_d is not None:
        shares_meta = lc_d.get("shares_plasticity_meta")
        if shares_meta is None:
            shares_meta = (not bool(lc_d.get("has_own_meta", False))) and (lc_d.get("meta") is None)
        meta_obj = (
            ag.plasticity_ctrl.meta
            if (shares_meta and ag.plasticity_ctrl is not None)
            else _dec_meta_control(lc_d["meta"])
        )
        ag.learning_core = LearningCore(
            meta=meta_obj,
            strategy=ContextualMetaStrategy.from_dict(lc_d["strategy"]),
            motifs=LiftedMotifBank.from_dict(lc_d["motifs"]),
            tasks_trained=int(lc_d.get("tasks_trained", 0)),
        )
        ag.scheduler.meta_strategy = ag.learning_core.strategy
        ag.editor.motif_bank = ag.learning_core.motifs
    else:
        ag.learning_core = None
    if data.get("passive") is not None:
        _apply_passive_state(ag, data["passive"])
    if "regulation" in data:
        from .regulation import InternalPolicy

        record = data["regulation"]
        policy = InternalPolicy(ag, 0, model=_dec_streaming_agent(record["model"]),
                                enable_paired_study="paired_study" in record,
                                enable_candidate_review="retention" in record.get("paired_study", {}))
        # Old regulation checkpoints predate sparse_inputs metadata; the
        # internal model's partial feature rows are explicitly zero-filled.
        policy.model.sparse_inputs = True
        if policy.study is not None:
            policy.study.restore(record["paired_study"])
        policy.rng = _dec_rng(record["rng"])
        policy.pending = {nid: tuple(row) for nid, row in record["pending"].items()}
        policy.verified = {(nid, op): gain for nid, op, gain in record["verified"]}
        for field in ("plans", "counts", "evidence", "last"):
            setattr(policy, field, dict(record[field]))
        ag.kernel.regulation = policy
    return ag


def _enc_control_agent(ctrl: "UnifiedControlAgent") -> Dict[str, Any]:
    ctrl.agent.kernel.ensure_ready()
    return {
        "obs_dim": int(ctrl.obs_dim),
        "action_space": [int(a) for a in ctrl.action_space],
        "config": asdict(ctrl.config),
        "rng": _enc_rng(ctrl.rng),
        "lag": int(ctrl.lag),
        "agent": _enc_streaming_agent(ctrl.agent),
        "_ep_util_history": [float(v) for v in ctrl._ep_util_history],
        "_watched_promotions": [
            {
                "nid": str(w["nid"]),
                "port": str(w["port"]),
                "pre_util": float(w["pre_util"]),
                "eps_checked": int(w["eps_checked"]),
                "ep_utils": [float(v) for v in w.get("ep_utils", ())],
            }
            for w in ctrl._watched_promotions
        ],
        "_ratchet_demotions": [[str(nid), str(p), float(d)] for nid, p, d in ctrl._ratchet_demotions],
        "_ctrl_mask": [float(v) for v in ctrl._ctrl_mask.tolist()],
        "total_steps": int(ctrl.total_steps),
        "_action_seqs": [list(seq) for seq in ctrl._action_seqs],
        "_obs_count": int(ctrl._obs_count),
        "_obs_mean": [float(v) for v in ctrl._obs_mean.tolist()],
        "_obs_m2": [float(v) for v in ctrl._obs_m2.tolist()],
        "_dx_abs_ema": [float(v) for v in ctrl._dx_abs_ema.tolist()],
        "_dx_count": int(ctrl._dx_count),
        "_pain_pos_settled": int(ctrl._pain_pos_settled),
        "_pain_zero_settled": int(ctrl._pain_zero_settled),
        "_episodes_seen": int(ctrl._episodes_seen),
        "_feedback_origin": ctrl._feedback_origin,
        "_learn_reward": bool(ctrl._learn_reward),
        "_reward_scale": float(ctrl._reward_scale),
        "_s2_pain_ema": float(ctrl._s2_pain_ema),
        "_s2_cost_ema": float(ctrl._s2_cost_ema),
        "_s2_uses": int(ctrl._s2_uses),
        "_s1_pain_ema": {str(k): float(v) for k, v in ctrl._s1_pain_ema.items()},
        "_s1_cost_ema": {str(k): float(v) for k, v in ctrl._s1_cost_ema.items()},
        "_s1_uses": {str(k): int(v) for k, v in ctrl._s1_uses.items()},
        "system1_steps": int(ctrl.system1_steps),
        "system2_steps": int(ctrl.system2_steps),
    }


def _dec_control_agent(data: Mapping[str, Any]) -> "UnifiedControlAgent":
    from .agent import UnifiedControlAgent, UnifiedControlConfig

    cfg = UnifiedControlConfig(**data["config"])
    ctrl = UnifiedControlAgent.__new__(UnifiedControlAgent)
    ctrl.obs_dim = int(data["obs_dim"])
    ctrl.action_space = tuple(int(a) for a in data["action_space"])
    ctrl.config = cfg
    ctrl.rng = _dec_rng(data["rng"])
    ctrl.lag = int(data["lag"])
    ctrl.agent = _dec_streaming_agent(data["agent"])
    ctrl._reset_runtime_views()
    ctrl._ep_util_history = [float(v) for v in data.get("_ep_util_history", ())]
    ctrl._watched_promotions = [
        {
            "nid": str(w["nid"]),
            "port": str(w["port"]),
            "pre_util": float(w["pre_util"]),
            "eps_checked": int(w["eps_checked"]),
            "ep_utils": [float(v) for v in w.get("ep_utils", ())],
        }
        for w in data.get("_watched_promotions", ())
    ]
    ctrl._ratchet_demotions = [(str(nid), str(p), float(d)) for nid, p, d in data.get("_ratchet_demotions", ())]
    ctrl._ctrl_mask = np.asarray(data["_ctrl_mask"], dtype=np.float64)
    ctrl.total_steps = int(data["total_steps"])
    ctrl._action_seqs = tuple(tuple(int(a) for a in seq) for seq in data["_action_seqs"])
    ctrl._obs_count = int(data["_obs_count"])
    ctrl._obs_mean = np.asarray(data["_obs_mean"], dtype=np.float64)
    ctrl._obs_m2 = np.asarray(data["_obs_m2"], dtype=np.float64)
    ctrl._dx_abs_ema = np.asarray(data["_dx_abs_ema"], dtype=np.float64)
    ctrl._dx_count = int(data["_dx_count"])
    ctrl._pain_pos_settled = int(data["_pain_pos_settled"])
    ctrl._pain_zero_settled = int(data["_pain_zero_settled"])
    ctrl._episodes_seen = int(data["_episodes_seen"])
    ctrl._feedback_origin = data.get("_feedback_origin")
    ctrl._learn_reward = bool(data.get("_learn_reward", False))
    ctrl._reward_scale = float(data.get("_reward_scale", 0.0))
    ctrl._s2_pain_ema = float(data["_s2_pain_ema"])
    ctrl._s2_cost_ema = float(data["_s2_cost_ema"])
    ctrl._s2_uses = int(data["_s2_uses"])
    ctrl._s1_pain_ema = {str(k): float(v) for k, v in data["_s1_pain_ema"].items()}
    ctrl._s1_cost_ema = {str(k): float(v) for k, v in data["_s1_cost_ema"].items()}
    ctrl._s1_uses = {str(k): int(v) for k, v in data["_s1_uses"].items()}
    ctrl.system1_steps = int(data["system1_steps"])
    ctrl.system2_steps = int(data["system2_steps"])
    return ctrl


# ---------------------------------------------------------------------------
# Human-readable summary + public atomic save / load API
# ---------------------------------------------------------------------------

def _build_learned_summary(obj: Any) -> Dict[str, Any]:
    from .agent import UnifiedControlAgent, UnifiedSelfGrowingAgent

    if isinstance(obj, MetaControlAgent):
        return {
            "meta_rules": obj.active_meta_rules(),
            "meta_health": audit_meta_rules(obj),
            "pos_count": int(obj.pos_count),
            "neg_count": int(obj.neg_count),
            "steady_state": bool(obj._in_steady_state),
        }
    ag = obj.agent if isinstance(obj, UnifiedControlAgent) else obj
    if isinstance(ag, UnifiedSelfGrowingAgent):
        out: Dict[str, Any] = {
            "step_clock": int(ag.kernel.step_clock),
            "total_cost_spent": round(float(ag.kernel.total_cost_spent), 4),
            "graph": ag.graph.summary(),
        }
        if ag.passive is not None:
            out["passive"] = ag.passive.summary()
        if ag.plasticity_ctrl is not None:
            out["self_meta"] = {
                "meta_rules": ag.plasticity_ctrl.meta.active_meta_rules(),
                "health": audit_meta_rules(ag.plasticity_ctrl.meta),
                "meta_pos": int(ag.plasticity_ctrl.meta.pos_count),
                "meta_neg": int(ag.plasticity_ctrl.meta.neg_count),
            }
        return out
    raise TypeError(f"Unsupported checkpoint target type: {type(obj).__name__}")


def save_checkpoint(obj: Any, path: Union[str, os.PathLike[str]]) -> Path:
    """Save a v4 agent or ``MetaControlAgent`` atomically as a versioned JSON checkpoint."""
    from .agent import UnifiedControlAgent, UnifiedSelfGrowingAgent

    if isinstance(obj, MetaControlAgent):
        kind = "meta_control_agent"
        payload = _enc_meta_control(obj)
    elif isinstance(obj, UnifiedControlAgent):
        kind = "unified_control_agent"
        payload = _enc_control_agent(obj)
    elif isinstance(obj, UnifiedSelfGrowingAgent):
        kind = "unified_self_growing_agent"
        payload = _enc_streaming_agent(obj)
    else:
        raise TypeError(f"Cannot checkpoint unsupported type: {type(obj).__name__}")

    dest = Path(path)
    envelope = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "kind": kind,
        "learned_summary": _build_learned_summary(obj),
        "payload": payload,
    }
    text = json.dumps(envelope, indent=2, allow_nan=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, dest)
    return dest


def load_checkpoint(
    path: Union[str, os.PathLike[str]],
) -> Union["UnifiedSelfGrowingAgent", "UnifiedControlAgent", MetaControlAgent]:
    """Load a versioned JSON checkpoint into the exact v4 agent or ``MetaControlAgent``."""
    raw = Path(path).read_text(encoding="utf-8")
    envelope = json.loads(raw)
    if envelope.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint format: {envelope.get('format')!r}")
    if int(envelope.get("version", -1)) != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint version: {envelope.get('version')!r}")
    kind = envelope.get("kind")
    payload = envelope["payload"]
    if kind == "meta_control_agent":
        return _dec_meta_control(payload)
    if kind == "unified_self_growing_agent":
        return _dec_streaming_agent(payload)
    if kind == "unified_control_agent":
        return _dec_control_agent(payload)
    raise ValueError(f"Unknown checkpoint kind: {kind!r}")


def load_meta_checkpoint(path: Union[str, os.PathLike[str]]) -> MetaControlAgent:
    """Load a ``MetaControlAgent`` directly or extract it from an agent checkpoint for transfer."""
    loaded = load_checkpoint(path)
    if isinstance(loaded, MetaControlAgent):
        return loaded
    if hasattr(loaded, "agent"):
        loaded = loaded.agent  # UnifiedControlAgent -> UnifiedSelfGrowingAgent
    ctrl = getattr(loaded, "plasticity_ctrl", None)
    if ctrl is None:
        raise ValueError("Checkpoint contains an agent without enable_self_meta=True (no MetaControlAgent)")
    ctrl.meta.reset_bursts()
    return ctrl.meta
