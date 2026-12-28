"""Bring a private program back for a *new* public shadow trial, never its credit."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from math import isfinite

import numpy as np

from ..program import RuleProgram
from .graph import GraphNode
from .kernel import UnifiedKernel
from .memory import EpisodicMemoryBank, MemoryCase, WritePolicy


def dependency_error(kernel, candidate):
    """Only graph shadows can cause otherwise dormant ingredients to be evaluated."""
    graph = kernel.graph
    node = isinstance(candidate, GraphNode)
    stack = list(candidate.deps if node else candidate.key_names)
    seen = set(graph.input_names)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        dep = graph.nodes.get(name)
        if dep is None or not (dep.is_active or (node and dep.status == "dormant")):
            return "dependency"
        if not kernel.permitted(dep):
            return "permission"
        seen.add(name)
        stack.extend(dep.deps)
    return ""


def _valid_program(nd: GraphNode) -> bool:
    program, image = nd.program, nd.image
    if (not isinstance(nd.deps, tuple) or len(set(nd.deps)) != len(nd.deps)
            or program.tape.base != image.base or program.tape.size != image.size
            or image.cells[image.base:] != program.tape.cells[image.base:]
            or not isfinite(nd.scale) or not isfinite(nd.bias)):
        return False
    inputs = {name for name, _ in program.inputs}
    if nd.stateful:
        # A wire may retain settled registers, but never change its code or
        # disguise which ports its forward and feedback phases actually read.
        return (nd.expr_tree is None and 0 < program.split < image.size
                and "feedback.actual" not in nd.deps
                and inputs == {*nd.deps, "feedback.actual"})
    # Permissions on stateless nodes are evaluated on the expression, so
    # check that the executable still corresponds to that exact expression.
    return (nd.expr_tree is not None and image == program.tape and inputs == set(nd.deps)
            and program == RuleProgram.compile(nd.expr_tree, scale=nd.scale, bias=nd.bias,
                                               limit=program.limit))


def _valid_memory(bank, policy):
    names = policy.key_names
    scale = policy.key_scale
    if (bank.policies.get(policy.policy_id) is not policy or not names
            or not isinstance(names, tuple) or len(set(names)) != len(names)
            or scale.shape != (len(names),) or not np.isfinite(scale).all() or np.any(scale <= 0)
            or policy.payload_kind not in ("actual", "residual")
            or policy.gate_kind not in ("always_novel", "high_residual")
            or not isfinite(policy.gate_threshold) or policy.gate_threshold < 0
            or not isfinite(policy.match_radius) or policy.match_radius < 0):
        return False
    return all(
        key == c.case_id and c.port == policy.target_port and c.policy_id == policy.policy_id
        and c.key_names == names and c.payload_kind == policy.payload_kind
        and c.key_vec.shape == scale.shape and np.isfinite(c.key_vec).all()
        and isfinite(c.value) and abs(c.value) <= 1e7
        for key, c in bank.cases.items()
    )


def _fresh(allocate, occupied, excluded):
    # A private fork starts at the same counter as the public graph.
    while True:
        name = allocate()
        if name not in occupied and name not in excluded:
            return name


def register_review(
    kernel: UnifiedKernel,
    candidate: GraphNode | EpisodicMemoryBank,
    *,
    source: dict,
) -> tuple[GraphNode | WritePolicy | None, str]:
    """Admit at a settled boundary. Reject before touching IDs, ledger or live cases."""
    if kernel._pending is not None:
        return None, "busy"
    graph = kernel.graph
    memory = graph.memory
    if isinstance(candidate, GraphNode):
        # A register program is governed by its actual Tape bindings. An old
        # display expression must never grant read access to extra ports.
        obj = replace(candidate, expr_tree=None) if candidate.stateful else candidate
    elif isinstance(candidate, EpisodicMemoryBank) and len(candidate.policies) == 1:
        obj = next(iter(candidate.policies.values()))
        if not isinstance(obj, WritePolicy):
            return None, "invalid"
    else:
        return None, "invalid"

    port = obj.target_port
    if (port not in graph.target_names or not isinstance(source, dict)
            or source.get("port", port) != port or not obj.canonical_key):
        return None, "invalid"
    try:
        if isinstance(obj, GraphNode):
            if not _valid_program(obj):
                return None, "invalid"
            duplicate = graph.has_canonical(port, obj.canonical_key)
        else:
            if not _valid_memory(candidate, obj):
                return None, "invalid"
            duplicate = memory.has_canonical_policy(port, obj.canonical_key)
        if not kernel.permitted(obj):
            return None, "permission"
        reason = dependency_error(kernel, obj)
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None, "invalid"
    if reason:
        return None, reason
    if duplicate:
        return None, "duplicate"
    if len(graph.shadow_nodes(port)) + len(memory.shadow_policies(port)) >= kernel.config.max_shadow_per_port:
        return None, "capacity"

    step = kernel.step_clock

    def receipt(entity_id):
        return kernel.charge_cost(0., phase="review", kind="propose_review", target=entity_id,
                                  details=deepcopy(source))

    # Constructors initialize every validation statistic, including selection
    # losses, live accounting and fault counters. Tape and ExprNode are immutable.
    if isinstance(obj, GraphNode):
        next_id = graph._next_node_num
        nid = _fresh(graph.allocate_node_id, graph.nodes, (obj.node_id, *graph.input_names))
        node = GraphNode(
            node_id=nid, target_port=port, program=obj.program, image=obj.image,
            deps=obj.deps, edit_kind=obj.edit_kind, origin_ref=obj.origin_ref,
            canonical_key=obj.canonical_key, expr_tree=obj.expr_tree, scale=obj.scale,
            bias=obj.bias, stateful=obj.stateful, label=obj.label, created_step=step,
        )
        # Publish a new receipt only after the DAG has accepted the node.
        if not graph.register_node(node):
            graph._next_node_num = next_id
            return None, "dependency"
        node.origin_ref = receipt(nid)
        return node, "registered"

    free = memory.max_slots - len(memory.cases)
    if free <= 0 or memory.active_policies(port) or memory.shadow_policies(port):
        return None, "capacity"
    # Keep the most recently used contents within *free* space, in original
    # lookup order. Never import hit counts, balances, historical gains or ages.
    cases = list(candidate.cases.values())
    if len(cases) > free:
        keep = sorted(cases, key=lambda c: (c.last_hit_step, c.created_step), reverse=True)[:free]
        ids = {c.case_id for c in keep}
        cases = [c for c in cases if c.case_id in ids]
    pid = _fresh(memory.allocate_policy_id, memory.policies, (obj.policy_id,))
    policy = WritePolicy(
        policy_id=pid, target_port=port, key_names=obj.key_names, key_scale=obj.key_scale.copy(),
        payload_kind=obj.payload_kind, gate_kind=obj.gate_kind, gate_threshold=obj.gate_threshold,
        match_radius=obj.match_radius, origin_ref=receipt(pid), canonical_key=obj.canonical_key,
        created_step=step,
    )
    memory.policies[pid] = policy
    for old in cases:
        cid = _fresh(memory.allocate_case_id, memory.cases, candidate.cases)
        memory.cases[cid] = MemoryCase(
            case_id=cid, port=port, policy_id=pid, key_names=policy.key_names,
            key_vec=old.key_vec.copy(), value=old.value, payload_kind=policy.payload_kind,
            created_step=step, last_hit_step=step,
        )
    return policy, "registered"
