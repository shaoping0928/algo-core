"""Run a single hypothetical edit without opening another learning event."""
from __future__ import annotations

from copy import copy, deepcopy

from .edits import AtomicGraphEditor, EditScheduler
from .graph import GraphNode
from .kernel import UnifiedKernel
from .memory import EpisodicMemoryBank, WritePolicy
from .passive import PassiveField


def _scheduler_view(source: EditScheduler) -> EditScheduler:
    scheduler = copy(source)
    scheduler.rng = deepcopy(source.rng)
    scheduler.arms = {key: copy(arm) for key, arm in source.arms.items()}
    scheduler.node_salience = source.node_salience.copy()
    if source.resources is not None:
        scheduler.resources = source.resources.preview()
    if source.meta_strategy is not None:
        # predict_scores is a forward-only read. Its lazy topological cache
        # must belong to the fork too. Never freeze or settle a strategy pull.
        strategy = scheduler.meta_strategy = copy(source.meta_strategy)
        agent = strategy.strategy_agent = copy(strategy.strategy_agent)
        agent.graph = copy(agent.graph)
        agent.kernel = copy(agent.kernel)
        agent.kernel.graph = agent.graph
    return scheduler


def _fork(editor: AtomicGraphEditor, port: str) -> AtomicGraphEditor:
    # The editing path only reads settled frames and evaluates existing Tapes
    # forward. Registration appends to the node map and invalidates the cache.
    # Don't traverse the experience tree, programs, credit logs or ledger.
    graph = copy(editor.graph)
    graph.nodes = graph.nodes.copy()
    graph.history = graph.history.copy()
    memory = graph.memory = copy(graph.memory)
    memory.policies = memory.policies.copy()
    memory.cases = {key: copy(case) for key, case in memory.cases.items()}
    source = editor.kernel
    kernel = UnifiedKernel(graph, source.config, stream=source.ledger.stream + "/edit_fork",
                           use_shadow_evidence=source.use_shadow_evidence)
    kernel.step_clock = source.step_clock
    kernel.research = None  # no real operation is issued in a hypothetical fork
    activity = copy(editor.activity)
    if activity is not None:
        activity.rng = deepcopy(activity.rng)
        activity.unconfirmed = activity.unconfirmed.copy()
        activity.match_allowance = activity.match_allowance.copy()
        activity.pending = {}
        # expand reads other ports for transfer, but only grows the local pool.
        activity.sites = activity.sites.copy()
        if port in activity.sites:
            activity.sites[port] = {key: copy(site) for key, site in activity.sites[port].items()}

    # Construct a clean editor so owner callbacks, including instance-level
    # instrumentation and pending proposals, cannot escape the sandbox.
    private = AtomicGraphEditor(graph, kernel, _scheduler_view(editor.scheduler),
                                min_history=editor.min_history, min_rel_val_gain=editor.min_rel_val_gain,
                                activity=activity)
    for name in ("conditional_gates", "reuse_branches", "forbidden_inputs_by_port",
                 "non_temporal_ports", "balanced_sign_ports", "isolate_target_ports",
                 "gate_only_inputs_by_port", "inferred_gate_only"):
        setattr(private, name, copy(getattr(editor, name)))
    private.motif_bank = editor.motif_bank  # edit-time ranking and instantiation are pure
    if source.passive is not None:
        # Replay uses pre-outcome responses in history, never the live sites.
        kernel.passive = PassiveField(source.passive.config, private)
    return private


def fork_edit(
    editor: AtomicGraphEditor, port: str, control: dict, context: dict, *,
    memory_out: list[EpisodicMemoryBank] | None = None,
) -> tuple[str, GraphNode | WritePolicy | None, float]:
    """Return the action, private proposal and incremental F2 cost of one edit.

    Both RNGs start at their owner's current positions. No feedback, proposal
    receipt or policy decision is issued. A requested memory snapshot retains
    the proposal by identity and detaches all previously existing cases.
    """
    private = _fork(editor, port)
    action, proposal = private.maybe_edit_port(port, **context, control=control)
    if isinstance(proposal, WritePolicy) and memory_out is not None:
        memory_out.append(deepcopy(private.graph.memory, {id(proposal): proposal}))
    return action, proposal, private.kernel.total_cost_spent
