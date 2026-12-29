"""Opt-in evolutionary population layer for V4 systems.

The immutable kernel (F1-F5) stays untouched. Each individual is a complete V4
agent state; variation changes mutable strategy genes and the grown rule graph,
and selection is driven only by predictions frozen before real future outcomes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import pickle
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .agent import UnifiedSelfGrowingAgent
from .edits import ExprNode
from .graph import GraphNode
from ..program import RuleProgram


@dataclass(frozen=True)
class StrategyGenome:
    """Mutable search/scheduling genes; immutable F1-F5 laws are not included."""

    conditional_gates: bool = True
    reuse_branches: bool = True
    min_rel_val_gain: float = 0.12
    eps_explore: float = 0.05

    @classmethod
    def from_agent(cls, agent: UnifiedSelfGrowingAgent) -> "StrategyGenome":
        return cls(
            conditional_gates=bool(agent.editor.conditional_gates),
            reuse_branches=bool(agent.editor.reuse_branches),
            min_rel_val_gain=float(agent.editor.min_rel_val_gain),
            eps_explore=float(agent.scheduler.eps_explore),
        )

    def apply(self, agent: UnifiedSelfGrowingAgent) -> None:
        agent.editor.conditional_gates = bool(self.conditional_gates)
        agent.editor.reuse_branches = bool(self.reuse_branches)
        agent.editor.min_rel_val_gain = float(self.min_rel_val_gain)
        agent.scheduler.eps_explore = float(self.eps_explore)


@dataclass(frozen=True)
class GeneticConfig:
    population_size: int = 6
    elite_count: int = 2
    eval_steps: int = 30
    mutation_rate: float = 0.8
    crossover_rate: float = 0.5
    max_generations: int = 0  # 0 means as many windows as the stream allows
    seed: int = 0
    cost_penalty: float = 0.0
    diversity_weight: float = 0.0


@dataclass
class GeneticIndividual:
    agent: UnifiedSelfGrowingAgent
    genome: StrategyGenome
    generation: int = 0
    lineage: Tuple[int, ...] = ()
    fitness: Optional[float] = None


def mutate_genome(genome: StrategyGenome, rng: np.random.Generator) -> StrategyGenome:
    flip = lambda value: (not value) if rng.random() < 0.25 else value
    gain = float(np.clip(genome.min_rel_val_gain + rng.normal(0.0, 0.03), 0.02, 0.5))
    explore = float(np.clip(genome.eps_explore + rng.normal(0.0, 0.03), 0.0, 0.5))
    return replace(
        genome,
        conditional_gates=bool(flip(genome.conditional_gates)),
        reuse_branches=bool(flip(genome.reuse_branches)),
        min_rel_val_gain=gain,
        eps_explore=explore,
    )


def crossover_genomes(
    first: StrategyGenome, second: StrategyGenome, rng: np.random.Generator
) -> StrategyGenome:
    choose = lambda a, b: a if rng.random() < 0.5 else b
    return StrategyGenome(
        conditional_gates=bool(choose(first.conditional_gates, second.conditional_gates)),
        reuse_branches=bool(choose(first.reuse_branches, second.reuse_branches)),
        min_rel_val_gain=float(choose(first.min_rel_val_gain, second.min_rel_val_gain)),
        eps_explore=float(choose(first.eps_explore, second.eps_explore)),
    )


def clone_agent(agent: UnifiedSelfGrowingAgent) -> UnifiedSelfGrowingAgent:
    if agent.kernel._pending is not None:
        raise RuntimeError("Cannot clone a V4 agent with a pending FrozenStep")
    return pickle.loads(pickle.dumps(agent))


def mutate_graph(agent: UnifiedSelfGrowingAgent, rng: np.random.Generator) -> str:
    """Apply one local structural mutation through V4's ordinary edit paths."""
    graph = agent.graph
    ports = list(graph.target_names)
    if not ports:
        return "noop"
    port = str(ports[int(rng.integers(len(ports)))])
    if rng.random() < 0.25:
        upstream = agent.kernel._active_upstream_refs()
        removable = [
            nd for nd in graph.active_nodes(port).values()
            if nd.node_id not in upstream
        ]
        if removable:
            victim = removable[int(rng.integers(len(removable)))]
            agent.kernel._demote_or_hibernate(victim)
            graph.invalidate_topo()
            return "remove"
    actions = [a for a in ("compose", "branch", "tune", "wire_prev", "cultivate_memory")
               if a in agent.editor._feasible_edits(port)]
    if not actions:
        return "noop"
    action = str(actions[int(rng.integers(len(actions)))])
    try:
        if action == "compose":
            node = agent.editor._edit_compose(port)
        elif action == "branch":
            node = agent.editor._edit_branch(port)
        elif action == "tune":
            node = agent.editor._edit_tune(port)
        elif action == "wire_prev":
            node = agent.editor._edit_wire_prev(port)
        else:
            node = agent.editor._edit_cultivate_memory(port)
    except (ValueError, RuntimeError):
        return f"{action}_failed"
    return action if node is not None else f"{action}_none"


def _remap_expr(expr: ExprNode, remap: Mapping[str, str]) -> ExprNode:
    if expr.kind == "var":
        return ExprNode("var", remap.get(str(expr.value), str(expr.value)))
    if expr.kind == "call":
        return ExprNode("call", expr.value, tuple(_remap_expr(a, remap) for a in expr.args))
    return expr


def _copy_subgraph(
    child: UnifiedSelfGrowingAgent,
    donor: UnifiedSelfGrowingAgent,
    root: GraphNode,
    closure: Sequence[GraphNode],
    rng: np.random.Generator,
) -> Optional[str]:
    remap: Dict[str, str] = {}
    created: List[str] = []
    for donor_node in closure:
        is_root = donor_node.node_id == root.node_id
        expr = _remap_expr(donor_node.expr_tree, remap)
        if not all(name in child.graph.input_names or name in created
                   for name in expr.referenced_vars()):
            for nid in created:
                child.graph.nodes.pop(nid, None)
            child.graph.invalidate_topo()
            return None
        if is_root:
            port = donor_node.target_port
            if child.graph.has_canonical(port, donor_node.canonical_key):
                for nid in created:
                    child.graph.nodes.pop(nid, None)
                child.graph.invalidate_topo()
                return None
        else:
            port = None
        try:
            program = RuleProgram.compile(
                expr,
                scale=donor_node.scale,
                bias=donor_node.bias,
                limit=128,
                lifted_ops=child.editor.lifted_bank.operations(),
            )
        except ValueError:
            for nid in created:
                child.graph.nodes.pop(nid, None)
            child.graph.invalidate_topo()
            return None
        node_id = child.graph.allocate_node_id()
        origin = child.kernel.charge_cost(
            0.0, phase="edit", kind="genetic_crossover", target=node_id,
            details={"donor": donor_node.node_id, "port": port},
        )
        node = GraphNode(
            node_id=node_id,
            target_port=port,
            program=program,
            image=program.tape,
            deps=tuple(sorted(expr.referenced_vars())),
            edit_kind="crossover",
            origin_ref=origin,
            canonical_key=(donor_node.canonical_key if is_root
                           else f"crossover_shared|{expr.canonical_key()}"),
            expr_tree=expr,
            scale=donor_node.scale,
            bias=donor_node.bias,
            stateful=False,
            status="shadow",
            created_step=child.kernel.step_clock,
        )
        if not child.graph.register_node(node):
            for nid in created:
                child.graph.nodes.pop(nid, None)
            child.graph.invalidate_topo()
            return None
        created.append(node_id)
        remap[donor_node.node_id] = node_id
    return remap.get(root.node_id)


def _donor_closure(
    child: UnifiedSelfGrowingAgent,
    donor: UnifiedSelfGrowingAgent,
    root: GraphNode,
) -> Optional[List[GraphNode]]:
    order: List[GraphNode] = []
    seen: set[str] = set()
    visiting: set[str] = set()

    def visit(nid: str, is_root: bool) -> bool:
        if nid in seen:
            return True
        if nid in visiting:
            return False
        node = donor.graph.nodes.get(nid)
        if node is None or node.stateful or node.expr_tree is None:
            return False
        if node.status not in ("provisional", "consolidated"):
            return False
        if not is_root and node.target_port is not None:
            return False
        visiting.add(nid)
        for name in node.expr_tree.referenced_vars():
            if name in donor.graph.nodes:
                if not visit(name, False):
                    visiting.discard(nid)
                    return False
            elif name not in child.graph.input_names:
                visiting.discard(nid)
                return False
        visiting.discard(nid)
        seen.add(nid)
        order.append(node)
        return True

    if not visit(root.node_id, True):
        return None
    return order


def crossover_rule(
    child: UnifiedSelfGrowingAgent,
    donor: UnifiedSelfGrowingAgent,
    rng: np.random.Generator,
) -> Optional[str]:
    """Copy a validated donor rule and its shared dependency closure as shadows."""
    candidates = [
        nd for nd in donor.graph.nodes.values()
        if nd.target_port in child.graph.target_names
        and nd.status in ("provisional", "consolidated")
        and not nd.stateful
        and nd.expr_tree is not None
    ]
    if not candidates:
        return None
    rng.shuffle(candidates)
    for donor_node in candidates[:6]:
        closure = _donor_closure(child, donor, donor_node)
        if closure is None:
            continue
        copied = _copy_subgraph(child, donor, donor_node, closure, rng)
        if copied is not None:
            return copied
    return None


def _graph_signature(agent: UnifiedSelfGrowingAgent) -> set[Tuple[str, str]]:
    return {
        (str(nd.target_port), nd.canonical_key)
        for nd in agent.graph.nodes.values()
        if nd.status in ("provisional", "consolidated")
    }


def individual_distance(
    first: "GeneticIndividual", second: "GeneticIndividual"
) -> float:
    """Normalized distance over strategy genes and active rule signatures."""
    a, b = first.genome, second.genome
    gene_distance = 0.0
    gene_distance += float(a.conditional_gates != b.conditional_gates)
    gene_distance += float(a.reuse_branches != b.reuse_branches)
    gene_distance += min(1.0, abs(a.min_rel_val_gain - b.min_rel_val_gain) / 0.5)
    gene_distance += min(1.0, abs(a.eps_explore - b.eps_explore) / 0.5)
    gene_distance /= 4.0
    sa, sb = _graph_signature(first.agent), _graph_signature(second.agent)
    if not sa and not sb:
        graph_distance = 0.0
    else:
        graph_distance = 1.0 - len(sa & sb) / max(len(sa | sb), 1)
    return 0.5 * gene_distance + 0.5 * graph_distance


def population_diversity(individuals: Sequence["GeneticIndividual"]) -> float:
    if len(individuals) < 2:
        return 0.0
    distances = [
        individual_distance(individuals[i], individuals[j])
        for i in range(len(individuals))
        for j in range(i + 1, len(individuals))
    ]
    return float(np.mean(distances)) if distances else 0.0


@dataclass
class GeneticV4Population:
    """A small online population of complete V4 agents under real future fitness."""

    factory: Callable[[], UnifiedSelfGrowingAgent]
    config: GeneticConfig = field(default_factory=GeneticConfig)
    individuals: List[GeneticIndividual] = field(init=False)
    rng: np.random.Generator = field(init=False)
    generation: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.config.seed)
        self.individuals = []
        for _ in range(max(1, int(self.config.population_size))):
            agent = self.factory()
            self.individuals.append(GeneticIndividual(
                agent=agent,
                genome=StrategyGenome.from_agent(agent),
            ))

    def _target_map(self, agent: UnifiedSelfGrowingAgent, target: Any) -> Dict[str, float]:
        if isinstance(target, Mapping):
            return {str(k): float(v) for k, v in target.items()}
        names = agent.graph.target_names
        if len(names) != 1:
            raise ValueError("target must be a mapping for multi-port individuals")
        return {names[0]: float(target)}

    def evaluate_window(
        self,
        observations: Sequence[Mapping[str, float]],
        targets: Sequence[Any],
    ) -> Dict[str, Any]:
        if len(observations) != len(targets):
            raise ValueError("observations and targets must have equal length")
        sums = [0.0 for _ in self.individuals]
        counts = [0 for _ in self.individuals]
        costs = [float(ind.agent.kernel.total_cost_spent) for ind in self.individuals]
        for obs, target in zip(observations, targets):
            frames = []
            target_maps = []
            for ind in self.individuals:
                frames.append(ind.agent.predict(obs))
                target_maps.append(self._target_map(ind.agent, target))
            for i, (ind, frame, tmap) in enumerate(zip(self.individuals, frames, target_maps)):
                rep = ind.agent.settle(frame, tmap, allow_edits=False)
                errs = [float(v) for v in rep["formal_errs"].values() if np.isfinite(v)]
                if errs:
                    sums[i] += float(np.mean(errs))
                    counts[i] += 1
        for i, ind in enumerate(self.individuals):
            base = sums[i] / max(counts[i], 1)
            extra_cost = max(0.0, float(ind.agent.kernel.total_cost_spent) - costs[i])
            ind.fitness = base + self.config.cost_penalty * extra_cost
        self.generation += 1
        best = min(range(len(self.individuals)), key=lambda i: self.individuals[i].fitness)
        return {
            "generation": self.generation,
            "best_index": best,
            "best_fitness": float(self.individuals[best].fitness),
            "fitness": [float(ind.fitness) for ind in self.individuals],
            "active_nodes": [len(ind.agent.graph.active_nodes()) for ind in self.individuals],
            "diversity": population_diversity(self.individuals),
        }

    def reproduce(self) -> Dict[str, Any]:
        if not self.individuals:
            return {"children": 0}
        order = sorted(range(len(self.individuals)), key=lambda i: self.individuals[i].fitness)
        elite_n = max(1, min(int(self.config.elite_count), len(self.individuals)))
        if self.config.diversity_weight > 0.0 and len(order) > 1:
            selected_indices: List[int] = [order[0]]
            remaining = [i for i in order[1:]]
            while len(selected_indices) < elite_n and remaining:
                selected = [self.individuals[i] for i in selected_indices]
                def adjusted(i: int) -> float:
                    ind = self.individuals[i]
                    distance = min(individual_distance(ind, other) for other in selected)
                    return float(ind.fitness) - self.config.diversity_weight * distance
                pick = min(remaining, key=adjusted)
                selected_indices.append(pick)
                remaining.remove(pick)
            selected_indices.sort(key=lambda i: self.individuals[i].fitness)
            elites = [self.individuals[i] for i in selected_indices]
        else:
            elites = [self.individuals[i] for i in order[:elite_n]]
        next_population = [replace(ind, lineage=ind.lineage + (ind.generation,)) for ind in elites]
        children = 0
        events: List[str] = []
        target_size = max(1, int(self.config.population_size))
        while len(next_population) < target_size:
            parent = elites[int(self.rng.integers(len(elites)))]
            child = clone_agent(parent.agent)
            genome = parent.genome
            lineage = parent.lineage + (parent.generation,)
            if (
                self.config.crossover_rate > 0
                and self.rng.random() < self.config.crossover_rate
            ):
                other = elites[int(self.rng.integers(len(elites)))]
                genome = crossover_genomes(parent.genome, other.genome, self.rng)
                cross = crossover_rule(child, other.agent, self.rng)
                events.append(f"cross:{cross}" if cross else "cross:none")
            if self.rng.random() < self.config.mutation_rate:
                genome = mutate_genome(genome, self.rng)
                genome.apply(child)
                event = mutate_graph(child, self.rng)
                events.append(f"mut:{event}")
            else:
                genome.apply(child)
            next_population.append(GeneticIndividual(
                agent=child,
                genome=genome,
                generation=self.generation,
                lineage=lineage,
            ))
            children += 1
        self.individuals = next_population
        return {"children": children, "events": events, "elite_count": len(elites)}

    def run_stream(
        self,
        observations: Sequence[Mapping[str, float]],
        targets: Sequence[Any],
        *,
        eval_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        if len(observations) != len(targets):
            raise ValueError("observations and targets must have equal length")
        window = max(1, int(eval_steps or self.config.eval_steps))
        history: List[Dict[str, Any]] = []
        pos = 0
        while pos < len(observations):
            if self.config.max_generations and len(history) >= self.config.max_generations:
                break
            end = min(pos + window, len(observations))
            report = self.evaluate_window(observations[pos:end], targets[pos:end])
            report["steps"] = end - pos
            history.append(report)
            pos = end
            if pos < len(observations):
                report["reproduction"] = self.reproduce()
        best = min(self.individuals, key=lambda ind: ind.fitness if ind.fitness is not None else float("inf"))
        return {
            "generations": len(history),
            "history": history,
            "best_fitness": float(best.fitness) if best.fitness is not None else None,
            "population": [
                {
                    "generation": ind.generation,
                    "fitness": None if ind.fitness is None else float(ind.fitness),
                    "genome": {
                        "conditional_gates": ind.genome.conditional_gates,
                        "reuse_branches": ind.genome.reuse_branches,
                        "min_rel_val_gain": round(ind.genome.min_rel_val_gain, 4),
                        "eps_explore": round(ind.genome.eps_explore, 4),
                    },
                    "active_nodes": len(ind.agent.graph.active_nodes()),
                    "lineage": list(ind.lineage),
                }
                for ind in self.individuals
            ],
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "config": asdict(self.config),
            "generation": int(self.generation),
            "rng": self.rng.bit_generator.state,
            "individuals": self.individuals,
        }
        target.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        factory: Optional[Callable[[], UnifiedSelfGrowingAgent]] = None,
    ) -> "GeneticV4Population":
        payload = pickle.loads(Path(path).read_bytes())
        obj = cls.__new__(cls)
        obj.config = GeneticConfig(**payload["config"])
        obj.factory = factory if factory is not None else (
            lambda: (_ for _ in ()).throw(RuntimeError("factory unavailable on loaded population"))
        )
        obj.generation = int(payload.get("generation", 0))
        obj.individuals = list(payload["individuals"])
        obj.rng = np.random.default_rng()
        obj.rng.bit_generator.state = payload["rng"]
        return obj
