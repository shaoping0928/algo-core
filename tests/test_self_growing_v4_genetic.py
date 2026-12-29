import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.self_growing.v4 import (
    GeneticConfig,
    GeneticV4Population,
    StrategyGenome,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)
from core.self_growing.v4.edits import ExprNode
from core.self_growing.v4.genetic import (
    clone_agent,
    crossover_genomes,
    crossover_rule,
    individual_distance,
    mutate_genome,
    mutate_graph,
    population_diversity,
)


def _factory():
    return UnifiedSelfGrowingAgent(
        ["x0", "x1"],
        ("y",),
        kernel_config=UnifiedKernelConfig(
            min_shadow_trials=2,
            min_shadow_util_gain=0.001,
            min_shadow_rel_err_drop=0.01,
            min_shadow_win_rate=0.0,
        ),
        min_history=10,
        max_history=64,
        memory_max_slots=0,
        seed=0,
    )


class GeneticV4Tests(unittest.TestCase):
    def test_strategy_genome_mutation_and_crossover_are_bounded(self):
        rng = np.random.default_rng(1)
        base = StrategyGenome()
        for _ in range(50):
            mutated = mutate_genome(base, rng)
            self.assertGreaterEqual(mutated.min_rel_val_gain, 0.02)
            self.assertLessEqual(mutated.min_rel_val_gain, 0.5)
            self.assertGreaterEqual(mutated.eps_explore, 0.0)
            self.assertLessEqual(mutated.eps_explore, 0.5)
            child = crossover_genomes(base, mutated, rng)
            self.assertIn(child.conditional_gates, (True, False))
            self.assertIn(child.min_rel_val_gain, (base.min_rel_val_gain, mutated.min_rel_val_gain))

    def test_mutation_runs_through_real_editor(self):
        rng = np.random.default_rng(3)
        agent = _factory()
        for t in range(40):
            x0, x1 = float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2))
            obs = {"x0": x0, "x1": x1}
            agent.settle(agent.predict(obs), {"y": x0 * x1}, allow_edits=False)
        event = mutate_graph(agent, rng)
        self.assertTrue(event)

    def test_crossover_copies_an_input_only_rule_as_shadow(self):
        rng = np.random.default_rng(0)
        donor = _factory()
        child = _factory()
        mat = {"x0": rng.uniform(-2, 2, 40), "x1": rng.uniform(-2, 2, 40)}
        y = mat["x0"] + mat["x1"]
        expr = ExprNode("call", "add", (ExprNode("var", "x0"), ExprNode("var", "x1")))
        node = donor.editor._register_stateless_candidate(
            "y", "compose", expr, 1.0, 0.0, mat, y, mat, y, trials_used=1
        )
        self.assertIsNotNone(node)
        node.status = "consolidated"
        copied = crossover_rule(child, donor, rng)
        self.assertIsNotNone(copied)
        self.assertEqual(child.graph.nodes[copied].status, "shadow")
        self.assertEqual(child.graph.nodes[copied].target_port, "y")

    def test_crossover_copies_shared_dependency_closure(self):
        rng = np.random.default_rng(0)
        donor = UnifiedSelfGrowingAgent(
            ["x0", "x1", "x2"], ("y",),
            kernel_config=UnifiedKernelConfig(enable_shared_computations=True),
            memory_max_slots=0,
        )
        child = UnifiedSelfGrowingAgent(
            ["x0", "x1", "x2"], ("y",), memory_max_slots=0,
        )
        mat = {"x0": rng.uniform(-2, 2, 40), "x1": rng.uniform(-2, 2, 40),
               "x2": rng.uniform(-2, 2, 40)}
        y = mat["x0"] * mat["x1"] + mat["x2"]
        expr = ExprNode(
            "call", "add",
            (ExprNode("call", "mul", (ExprNode("var", "x0"), ExprNode("var", "x1"))),
             ExprNode("var", "x2")),
        )
        root = donor.editor._register_stateless_candidate(
            "y", "compose", expr, 1.0, 0.0, mat, y, mat, y, trials_used=1
        )
        self.assertIsNotNone(root)
        shared = next(nd for nd in donor.graph.nodes.values() if nd.target_port is None)
        shared.status = "provisional"
        root.status = "provisional"
        copied = crossover_rule(child, donor, rng)
        self.assertIsNotNone(copied)
        copied_nodes = [nd for nd in child.graph.nodes.values() if nd.status == "shadow"]
        self.assertGreaterEqual(len(copied_nodes), 2)
        self.assertTrue(any(nd.target_port is None for nd in copied_nodes))
        self.assertTrue(any(
            nd.node_id == copied
            and any(dep in child.graph.nodes and child.graph.nodes[dep].target_port is None
                    for dep in nd.deps)
            for nd in copied_nodes
        ))

    def test_diversity_selection_and_population_checkpoint(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-2, 2, (40, 2))
        y = x[:, 0] * x[:, 1]
        obs = [{"x0": float(a), "x1": float(b)} for a, b in x]
        targets = [float(v) for v in y]
        pop = GeneticV4Population(
            _factory,
            GeneticConfig(
                population_size=4, elite_count=2, eval_steps=20,
                mutation_rate=0.0, crossover_rate=0.0, diversity_weight=0.5, seed=2,
            ),
        )
        pop.individuals[1].genome = StrategyGenome(
            conditional_gates=False, reuse_branches=False,
            min_rel_val_gain=0.3, eps_explore=0.2,
        )
        self.assertGreater(population_diversity(pop.individuals), 0.0)
        self.assertGreater(
            individual_distance(pop.individuals[0], pop.individuals[1]), 0.0
        )
        report = pop.run_stream(obs[:20], targets[:20])
        self.assertIn("diversity", report["history"][0])
        path = Path(tempfile.gettempdir()) / "v4_genetic_test.pkl"
        try:
            pop.save(path)
            restored = GeneticV4Population.load(path)
            self.assertEqual(len(restored.individuals), 4)
            self.assertEqual(restored.config.diversity_weight, 0.5)
            self.assertEqual(restored.generation, pop.generation)
            self.assertEqual(
                population_diversity(restored.individuals),
                population_diversity(pop.individuals),
            )
            restored.reproduce()
            self.assertEqual(len(restored.individuals), 4)
        finally:
            path.unlink(missing_ok=True)

    def test_population_evolves_and_selection_uses_future_windows(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-2, 2, (120, 2))
        y = x[:, 0] * x[:, 1]
        observations = [{"x0": float(a), "x1": float(b)} for a, b in x]
        targets = [float(v) for v in y]
        pop = GeneticV4Population(
            _factory,
            GeneticConfig(
                population_size=4, elite_count=2, eval_steps=30,
                mutation_rate=1.0, crossover_rate=0.5, max_generations=4, seed=1,
            ),
        )
        report = pop.run_stream(observations, targets)
        self.assertEqual(report["generations"], 4)
        first = report["history"][0]["best_fitness"]
        last = report["history"][-1]["best_fitness"]
        self.assertLessEqual(last, first)
        self.assertLess(last, 0.1)
        events = [
            e for h in report["history"] for e in h.get("reproduction", {}).get("events", [])
        ]
        self.assertTrue(any(e.startswith("mut:") for e in events))
        self.assertTrue(all(np.isfinite(v) for v in report["history"][0]["fitness"]))
        # Clone must be independent and reject pending receipts.
        clone = clone_agent(_factory())
        self.assertIsNot(clone, pop.individuals[0])
        self.assertIsNone(clone.kernel._pending)


if __name__ == "__main__":
    unittest.main()
