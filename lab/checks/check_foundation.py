"""Independent checks for step 2: decoder, budget and supplied baselines.

Run from lab/: python3 -m unittest discover -s checks -p 'check_foundation.py' -v
Only the standard library is required for the Python backend.
"""

import itertools
import math
import random
import unittest

from CVRP import (
    BudgetedObjective, BudgetExhausted, GreedyInitializedEA, OnePlusOneEA,
    ProblemInstance, load_instance, make_fitness,
)
from CVRP.optimization import default_budget


def example():
    positions = (1, 2, 10, 11)
    return ProblemInstance(
        "four-on-a-line", 2, (1, 1, 1, 1),
        tuple(tuple(abs(a - b) for b in positions) for a in positions), positions,
    )


def route_length(instance, route):
    return (instance.depot_dist[route[0]] + instance.depot_dist[route[-1]]
            + sum(instance.dist[a][b] for a, b in zip(route, route[1:])))


def all_splits(instance, permutation):
    """Enumerate all 2^(n-1) boundary masks; no dynamic programming."""
    for mask in range(1 << (instance.n - 1)):
        routes, start = [], 0
        for end in range(1, instance.n + 1):
            if end == instance.n or mask & (1 << (end - 1)):
                routes.append(permutation[start:end])
                start = end
        if all(sum(instance.node_q[i] for i in r) <= instance.capacity for r in routes):
            yield sum(route_length(instance, r) for r in routes)


class FoundationChecks(unittest.TestCase):
    def test_hand_calculated_example(self):
        instance = example()
        self.assertEqual(instance.dynamic_programming_fitness((0, 1, 2, 3)), 26)
        self.assertEqual(instance.dynamic_programming_fitness((0, 2, 1, 3)), 42)

    def test_dp_against_exhaustive_boundary_masks(self):
        rng = random.Random(20261115)
        cases = [example()]
        for n in (1, 2, 3, 5, 6):
            points = [(rng.randrange(30), rng.randrange(30)) for _ in range(n)]
            cases.append(ProblemInstance(
                f"generated-{n}", 5, tuple(rng.randint(1, 5) for _ in points),
                tuple(tuple(round(math.dist(a, b)) for b in points) for a in points),
                tuple(round(math.hypot(*a)) for a in points),
            ))
        checked = 0
        for instance in cases:
            for p in itertools.permutations(range(instance.n)):
                expected = min(all_splits(instance, p))
                self.assertEqual(instance.dynamic_programming_fitness(p), expected)
                routes = instance.routes(p)
                self.assertEqual(tuple(i for r in routes for i in r), p)
                self.assertTrue(all(sum(instance.node_q[i] for i in r) <= instance.capacity
                                    for r in routes))
                self.assertEqual(sum(route_length(instance, r) for r in routes), expected)
                checked += 1
        self.assertEqual(checked, 873)

    def test_reject_invalid_permutations(self):
        for p in ((0, 0, 2, 3), (0, 1, 2), (0, 1, 2, 4),
                  (0, 1, 2, -1), (0, 1, 2, 3.0), (False, 1, 2, 3)):
            with self.subTest(p=p), self.assertRaises(ValueError):
                example().dynamic_programming_fitness(p)

    def test_repeat_calls_cost_budget_and_best_survives_worsening(self):
        objective = BudgetedObjective(example(), 3, backend="python")
        for p in ((0, 1, 2, 3), (0, 1, 2, 3), (0, 2, 1, 3)):
            objective.evaluate(p)
        self.assertEqual(list(objective.history), [26, 26, 42])
        self.assertEqual(objective.best_cost, 26)
        self.assertEqual(objective.best_permutation, (0, 1, 2, 3))
        self.assertEqual(objective.evaluations, 3)
        self.assertEqual(objective.remaining, 0)
        with self.assertRaises(BudgetExhausted):
            objective.evaluate((0, 1, 2, 3))
        self.assertEqual(objective.evaluations, 3)

    def test_route_descriptor_has_no_budget_charge(self):
        instance = example()
        objective = BudgetedObjective(instance, 3, backend="python")
        p = (0, 1, 2, 3)
        objective.evaluate(p)
        self.assertEqual(len(instance.routes(p)), 2)
        self.assertEqual(objective.evaluations, 1)

    def test_baselines_budget_seed_and_global_best(self):
        for cls in (OnePlusOneEA, GreedyInitializedEA):
            for budget in (1, 101, 400):
                with self.subTest(cls=cls.__name__, budget=budget):
                    a = cls(example(), budget=budget, seed=41, backend="python").solve()
                    b = cls(example(), budget=budget, seed=41, backend="python").solve()
                    self.assertEqual(a.evaluations, budget)
                    self.assertEqual(a.history, b.history)
                    self.assertEqual(a.best_permutation, b.best_permutation)
                    self.assertEqual(a.best_cost, min(a.history))
                    self.assertEqual(sorted(a.best_permutation), list(range(4)))

    def test_black_box_baseline_reads_only_size(self):
        class SizeOnly:
            n = 4

            def __getattr__(self, name):
                raise AssertionError(f"Forbidden problem access: {name}")

        objective = BudgetedObjective(example(), 400, backend="python")
        OnePlusOneEA(SizeOnly())._optimize(objective, random.Random(42))
        self.assertEqual(objective.evaluations, 400)

    def test_customer_count_excludes_depot(self):
        instance = load_instance("X-n101-k25")
        self.assertEqual(instance.n, 100)
        self.assertEqual(default_budget(instance), 10000)

    def test_native_matches_python(self):
        instance = example()
        try:
            native = make_fitness(instance, backend="cpp")
        except ImportError as error:
            self.skipTest(str(error))
        for p in itertools.permutations(range(instance.n)):
            self.assertEqual(native(p), min(all_splits(instance, p)))
        real = load_instance("X-n101-k25")
        native = make_fitness(real, backend="cpp")
        rng = random.Random(20261115)
        for _ in range(20):
            p = list(range(real.n))
            rng.shuffle(p)
            self.assertEqual(native(p), real.dynamic_programming_fitness(p))


if __name__ == "__main__":
    unittest.main(verbosity=2)
