"""Student solvers for the CVRP evolutionary-algorithms laboratory."""

from __future__ import annotations

import math
import random
from bisect import bisect_left

import numpy as np

from .greedy import nearest_neighbor_permutation
from .optimization import BudgetedObjective, Optimizer


def _random_permutation(n: int, rng: random.Random) -> list[int]:
    result = list(range(n))
    rng.shuffle(result)
    return result


def _reverse_mutation(parent: list[int], rng: random.Random, count: int) -> list[int]:
    child = parent.copy()
    n = len(child)
    for _ in range(count):
        i, j = sorted((rng.randrange(n), rng.randrange(n)))
        child[i : j + 1] = reversed(child[i : j + 1])
    return child


def _geometric_count(rng: random.Random) -> int:
    count = 1
    while rng.randrange(2) == 0:
        count += 1
    return count


def _poisson_count(theta: float, rng: random.Random) -> int:
    # Knuth's exact sampler; theta is clipped below 8 by the adaptive solver.
    threshold = math.exp(-theta)
    product = 1.0
    count = 0
    while product > threshold:
        count += 1
        product *= rng.random()
    return count - 1


def _swap_mutation(parent: list[int], rng: random.Random) -> list[int]:
    child = parent.copy()
    if len(child) > 1:
        i, j = rng.sample(range(len(child)), 2)
        child[i], child[j] = child[j], child[i]
    return child


def _insert_mutation(parent: list[int], rng: random.Random) -> list[int]:
    child = parent.copy()
    if len(child) > 1:
        i, j = rng.sample(range(len(child)), 2)
        item = child.pop(i)
        child.insert(j, item)
    return child


class NonElitistEA(Optimizer):
    """A (mu, lambda) permutation EA; each generation replaces its parents."""

    mu = 6
    offspring_count = 12

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        population: list[tuple[list[int], float]] = []
        for _ in range(min(self.mu, objective.remaining)):
            candidate = _random_permutation(self.instance.n, rng)
            population.append((candidate, objective.evaluate(candidate)))
        while objective.remaining:
            offspring: list[tuple[list[int], float]] = []
            target = min(self.offspring_count, objective.remaining)
            for _ in range(target):
                a = rng.choice(population)
                b = rng.choice(population)
                parent = a if a[1] <= b[1] else b
                child = _reverse_mutation(parent[0], rng, _geometric_count(rng))
                offspring.append((child, objective.evaluate(child)))
            # Comma selection: no parent survives by construction.
            population = sorted(offspring, key=lambda item: item[1])[: self.mu]


class SimulatedAnnealing(Optimizer):
    """Metropolis search with geometric cooling and geometric inversion steps."""

    start_fraction = 0.02
    end_fraction = 0.0001

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        current = _random_permutation(self.instance.n, rng)
        current_cost = objective.evaluate(current)
        initial_temperature = max(1e-9, self.start_fraction * current_cost)
        final_temperature = max(1e-9, self.end_fraction * current_cost)
        total = objective.budget
        while objective.remaining:
            progress = (objective.evaluations - 1) / max(1, total - 2)
            temperature = initial_temperature * (
                final_temperature / initial_temperature
            ) ** progress
            child = _reverse_mutation(current, rng, _geometric_count(rng))
            child_cost = objective.evaluate(child)
            delta = child_cost - current_cost
            if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                current, current_cost = child, child_cost


class AdaptiveMutationEA(Optimizer):
    """A (1+1)-EA adapting the Poisson mean by a one-fifth success rule."""

    alpha = 1.05
    initial_theta = 1.5

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        current = _random_permutation(self.instance.n, rng)
        current_cost = objective.evaluate(current)
        theta = self.initial_theta
        lower, upper = 0.1, 7.5
        self.theta_history = [theta]
        while objective.remaining:
            child = _reverse_mutation(
                current, rng, _poisson_count(theta, rng)
            )
            child_cost = objective.evaluate(child)
            success = child_cost < current_cost
            theta *= self.alpha if success else self.alpha ** (-0.25)
            theta = min(upper, max(lower, theta))
            self.theta_history.append(theta)
            if child_cost <= current_cost:
                current, current_cost = child, child_cost


class FixedMutationEA(Optimizer):
    """Control for AdaptiveMutationEA with a fixed Poisson mean."""

    theta = 1.5

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        current = _random_permutation(self.instance.n, rng)
        current_cost = objective.evaluate(current)
        while objective.remaining:
            child = _reverse_mutation(
                current, rng, _poisson_count(self.theta, rng)
            )
            child_cost = objective.evaluate(child)
            if child_cost <= current_cost:
                current, current_cost = child, child_cost


class PermutationEDA(Optimizer):
    """A rank-marginal EDA sampled by random keys and sorted into a permutation."""

    population_size = 16
    elite_count = 4
    learning_rate = 0.3
    uniform_floor = 0.05

    def _sample(self, cumulative: np.ndarray, rng: random.Random) -> list[int]:
        keys = []
        for item, cdf in enumerate(cumulative):
            sampled_rank = bisect_left(cdf, rng.random())
            keys.append((sampled_rank, rng.random(), item))
        keys.sort()
        return [item for _, _, item in keys]

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        n = self.instance.n
        # probabilities[item, rank] models the rank of each customer.
        probabilities = np.full((n, n), 1.0 / n, dtype=np.float64)
        cumulative = np.cumsum(probabilities, axis=1)
        cumulative[:, -1] = 1.0
        while objective.remaining:
            generation: list[tuple[list[int], float]] = []
            for _ in range(min(self.population_size, objective.remaining)):
                p = self._sample(cumulative, rng)
                if rng.random() < 0.15:
                    p = _reverse_mutation(p, rng, 1)
                generation.append((p, objective.evaluate(p)))
            elites = sorted(generation, key=lambda item: item[1])[
                : min(self.elite_count, len(generation))
            ]
            if not elites:
                break
            empirical = np.zeros_like(probabilities)
            for p, _ in elites:
                for rank, item in enumerate(p):
                    empirical[item, rank] += 1.0 / len(elites)
            empirical *= 1.0 - self.uniform_floor
            empirical += self.uniform_floor / n
            probabilities = (
                (1.0 - self.learning_rate) * probabilities
                + self.learning_rate * empirical
            )
            cumulative = np.cumsum(probabilities, axis=1)
            cumulative[:, -1] = 1.0


class QualityDiversityEA(Optimizer):
    """MAP-Elites archive indexed only by the evaluated solution's route count."""

    single_inversion_probability = 0.75

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.archive: dict[int, tuple[float, tuple[int, ...]]] = {}

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        self.archive = {}
        def register(p: list[int], cost: float) -> None:
            # The assignment explicitly permits this descriptor after evaluation.
            routes = len(self.instance.routes(p))
            incumbent = self.archive.get(routes)
            if incumbent is None or cost < incumbent[0]:
                self.archive[routes] = (cost, tuple(p))

        p = _random_permutation(self.instance.n, rng)
        register(p, objective.evaluate(p))
        while objective.remaining:
            _, parent = rng.choice(list(self.archive.values()))
            mutation_count = 1 if rng.random() < self.single_inversion_probability else _geometric_count(rng)
            child = _reverse_mutation(list(parent), rng, mutation_count)
            register(child, objective.evaluate(child))


class BlackBoxSwapEA(Optimizer):
    """Black-box (1+1)-EA using transpositions and the baseline restart policy."""

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        n = self.instance.n
        current = _random_permutation(n, rng)
        current_cost = objective.evaluate(current)
        stagnant = 0
        patience = max(100, 5 * n)
        while objective.remaining:
            child = _swap_mutation(current, rng)
            child_cost = objective.evaluate(child)
            if child_cost < current_cost:
                current, current_cost = child, child_cost
                stagnant = 0
            else:
                if child_cost == current_cost:
                    current = child
                stagnant += 1
            if stagnant >= patience and objective.remaining:
                current = _random_permutation(n, rng)
                current_cost = objective.evaluate(current)
                stagnant = 0


class GrayBoxLocalSearch(Optimizer):
    """Nearest-neighbor initialization plus distance-guided 2-opt/relocation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._neighbors: list[list[int]] = []

    edge_neighbors = 12
    relocation_neighbors = 8
    patience_factor = 0.5

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        instance = self.instance
        n = instance.n
        self._neighbors = [
            sorted((j for j in range(n) if j != i), key=lambda j: instance.dist[i][j])
            for i in range(n)
        ]
        current = nearest_neighbor_permutation(instance)
        current_cost = objective.evaluate(current)
        positions = [0] * n
        for position, customer in enumerate(current):
            positions[customer] = position
        failures = 0
        while objective.remaining:
            child = current.copy()
            move = rng.random()
            if move < 0.65 and n > 3:
                # Add a spatially short edge by reversing the intervening segment.
                i = rng.randrange(n - 1)
                customer = child[i]
                candidates = [
                    positions[v]
                    for v in self._neighbors[customer][: min(self.edge_neighbors, n - 1)]
                    if positions[v] > i + 1
                ]
                if candidates:
                    j = rng.choice(candidates)
                    child[i + 1 : j + 1] = reversed(child[i + 1 : j + 1])
                else:
                    child = _reverse_mutation(child, rng, 1)
            elif move < 0.9 and n > 2:
                i = rng.randrange(n)
                customer = child[i]
                nearby = self._neighbors[customer][: min(self.relocation_neighbors, n - 1)]
                targets = [positions[v] for v in nearby if positions[v] != i]
                if targets:
                    target = rng.choice(targets)
                    item = child.pop(i)
                    child.insert(target, item)
                else:
                    child = _insert_mutation(child, rng)
            else:
                child = _reverse_mutation(child, rng, _geometric_count(rng))
            child_cost = objective.evaluate(child)
            if child_cost < current_cost:
                current, current_cost = child, child_cost
                positions = [0] * n
                for position, customer in enumerate(current):
                    positions[customer] = position
                failures = 0
            else:
                failures += 1
                if failures >= max(50, int(self.patience_factor * n)):
                    # Kick from the best evaluated solution to explore another basin.
                    current = list(objective.best_permutation)
                    current = _reverse_mutation(current, rng, max(2, n // 50))
                    if objective.remaining:
                        current_cost = objective.evaluate(current)
                        positions = [0] * n
                        for position, customer in enumerate(current):
                            positions[customer] = position
                    failures = 0

