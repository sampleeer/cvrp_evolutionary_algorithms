"""Algorithms tied to lecture 3 (Lehmer UMDA) and lecture 2 (local EA)."""
import random
from bisect import bisect_right

import numpy as np

from .optimization import Optimizer
from .solvers import _random_permutation, _reverse_mutation, _insert_mutation


def decode_lehmer(code):
    remaining = list(range(len(code)))
    return [remaining.pop(int(digit)) for digit in code]


class LehmerEDA(Optimizer):
    """Categorical UMDA with a uniform mixture, lecture 3 PDF pp. 30–31."""
    population_size = 32
    elite_count = 8
    uniform_floor = 0.05

    def _optimize(self, objective, rng):
        n = self.instance.n
        probabilities = [np.full(n-i, 1/(n-i)) for i in range(n)]
        while objective.remaining:
            cdfs = [np.cumsum(p).tolist() for p in probabilities]
            for cdf in cdfs:
                cdf[-1] = 1.0
            generation = []
            for _ in range(min(self.population_size, objective.remaining)):
                code = [bisect_right(cdf, rng.random()) for cdf in cdfs]
                permutation = decode_lehmer(code)
                generation.append((objective.evaluate(permutation), code))
            elites = sorted(generation, key=lambda pair: pair[0])[:self.elite_count]
            for i in range(n):
                counts = np.bincount([code[i] for _, code in elites], minlength=n-i)
                probabilities[i] = ((1-self.uniform_floor)*counts/len(elites)
                                    + self.uniform_floor/(n-i))
            self.probabilities = probabilities


class BlackBoxMixedEA(Optimizer):
    """Single local moves, neutral acceptance, and kicks from the best point.

    Problem access is limited to n. Every proposed permutation is evaluated.
    """
    insertion_probability = 0.25
    patience_factor = 1.0
    kick_count = 3

    def _optimize(self, objective, rng):
        n = self.instance.n
        current = _random_permutation(n, rng)
        cost = objective.evaluate(current)
        failures = 0
        while objective.remaining:
            if n < 2:
                child = current.copy()
            elif rng.random() < self.insertion_probability:
                child = _insert_mutation(current, rng)
            else:
                a, b = sorted(rng.sample(range(n), 2))
                child = current.copy()
                child[a:b+1] = reversed(child[a:b+1])
            value = objective.evaluate(child)
            improved = value < cost
            if value <= cost:
                current, cost = child, value
            failures = 0 if improved else failures + 1
            if failures >= max(50, int(self.patience_factor*n)) and objective.remaining:
                child = _reverse_mutation(list(objective.best_permutation), rng, self.kick_count)
                cost = objective.evaluate(child)
                current, failures = child, 0
