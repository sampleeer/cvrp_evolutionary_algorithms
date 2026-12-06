"""Behavioral checks; controlled costs distinguish acceptance and selection rules."""
import itertools
import math
import random
import unittest
from unittest.mock import patch

import numpy as np
from CVRP import BudgetedObjective, ProblemInstance
from CVRP.fast_routes import accelerate_routes
from CVRP.solvers import (NonElitistEA, SimulatedAnnealing, AdaptiveMutationEA,
    FixedMutationEA, PermutationEDA, QualityDiversityEA, BlackBoxSwapEA, GrayBoxLocalSearch)
from CVRP.revised_solvers import LehmerEDA, BlackBoxMixedEA, decode_lehmer
from CVRP import load_instance
from check_foundation import example


class ScriptedObjective:
    def __init__(self, costs):
        self.costs=costs; self.budget=len(costs); self.evaluations=0
        self.best_cost=float('inf'); self.best_permutation=None
    @property
    def remaining(self):return self.budget-self.evaluations
    def evaluate(self,p):
        value=self.costs[self.evaluations];self.evaluations+=1
        if value<self.best_cost:self.best_cost=value;self.best_permutation=tuple(p)
        return value


class AlgorithmChecks(unittest.TestCase):
    def test_comma_selection_discards_better_parents(self):
        # Generation 1 is worse; generation 2 must mutate its offspring anyway.
        solver=NonElitistEA(example());solver.mu=1;solver.offspring_count=1
        parents=[]
        def mutate(p,r,count):parents.append(p.copy());return p[1:]+p[:1]
        with patch('CVRP.solvers._reverse_mutation',mutate):
            solver._optimize(ScriptedObjective([1,10,11]),random.Random(4))
        self.assertEqual(parents[1],parents[0][1:]+parents[0][:1])

    def test_annealing_accepts_and_rejects_worsening(self):
        for fraction,accept in ((100,True),(1e-9,False)):
            solver=SimulatedAnnealing(example());solver.start_fraction=fraction
            seen=[]
            def mutate(p,r,count):seen.append(p.copy());return p[1:]+p[:1]
            with patch('CVRP.solvers._reverse_mutation',mutate):
                solver._optimize(ScriptedObjective([10,11,12]),random.Random(8))
            expected=seen[0][1:]+seen[0][:1] if accept else seen[0]
            self.assertEqual(seen[1],expected)

    def test_adaptation_strict_success_and_log_balance(self):
        solver=AdaptiveMutationEA(example())
        solver._optimize(ScriptedObjective([10,9,9,10]),random.Random(2))
        expected=[1.5,1.5*1.05,1.5*1.05**.75,1.5*1.05**.5]
        np.testing.assert_allclose(solver.theta_history,expected)
        self.assertAlmostEqual(.2*math.log(1.05)+.8*math.log(1.05**(-.25)),0)

    def test_annealing_cooling_endpoints(self):
        solver=SimulatedAnnealing(example())
        exponents=[]
        def reject(exponent):exponents.append(exponent);return 0.
        with patch('CVRP.solvers.math.exp',reject):
            solver._optimize(ScriptedObjective([10,11,11,11]),random.Random(8))
        expected=[-1/.2,-1/math.sqrt(.2*.001),-1/.001]
        np.testing.assert_allclose(exponents,expected)

    def test_lehmer_bijection_and_positive_probabilities(self):
        codes=itertools.product(*[range(5-i) for i in range(5)])
        decoded={tuple(decode_lehmer(c)) for c in codes}
        self.assertEqual(decoded,set(itertools.permutations(range(5))))
        solver=LehmerEDA(example(),seed=42,backend='cpp');solver.solve()
        for p in solver.probabilities:
            self.assertAlmostEqual(float(sum(p)),1);self.assertTrue(np.all(p>0))

    def test_all_solvers_budget_reproducibility_and_single_customer(self):
        classes=(NonElitistEA,SimulatedAnnealing,AdaptiveMutationEA,FixedMutationEA,
                 PermutationEDA,LehmerEDA,QualityDiversityEA,BlackBoxSwapEA,
                 BlackBoxMixedEA,GrayBoxLocalSearch)
        singleton=ProblemInstance('one',1,(1,),((0,),),(2,))
        for cls in classes:
            for instance in (example(),singleton):
                for budget in (1,7,73):
                    with self.subTest(cls=cls.__name__,n=instance.n,budget=budget):
                        solver=cls(instance,budget=budget,seed=3,backend='cpp')
                        a=solver.solve();b=solver.solve()
                        self.assertEqual(a.evaluations,budget)
                        self.assertEqual(a.history,b.history)
                        self.assertEqual(a.best_cost,min(a.history))
                        self.assertEqual(sorted(a.best_permutation),list(range(instance.n)))

    def test_black_box_access_is_size_only(self):
        class SizeOnly:
            n=4
            def __getattr__(self,key):raise AssertionError(key)
        for cls in (NonElitistEA,SimulatedAnnealing,AdaptiveMutationEA,FixedMutationEA,
                    PermutationEDA,LehmerEDA,BlackBoxSwapEA,BlackBoxMixedEA):
            objective=BudgetedObjective(example(),123,backend='cpp')
            cls(SizeOnly())._optimize(objective,random.Random(42))
            self.assertEqual(objective.evaluations,123)

    def test_qd_only_uses_count_after_evaluation(self):
        instance=example(); objective=BudgetedObjective(instance,400,backend='cpp')
        evaluated={};evaluate=objective.evaluate
        def record(p):
            cost=evaluate(p);evaluated[tuple(p)]=cost;return cost
        objective.evaluate=record
        class CountOnly:
            n=instance.n
            def routes(self,p):
                if tuple(p) not in evaluated:raise AssertionError('Unevaluated descriptor')
                class Descriptor:
                    def __len__(self):return len(instance.routes(p))
                    def __iter__(self):raise AssertionError('Route contents forbidden')
                return Descriptor()
            def __getattr__(self,key):raise AssertionError(key)
        solver=QualityDiversityEA(CountOnly());solver._optimize(objective,random.Random(7))
        for m,(cost,p) in solver.archive.items():
            self.assertEqual(m,len(instance.routes(p)))
            self.assertEqual(cost,min(v for p2,v in evaluated.items() if len(instance.routes(p2))==m))

    def test_fast_decoder_preserves_routes_and_ties(self):
        instances=[example()]
        for n in (1,3,5,6):
            instances.append(ProblemInstance(f'ties-{n}',2,(1,)*n,
                tuple((0,)*n for _ in range(n)),(0,)*n))
        for inst in instances:
            fast=accelerate_routes(inst)
            for p in itertools.permutations(range(inst.n)):
                self.assertEqual(inst._optimal_split(p),tuple(fast._optimal_split(p)))
                self.assertEqual(inst.routes(p),fast.routes(p))

    def test_fast_decoder_on_variable_demands_and_real_data(self):
        rng=random.Random(151122)
        for n in range(1,9):
            inst=ProblemInstance(f'varied-{n}',5,tuple(rng.randint(0,5) for _ in range(n)),
                tuple(tuple(rng.randrange(20) for _ in range(n)) for _ in range(n)),
                tuple(rng.randrange(20) for _ in range(n)))
            fast=accelerate_routes(inst)
            for _ in range(25):
                p=list(range(n));rng.shuffle(p)
                self.assertEqual(inst.routes(p),fast.routes(p))
                self.assertEqual(inst._optimal_split(p),tuple(fast._optimal_split(p)))
        inst=load_instance('X-n101-k25');fast=accelerate_routes(inst)
        for _ in range(20):
            p=list(range(inst.n));rng.shuffle(p)
            self.assertEqual(inst.routes(p),fast.routes(p))

    def test_sign_test_and_holm_known_cases(self):
        from experiments.revised import holm_adjust
        from scipy.stats import binomtest
        self.assertEqual(binomtest(10,10,.5,alternative='greater').pvalue,1/1024)
        np.testing.assert_allclose(holm_adjust([.01,.04,.03]),[.03,.06,.06])
        np.testing.assert_allclose(holm_adjust([1/1024,1,1/1024]),[3/1024,1,3/1024])


if __name__=='__main__':unittest.main(verbosity=2)
