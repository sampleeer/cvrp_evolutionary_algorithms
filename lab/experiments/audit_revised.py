"""Read-only audit of the frozen experiment; exits nonzero on any mismatch."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from CVRP import load_instance
from .revised import ALGORITHMS, OUT, TRAIN, hashes, holm_adjust


def read(name):
    return list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))


def main():
    p=json.loads((OUT/'protocol.json').read_text())
    assert p['source_sha256']==hashes()
    assert len(p['test'])==len(set(p['test']))==10
    assert not set(p['test'])&set(p['training']+p['previous_test_excluded'])
    for filename,expected in {
        'CVRP/baseline.py':'edb59247d4216ccebb7fd53e9058b010f271fa3ccb097cb0b3080740977aea17',
        'CVRP/problem.py':'7fabcfc0bb8bdd1eb0e6432e22bfdb724d69f0bb32fb35f8922709f898840376',
        'CVRP/optimization.py':'82890804bac83853f93cc7a8fd5d2aa0803fcf65f7bbcd9f61bba7a7625a5125',
        'CVRP/cpp/cvrp.cpp':'a75343745dd22532d92ac01a70d34ee47a774c58e743dcc246557ec3caf10f7d',
    }.items():
        actual=hashlib.sha256((OUT.parent/filename).read_bytes()).hexdigest()
        assert actual==expected,filename
    rows=read('runs.csv')
    assert len(rows)==2000
    assert len({(r['instance'],r['algorithm'],r['repeat']) for r in rows})==2000
    assert len({r['seed'] for r in rows})==2000
    for case in p['test']:
        instance=load_instance(case)
        for name in ALGORITHMS:
            selected=[r for r in rows if r['instance']==case and r['algorithm']==name]
            assert len(selected)==20
            assert {int(r['seed']) for r in selected}==set(p['seeds'][case][name])
            for row in selected:
                assert int(row['n'])==instance.n
                assert int(row['evaluations'])==int(row['budget'])==100*instance.n
                perm=json.loads(row['best_permutation'])
                assert instance.dynamic_programming_fitness(perm)==float(row['q_b'])
    comparisons=read('comparisons.csv')
    assert [(r['algorithm'],r['baseline']) for r in comparisons]==[tuple(x) for x in p['comparisons']]
    raw=[]
    for row in comparisons:
        effects=[]
        for case in p['test']:
            a=statistics.median(float(r['q_b']) for r in rows if r['instance']==case and r['algorithm']==row['algorithm'])
            b=statistics.median(float(r['q_b']) for r in rows if r['instance']==case and r['algorithm']==row['baseline'])
            effects.append(100*(b-a)/b)
        wins=sum(x>0 for x in effects);n=sum(x!=0 for x in effects)
        exact=sum(math.comb(n,k) for k in range(wins,n+1))/2**n if n else 1.
        assert exact==float(row['p_raw'])
        assert statistics.median(effects)==float(row['median_percent_reduction'])
        raw.append(exact)
    for expected,row in zip(holm_adjust(raw),comparisons):
        assert expected==float(row['p_holm'])
    tune=read('tuning_runs.csv');scores=read('tuning_scores.csv')
    assert len(tune)==540
    assert set(r['instance'] for r in tune)==set(TRAIN)
    for name in set(r['algorithm'] for r in scores):
        best=min((r for r in scores if r['algorithm']==name),key=lambda r:float(r['mean_normalized_q_b']))
        assert json.loads(best['parameters'])==p['parameters'][name]
    assert p['parameters']['FixedMutationEA']['theta']==p['parameters']['AdaptiveMutationEA']['initial_theta']
    archives=json.loads((OUT/'archives.json').read_text())
    assert len({(a['instance'],a['repeat'],a['routes']) for a in archives})==len(archives)
    for case in p['test']:
        inst=load_instance(case)
        for a in [a for a in archives if a['instance']==case]:
            assert len(inst.routes(a['permutation']))==a['routes']
            assert inst.dynamic_programming_fitness(a['permutation'])==a['q_b']
    print(f'PASS: 540 train runs, 2000 final runs, {len(archives)} QD elites, 17 comparisons.')
    print('PASS: original evaluator/baselines, frozen source hashes, disjoint cases, seeds, budgets, solutions, statistics.')


if __name__=='__main__':main()
