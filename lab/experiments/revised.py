"""Train, freeze, run and analyze the second experiment without reusing test cases.

Commands: python -m experiments.revised tune|freeze|run|analyze
"""
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from CVRP import OnePlusOneEA, GreedyInitializedEA, available_instances, load_instance
from CVRP.fast_routes import accelerate_routes
from CVRP.solvers import (NonElitistEA, SimulatedAnnealing, AdaptiveMutationEA,
    FixedMutationEA, QualityDiversityEA, GrayBoxLocalSearch, PermutationEDA)
from CVRP.revised_solvers import LehmerEDA, BlackBoxMixedEA

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v2'
TRAIN=['X-n101-k25','X-n200-k36','X-n195-k51','X-n223-k34']
OLD_TEST=['X-n115-k10','X-n106-k14','X-n162-k11','X-n176-k26',
          'X-n204-k19','X-n237-k14','X-n256-k16','X-n289-k60']
CLASSES={c.__name__:c for c in (OnePlusOneEA,GreedyInitializedEA,NonElitistEA,
    SimulatedAnnealing,AdaptiveMutationEA,FixedMutationEA,LehmerEDA,
    QualityDiversityEA,BlackBoxMixedEA,GrayBoxLocalSearch,PermutationEDA)}
ALGORITHMS=list(CLASSES)[:-1]
GRIDS={
 'NonElitistEA':[{'mu':a,'offspring_count':b} for a,b in [(1,4),(4,12),(6,24)]],
 'SimulatedAnnealing':[{'start_fraction':a,'end_fraction':1e-4} for a in [.001,.005,.02]],
 'AdaptiveMutationEA':[{'initial_theta':t,'alpha':a} for t,a in [(1.,1.02),(1.5,1.05),(3.,1.05)]],
 'LehmerEDA':[{'population_size':p,'elite_count':p//4,'uniform_floor':.05} for p in [16,32,64]],
 'QualityDiversityEA':[{'single_inversion_probability':p} for p in [.5,.75,1.]],
 'BlackBoxMixedEA':[{'insertion_probability':p,'patience_factor':f,'kick_count':3}
                    for p in [0.,.25,.5] for f in [1.,3.]],
 'GrayBoxLocalSearch':[{'edge_neighbors':a,'relocation_neighbors':b,'patience_factor':.5}
                      for a,b in [(6,4),(12,8),(24,12)]],
}


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def hashes():
    files=['CVRP/solvers.py','CVRP/revised_solvers.py','CVRP/fast_routes.py',
           'CVRP/cpp/split_trace.cpp','CVRP/baseline.py','CVRP/problem.py',
           'CVRP/optimization.py','CVRP/cpp/cvrp.cpp','experiments/revised.py']
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}


def configured(name,parameters):
    return type(name,(CLASSES[name],),parameters)


def holm_adjust(p_values):
    adjusted=[1.]*len(p_values)
    running=0.
    for rank,i in enumerate(sorted(range(len(p_values)),key=lambda i:p_values[i])):
        running=max(running,min(1.,(len(p_values)-rank)*p_values[i]))
        adjusted[i]=running
    return adjusted


def tune():
    OUT.mkdir(exist_ok=True)
    plan={'training_instances':TRAIN,'seeds':list(range(151100,151105)),
          'grids':GRIDS,'criterion':'mean per-instance mean Q_B / baseline mean Q_B; lower wins',
          'baseline':'OnePlusOneEA except gray-box uses GreedyInitializedEA',
          'test_results_read':False,'created_utc':datetime.now(timezone.utc).isoformat()}
    write_json(OUT/'tuning_plan.json',plan)
    configs={name:[{}] for name in ['OnePlusOneEA','GreedyInitializedEA','PermutationEDA']}
    configs.update(GRIDS)
    path=OUT/'tuning_runs.csv'
    rows=[]
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        fields=['instance','algorithm','config_id','parameters','seed','q_b','seconds','evaluations']
        w=csv.DictWriter(f,fields);w.writeheader()
        for case in TRAIN:
            instance=load_instance(case)
            for name,options in configs.items():
                target=accelerate_routes(instance) if name=='QualityDiversityEA' else instance
                for cid,params in enumerate(options):
                    solver_class=configured(name,params)
                    for seed in plan['seeds']:
                        result=solver_class(target,seed=seed,backend='cpp').solve()
                        assert result.evaluations==100*instance.n
                        row=dict(instance=case,algorithm=name,config_id=cid,
                                 parameters=json.dumps(params,sort_keys=True),seed=seed,
                                 q_b=result.best_cost,seconds=result.elapsed_seconds,
                                 evaluations=result.evaluations)
                        rows.append(row);w.writerow(row);f.flush()
                    print('TUNE',case,name,cid,flush=True)
    means={(name,case,cid):statistics.mean(r['q_b'] for r in rows if
            r['algorithm']==name and r['instance']==case and r['config_id']==cid)
           for name,options in configs.items() for cid in range(len(options)) for case in TRAIN}
    selected={name:{} for name in ['OnePlusOneEA','GreedyInitializedEA']}
    scores=[]
    for name,options in GRIDS.items():
        baseline='GreedyInitializedEA' if name=='GrayBoxLocalSearch' else 'OnePlusOneEA'
        values=[]
        for cid,params in enumerate(options):
            score=statistics.mean(means[name,case,cid]/means[baseline,case,0] for case in TRAIN)
            values.append(score)
            scores.append(dict(algorithm=name,config_id=cid,parameters=json.dumps(params,sort_keys=True),
                               mean_normalized_q_b=score))
        selected[name]=options[min(range(len(options)),key=lambda i:values[i])]
    selected['FixedMutationEA']={'theta':selected['AdaptiveMutationEA']['initial_theta']}
    write_csv(OUT/'tuning_scores.csv',scores)
    write_json(OUT/'selected_parameters.json',selected)
    print(json.dumps(selected,indent=2),flush=True)


def freeze():
    path=OUT/'protocol.json'
    if path.exists():raise RuntimeError('Frozen protocol already exists')
    selected=json.loads((OUT/'selected_parameters.json').read_text())
    rng=random.Random(2026111501)
    tests=[];strata=[(100,149),(150,199),(200,249),(250,349),(350,449)]
    for lo,hi in strata:
        group=sorted(n for n in available_instances() if n not in TRAIN+OLD_TEST and
                     lo<=int(n.split('-')[1][1:])-1<=hi)
        tests+=rng.sample(group,2)
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
        'training':TRAIN,'previous_test_excluded':OLD_TEST,'test':tests,
        'selection_seed':2026111501,'strata':strata,'repeats':20,
        'seeds':{case:{name:[15110000+ci*10000000+idx*10000+r for r in range(20)]
                      for idx,name in enumerate(ALGORITHMS)} for ci,case in enumerate(tests)},
        'parameters':selected,'budget':'100*n','backend':'cpp',
        'statistical_unit':'test instance; median of 20 independent runs',
        'test_definition':'one-sided exact sign test on per-instance median reductions; zero differences omitted',
        'null':'P(improvement)>1/2 is not established; alternative P(improvement)>1/2',
        'multiplicity':'Holm correction across all 17 comparisons',
        'comparisons':[[a,b] for a in ALGORITHMS[2:] for b in ALGORITHMS[:2]]+
                      [['AdaptiveMutationEA','FixedMutationEA']],
        'effect':'median percentage reduction across 10 instances; positive is better',
        'runtime_note':'QD uses exact native split-trace through inherited routes(); all fitness uses unmodified provided C++',
        'source_sha256':hashes(),'python':sys.version,'platform':platform.platform(),
        'numpy_version':np.__version__}
    write_json(path,manifest)
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


def run():
    manifest=json.loads((OUT/'protocol.json').read_text())
    assert manifest['source_sha256']==hashes(),'Sources changed after protocol freeze'
    path=OUT/'runs.csv'
    if path.exists():raise RuntimeError('Final runs already exist; use analyze')
    records=[];traces={};archives=[]
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        fields=['instance','n','algorithm','repeat','seed','q_b','seconds','evaluations','budget','best_permutation']
        w=csv.DictWriter(f,fields);w.writeheader()
        for case_index,case in enumerate(manifest['test']):
            instance=load_instance(case)
            for name in ALGORITHMS:
                target=accelerate_routes(instance) if name=='QualityDiversityEA' else instance
                cls=configured(name,manifest['parameters'][name])
                for repeat,seed in enumerate(manifest['seeds'][case][name]):
                    solver=cls(target,seed=seed,backend='cpp');result=solver.solve()
                    assert result.evaluations==result.budget==100*instance.n
                    assert sorted(result.best_permutation)==list(range(instance.n))
                    assert result.best_cost==min(result.history)
                    # Independent post-run audit, never available to the search.
                    assert result.best_cost==instance.dynamic_programming_fitness(result.best_permutation)
                    row=dict(instance=case,n=instance.n,algorithm=name,repeat=repeat,seed=seed,
                        q_b=result.best_cost,seconds=result.elapsed_seconds,evaluations=result.evaluations,
                        budget=result.budget,best_permutation=json.dumps(result.best_permutation))
                    w.writerow(row);f.flush();records.append(row)
                    if case_index==0:
                        stride=max(1,result.budget//200)
                        indices=list(range(0,result.budget,stride))+[result.budget-1]
                        best=np.minimum.accumulate(result.history)
                        traces[f'{name}:{repeat}']={'evaluations':[i+1 for i in indices],
                                                   'best':[float(best[i]) for i in indices]}
                        if name=='AdaptiveMutationEA' and repeat==0:
                            write_csv(OUT/'mutation_trace.csv',[dict(evaluation=i+1,best_q_b=float(best[i]),
                                theta=solver.theta_history[i]) for i in range(result.budget)])
                    if name=='QualityDiversityEA':
                        for routes,(cost,p) in solver.archive.items():
                            assert len(instance.routes(p))==routes
                            assert instance.dynamic_programming_fitness(p)==cost
                            archives.append(dict(instance=case,repeat=repeat,routes=routes,q_b=cost,
                                                 permutation=list(p)))
                    print('FINAL',case,name,repeat+1,round(result.best_cost),round(result.elapsed_seconds,3),flush=True)
            write_json(OUT/'progress.json',traces)
            write_json(OUT/'archives.json',archives)
    analyze()


def analyze():
    manifest=json.loads((OUT/'protocol.json').read_text())
    rows=list(csv.DictReader((OUT/'runs.csv').open(encoding='utf-8-sig')))
    assert len(rows)==len(ALGORITHMS)*len(manifest['test'])*manifest['repeats']
    summaries=[];medians={}
    for case in manifest['test']:
        for name in ALGORITHMS:
            selected=[r for r in rows if r['instance']==case and r['algorithm']==name]
            assert len(selected)==20 and len({r['seed'] for r in selected})==20
            vals=[float(r['q_b']) for r in selected]
            medians[name,case]=statistics.median(vals)
            summaries.append(dict(instance=case,n=selected[0]['n'],algorithm=name,
                median_q_b=statistics.median(vals),mean_q_b=statistics.mean(vals),
                sd_q_b=statistics.stdev(vals),q25=float(np.percentile(vals,25)),
                q75=float(np.percentile(vals,75)),
                mean_seconds=statistics.mean(float(r['seconds']) for r in selected)))
    write_csv(OUT/'per_instance.csv',summaries)
    comparisons=[]
    for name,base in manifest['comparisons']:
        effects=[100*(medians[base,case]-medians[name,case])/medians[base,case] for case in manifest['test']]
        wins=sum(x>0 for x in effects);losses=sum(x<0 for x in effects)
        p=float(binomtest(wins,wins+losses,.5,alternative='greater').pvalue) if wins+losses else 1.
        comparisons.append(dict(algorithm=name,baseline=base,wins=wins,losses=losses,
            ties=len(effects)-wins-losses,median_percent_reduction=statistics.median(effects),
            effect_q25=float(np.percentile(effects,25)),effect_q75=float(np.percentile(effects,75)),p_raw=p))
    adjusted=holm_adjust([r['p_raw'] for r in comparisons])
    for row,p in zip(comparisons,adjusted):row['p_holm']=p
    write_csv(OUT/'comparisons.csv',comparisons)
    print('ANALYSIS',len(rows),'runs; budgets and solutions audited',flush=True)
    for row in comparisons:print(row,flush=True)


if __name__=='__main__':
    {'tune':tune,'freeze':freeze,'run':run,'analyze':analyze}[sys.argv[1]]()
