"""Counterfactual scheduling sensitivity. No GPU inference or judge metrics."""
from research.v06.practice import replay,metrics
from research.v06.submission import Engine
import json
from pathlib import Path
from statistics import median
import random

fixture=json.loads(Path("benchmark/fixtures/public-workloads.json").read_text())
def rows(name):
    return [dict(request_id=x['request_id'],output_tokens=x['output_tokens'],arrival_ms=x['arrival_ms'],
                 steady=x.get('steady',False),prompt_ids=[1]*x['prompt_tokens']) for x in fixture[name]]

def simulate(trace, mode, d=36, p=45, jitter=0, seed=0,cap=2):
    rng=random.Random(seed)
    now=0.
    def sleep(t):
        nonlocal now
        now+=t
    def forward(ids,cache,commit):
        sleep((p if cache is None or len(ids)>1 else d)*(1+jitter*rng.uniform(-1,1))/1000)
        return 1,True
    e=Engine(forward,8,mode)
    e.recovery_limit=cap
    r=replay(e,trace,True,lambda:now,sleep)
    stats=metrics(r,trace,r['token_ids'])
    delayed=[r['commit_ms'][x['request_id']] for x in trace if not x['steady']]
    return [max((b-a for t in delayed for a,b in zip(t,t[1:])),default=0),
            stats['worst_gap_p95_ms'],stats['ttft_p95_ms'],stats['makespan_ms']]

def stress(seed):
    rng=random.Random(seed)
    out=[]
    for i in range(rng.randint(5,24)):
        steady=i<4
        out.append(dict(request_id=str(i),steady=steady,
            arrival_ms=0 if i<=4 else rng.randint(0,5000),
            prompt_ids=[1]*rng.randint(1,768),output_tokens=rng.randint(12 if steady else 1,64)))
    return out

def compare(cases):
    pairs=[]
    for seed,trace in enumerate(cases):
        opts=dict(d=36,p=45,jitter=.3,seed=seed)
        pairs.append((simulate(trace,'ablation',**opts),simulate(trace,'optimized',**opts)))
    for j,label in enumerate(['delayed','steady','TTFT','makespan']):
        a,b=zip(*[(v[j],w[j]) for v,w in pairs])
        print(label,'medians',round(median(a),1),round(median(b),1),
              'improve/tie/regress',sum(y<x-.001 for x,y in zip(a,b)),
              sum(abs(x-y)<=.001 for x,y in zip(a,b)),sum(y>x+.001 for x,y in zip(a,b)),
              'regress >5%',sum(y>1.05*x+.001 for x,y in zip(a,b)))

if __name__=='__main__':
    print('Synthetic milliseconds only. Delayed max, steady max, TTFT p95, makespan.')
    for mode,cap in [('ablation',0),('optimized',0),('optimized',1),('optimized',2),('optimized',3)]:
        print(mode,cap,[round(x,2) for x in simulate(rows('pressure'),mode,cap=cap)])
    print('Public shape with 30% jitter, 200 seeds')
    compare(rows('pressure') for _ in range(200))
    print('Random pressure, 200 seeds')
    compare(stress(i) for i in range(200))
    print('Independent seeds 1000 to 1999, random pressure, 1000 cases')
    compare(stress(i) for i in range(1000,2000))
