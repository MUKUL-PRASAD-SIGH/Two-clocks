"""Public-shape sweep of timing assumptions. All estimates use V5 interval pools."""
from itertools import product
import json
from pathlib import Path
from statistics import median
from research.replay_v6 import durations, estimate, public


def main():
    results=json.loads(Path('results/v05/practice_v5.json').read_text())
    print('Assumptions: silent share 0.35, 0.50, 0.65 / copy 0.25, 1, 4, 10 ms / service multiplier 0.90, 1, 1.10')
    for name,group in results['workloads'].items():
        trace=public(name)
        trials=group['optimized']['trials']
        pairs=[]
        for share,cost,scale in product((.35,.5,.65),(.25,1.,4.,10.),(.90,1.,1.10)):
            pools=[{k:[x*scale for x in v] for k,v in durations(trace,t,share).items()} for t in trials]
            pairs.append([[median(x) for x in zip(*[estimate(trace,mode,pools=p,copy_ms=cost)[0]
                                                     for p in pools])] for mode in ('v5','both')])
        print(name,len(pairs),'paired scenarios. V6 minus V5 minimum / median / maximum and strict improvements')
        for i,key in enumerate(['TTFT','steady gap','other gap','makespan','peak positions','reused']):
            if i==1 and name=='burst':
                continue
            d=[y[i]-x[i] for x,y in pairs]
            print(key,round(min(d),2),round(median(d),2),round(max(d),2),sum(v<-.001 for v in d))


if __name__=='__main__':
    main()
