"""Reproducible synthetic load tests. No GPU or real model measurements."""
import random
from statistics import median
from research.replay_v6 import estimate


def case(seed):
    r = random.Random(seed)
    pressure, equal = bool(seed % 2), bool(seed % 4 < 2)
    count = r.randint(5 if pressure else 1, 24)
    common_budget = r.randint(12 if pressure else 1,64)
    out=[]
    for i in range(count):
        steady = pressure and i<4
        n = r.randint(1,768)
        topic = i+50 if seed%3==0 else r.randrange(4)
        ids = [topic]*n
        if seed%3==2:
            start = min(n,r.choice([1,127,128,255,256,384,512,640]))
            ids[start:] = [i+100]*(n-start)
        release = 0 if i==0 or (pressure and i<=4) or seed%5==0 else r.randint(0,5000)
        budget = common_budget if equal else r.randint(12 if steady else 1,64)
        out.append(dict(request_id=str(i), steady=steady, arrival_ms=release,
                        prompt_ids=ids, output_tokens=budget))
    return out


def run(n=10000):
    print('Synthetic only, independent 30% service jitter, 20 ms decode, 40 ms prompt call, 1 ms per fork.')
    print('Each row gives V5 and V6 medians, then faster/lower, unchanged, slower/higher and >5% worse.')
    groups=[[] for _ in range(4)]
    for seed in range(134000,134000+n):
        trace=case(seed)
        a,b=[estimate(trace,mode,seed)[0] for mode in ('v5','both')]
        groups[seed%4].append((a,b))
    for group,items in enumerate(groups):
        if not items:
            continue
        print(('Pressure' if group%2 else 'Burst'),('equal' if group<2 else 'mixed'),
              len(items),'traces, prefix reuse in',sum(v[5]>0 for u,v in items))
        for i,label in enumerate(['TTFT','steady gap','other gap','makespan','peak positions']):
            if i==1 and group%2==0:
                continue
            a,b=zip(*[(u[i],v[i]) for u,v in items])
            print(label,round(median(a),2),round(median(b),2),
                  sum(y<x-.001 for x,y in zip(a,b)),sum(abs(x-y)<=.001 for x,y in zip(a,b)),
                  sum(y>x+.001 for x,y in zip(a,b)),sum(y>1.05*x+.001 for x,y in zip(a,b)))
    print(n,'paired scheduler checks complete')


if __name__=='__main__':
    run()
