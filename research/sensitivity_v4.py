"""Offline V3 receipt analysis. No speedup is measured here."""
import json
from statistics import median
from pathlib import Path
from research.simulate import rows
from research.v06.submission import Engine
from research.v06.practice import metrics, replay


def reconstruct(trace, record, share):
    # A commit after silent prefill includes work that cannot be isolated.
    timeline=iter(sorted((t,k) for k,seq in record['commit_ms'].items() for t in seq))
    now=0.
    work=[]
    silent=0
    def forward(ids,cache,commit):
        nonlocal silent
        if not commit:
            silent+=1
        return 1,True
    def emit(key,token):
        nonlocal now,silent
        stamp,expected=next(timeline)
        assert expected==key
        delta=stamp-now
        if silent:
            work.extend([(False,delta*share/silent)]*silent)
            delta*=1-share
        work.append((key in started,delta))
        started.add(key)
        now=stamp
        silent=0
    started=set()
    pending=list(trace)
    scheduler=Engine(forward,8,'optimized')
    schedule=record['scheduled_arrival_ms']
    while pending or scheduler.has_work():
        due=sorted([r for r in pending if schedule[r['request_id']]<=now],key=lambda r:schedule[r['request_id']])
        assert due or scheduler.has_work()
        for row in due:
            pending.remove(row)
        scheduler.step([{k:v for k,v in r.items() if k!='steady'} for r in due],emit)
    assert next(timeline,None) is None
    return work


def project(trace,work,ratio):
    # Preserve chronology within each class, allow different arrival boundaries.
    series={key:iter([dt for dec,dt in work if dec==key]) for key in [False,True]}
    now=0.
    def forward(ids,cache,commit):
        nonlocal now
        decode=cache is not None and len(ids)==1
        now+=next(series[decode])*(ratio if decode else 1.)
        return 1,True
    def sleep(dt):
        nonlocal now
        now+=dt*1000
    pressure=any(x['steady'] for x in trace)
    assert all(len(x['prompt_ids'])%128==0 for x in trace)
    r=replay(Engine(forward,8,'optimized'),trace,pressure,lambda:now/1000,sleep)
    assert all(next(times,None) is None for times in series.values())
    m=metrics(r,trace,r['token_ids'])
    values=[m['ttft_p95_ms'],m['makespan_ms']]
    if pressure:
        delayed=[r['commit_ms'][x['request_id']] for x in trace if not x['steady']]
        values.extend([m['worst_gap_p95_ms'],max(y-x for t in delayed for x,y in zip(t,t[1:]))])
    return values,r['commit_ms']


if __name__=='__main__':
    data=json.loads(Path('results/v03/practice_v3.json').read_text())
    for name,group in data['workloads'].items():
        trace=rows(name)
        trials=group['optimized']['trials']
        print(name,'assumed prefill share, decode multiplier, TTFT, makespan, [steady, delayed] in ms')
        for share in [.35,.50,.65]:
            costs=[reconstruct(trace,r,share) for r in trials]
            for c,t in zip(costs,trials):
                times=project(trace,c,1)[1]
                assert all(len(times[k])==len(v) and all(abs(x-y)<.001 for x,y in zip(times[k],v))
                           for k,v in t['commit_ms'].items())
            for ratio in [1,.8,.6,.5,.4]:
                results=[project(trace,c,ratio)[0] for c in costs]
                print(share,ratio,*[round(median(vals),1) for vals in zip(*results)])
