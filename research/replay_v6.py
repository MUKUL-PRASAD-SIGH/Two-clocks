"""Offline estimates using only chronological duration pools from V5. No model calls."""
import random,json
from pathlib import Path
from statistics import median
from research.v06.practice import replay,metrics
from research.v06.submission import Engine
from research.simulate import rows

def public(name):
    trace=rows(name)
    for req,meta in zip(trace,json.loads(Path('benchmark/fixtures/public-workloads.json').read_text())[name]):
        # Topic stands in for exact shared prefix. GPU compares actual IDs.
        req['prompt_ids']=[meta['topic']]*meta['prompt_tokens']
    return trace

def durations(trace,trial,share=.5):
    events=iter(sorted((t,k) for k,seq in trial['commit_ms'].items() for t in seq))
    served=set()
    now=0.
    silent=0
    pools={True:[],False:[]}
    def f(ids,cache,commit):
        nonlocal silent
        silent+=int(not commit)
        return 1,True
    def emit(k,token):
        nonlocal now,silent
        stamp,key=next(events)
        assert key==k
        dt=stamp-now
        if silent:
            pools[False].extend([dt*share/silent]*silent)
            dt*=1-share
        pools[k in served].append(dt)
        served.add(k)
        now=stamp
        silent=0
    e=Engine(f,8,'optimized')
    e.transfer_limit=3
    pending=list(trace)
    while pending or e.has_work():
        due=sorted([x for x in pending if trial['scheduled_arrival_ms'][x['request_id']]<=now],key=lambda x:trial['scheduled_arrival_ms'][x['request_id']])
        assert e.has_work() or due
        for x in due:pending.remove(x)
        e.step([{k:v for k,v in x.items() if k!='steady'} for x in due],emit)
    assert next(events,None) is None
    return pools

def estimate(trace,mode,seed=0,pools=None,copy_ms=1.,limit=3):
    now=0.
    rng=random.Random(seed)
    def fork(cache,n):
        nonlocal now
        now+=copy_ms
        return True
    if pools:
        it={k:iter(v) for k,v in pools.items()}
    def f(ids,cache,commit,dec=False):
        nonlocal now
        if pools:
            now+=next(it[dec])
        else:
            now+=(20 if dec else 40)*rng.uniform(.7,1.3)
        return 1,True
    def sleep(t):
        nonlocal now
        now+=t*1000
    e=Engine(f,8,'baseline' if mode=='baseline' else 'optimized')
    e.decode=lambda *args:f(*args,True)
    e.transfer_limit=0 if mode=='baseline' else limit
    e.age_aware=mode in ('age','both')
    if mode in ('prefix','both'):
        e.fork=fork
    pressure=any(r['steady'] for r in trace)
    run=replay(e,trace,pressure,lambda:now/1000,sleep)
    assert not e.live_tokens and not e.spare and not e.retained and not e.has_work()
    assert e.retained_peak <= 512
    assert e.computed+e.reused == sum(len(r['prompt_ids']) for r in trace)
    assert all(len(run['token_ids'][r['request_id']])==r['output_tokens'] for r in trace)
    m=metrics(run,trace,run['token_ids'])
    other=[run['commit_ms'][x['request_id']] for x in trace if not x['steady']]
    return [m['ttft_p95_ms'],m.get('worst_gap_p95_ms',0),
            max((b-a for seq in other for a,b in zip(seq,seq[1:])),default=0),
            m['makespan_ms'],e.resident_peak,e.reused,e.transfers],run['commit_ms']

if __name__=='__main__':
    d=json.loads(Path('results/v05/practice_v5.json').read_text())
    print('ms TTFT, steady gap, nonsteady gap, makespan, logical positions, reused tokens, transfers')
    for name,group in d['workloads'].items():
        tr=public(name)
        samples=group['optimized']['trials']
        work=[durations(tr,t) for t in samples]
        for mode in ['v5','prefix','age','both']:
            results=[]
            for w,t in zip(work,samples):
                vals,commits=estimate(tr,mode,pools=w)
                results.append(vals)
                if mode=='v5':
                    assert all(abs(a-b)<1e-3 for k,seq in commits.items() for a,b in zip(seq,t['commit_ms'][k]))
            print(name,mode,*[round(median(v),2) for v in zip(*results)])
