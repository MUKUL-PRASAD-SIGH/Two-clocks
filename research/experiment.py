from research.sensitivity_v4 import *

class Trial(Engine):
    def __init__(self,*args):
        super().__init__(*args)
        self.peak=0
        self.total=0
    def _advance(self,s,ids,commit,emit):
        self.total+=len(ids)
        self.peak=max(self.peak,self.total)
        super()._advance(s,ids,commit,emit)
        if not s.remaining:
            self.total-=s.offset+s.generated-1

def run(trace,work,extra):
    series={key:iter([dt for dec,dt in work if dec==key]) for key in [False,True]}
    now=0.
    def forward(ids,cache,commit):
        nonlocal now
        now+=next(series[cache is not None and len(ids)==1])
        return 1,True
    def sleep(dt):
        nonlocal now
        now+=dt*1000
    pressure=any(x['steady'] for x in trace)
    e=Trial(forward,8,'optimized')
    e.transfer_limit=extra
    r=replay(e,trace,pressure,lambda:now/1000,sleep)
    assert all(next(times,None) is None for times in series.values())
    assert e.total==0
    m=metrics(r,trace,r['token_ids'])
    delayed=[r['commit_ms'][x['request_id']] for x in trace if not x['steady']]
    return [m['ttft_p95_ms'],e.peak,m.get('worst_gap_p95_ms',0),max(y-x for t in delayed for x,y in zip(t,t[1:]))]
if __name__=='__main__':
    data=json.loads(Path('results/v04/practice_v4.json').read_text())
    for name,group in data['workloads'].items():
        trace=rows(name)
        costs=[reconstruct(trace,r,.5) for r in group['optimized']['trials']]
        for extra in [0,1,2,3]:
            print(name,extra,[round(median(vals),2) for vals in zip(*(run(trace,w,extra) for w in costs))])
    from research.simulate import stress
    import random
    print('Columns: TTFT, peak KV positions, steady gap, other gap (synthetic ms)')
    def run_seed(trace,seed,limit,pressure):
        rng=random.Random(seed)
        now=0.
        def sleep(t):
            nonlocal now
            now+=t
        def forward(ids,cache,commit):
            sleep((.020 if cache and len(ids)==1 else .040)*rng.uniform(.7,1.3))
            return 1,True
        e=Trial(forward,8,'optimized')
        e.transfer_limit=limit
        r=replay(e,trace,pressure,lambda:now,sleep)
        assert e.peak==e.peak_tokens and e.live_tokens==0
        m=metrics(r,trace,r['token_ids'])
        other=[r['commit_ms'][x['request_id']] for x in trace if not x['steady']]
        return m['ttft_p95_ms'],e.peak,m.get('worst_gap_p95_ms',0),max((y-x for t in other for x,y in zip(t,t[1:])),default=0)
    for pressure in [False,True]:
        pairs=[]
        for seed in range(500):
            t=stress(2000+seed)
            if not pressure:
                for x in t:
                    x['steady']=False
                    x['arrival_ms']*=.1
                    x['output_tokens']=8+seed%50
            pairs.append([run_seed(t,seed,cap,pressure) for cap in [0,3]])
        print('Pressure' if pressure else 'Equal-budget bursts')
        for i in range(4):
            a,b=zip(*[(v[i],w[i]) for v,w in pairs])
            print(i,round(median(a),2),round(median(b),2),'improved',sum(x>y+.001 for x,y in zip(a,b)),'worse',sum(x<y-.001 for x,y in zip(a,b)))
