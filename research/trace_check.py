"""Sensitivity to chronological V2 service times. Never used during inference."""
import json
from pathlib import Path
from research.simulate import rows
from research.v06.submission import Engine
from research.v06.practice import replay,metrics

def replay_costs(mode, costs, trace):
    now=0.
    count=0
    def forward(ids, cache, commit):
        nonlocal count,now
        now+=costs[count]
        count+=1
        return 1, True
    def sleep(delay):
        nonlocal now
        now+=delay*1000
    r=replay(Engine(forward,8,mode),trace,True,lambda:now/1000,sleep)
    assert count==len(costs)
    return r

def derive(trace,record,fraction):
    events=iter(sorted((x,k) for k,t in record['commit_ms'].items() for x in t))
    costs=[]
    pending=0
    now=0.
    def forward(ids,cache,commit):
        nonlocal pending
        pending+=1
        return 1, True
    def emit(k,token):
        nonlocal now,pending
        stamp,expected=next(events)
        assert k==expected
        dt=stamp-now
        if pending>1:
            costs.extend([dt*fraction/(pending-1)]*(pending-1))
            dt*=1-fraction
        costs.append(dt)
        now=stamp
        pending=0
    e=Engine(forward,8,'ablation')
    waiting=list(trace)
    while waiting or e.has_work():
        due=[row for row in waiting if record['scheduled_arrival_ms'][row['request_id']]<=now]
        for row in due:
            waiting.remove(row)
        assert due or e.has_work()
        e.step([{k:v for k,v in r.items() if k!='steady'} for r in due],emit)
    assert next(events,None) is None
    return costs

if __name__=='__main__':
    trace=rows('pressure')
    data=json.loads(Path('results/v02/practice_v2.json').read_text())
    for i,r in enumerate(data['workloads']['pressure']['optimized']['trials']):
        for f in [.35,.5,.65]:
            costs=derive(trace,r,f)
            control=replay_costs('ablation',costs,trace)
            assert all(len(v)==len(control['commit_ms'][k]) and
                       all(abs(a-b)<.001 for a,b in zip(v,control['commit_ms'][k]))
                       for k,v in r['commit_ms'].items())
            candidate=replay_costs('optimized',costs,trace)
            m=metrics(candidate,trace,candidate['token_ids'])
            gap=max(y-x for row in trace if not row['steady']
                    for t in [candidate['commit_ms'][row['request_id']]] for x,y in zip(t,t[1:]))
            print('Trial',i+1,'prefill share',f,'delayed max / steady max / TTFT in simulated ms',
                  round(gap,1),round(m['worst_gap_p95_ms'],1),round(m['ttft_p95_ms'],1))
