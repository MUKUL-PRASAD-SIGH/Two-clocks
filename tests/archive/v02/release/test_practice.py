import json
import unittest
from pathlib import Path
from benchmark.prepare_inputs import prepare
from practice import replay, metrics, p95
from submission import Engine
from test_engine import fake,req


class Clock:
    now = 0.
    def sleep(self,seconds):
        self.now += seconds
    def read(self):
        return self.now
    def forward(self,*args):
        self.sleep(.001)
        return fake(*args)


class PracticeTests(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(p95(range(1,21)),19)
        self.assertEqual(p95([2,1,4,3]),4)

    def test_fifo(self):
        for mode, expected in [('optimized',['a','b']),('baseline',['a']),('ablation',['a','b'])]:
            e = Engine(fake,8,mode)
            got = []
            e.step([req(k,[2],2) for k in 'abc'],lambda k,t:got.append(k))
            self.assertEqual(got,expected)
            got.clear()
            e.step([],lambda k,t:got.append(k))
            self.assertEqual(got,expected+(['c'] if mode!='baseline' else ['b']))

    def test_public_replays(self):
        class Tokenizer:
            def encode(self,s,**kwargs):
                return list(s.encode())
        traces = prepare(json.loads(Path('public-workloads.json').read_text()),Tokenizer())
        for name,rows in traces.items():
            ref = None
            for mode in ('baseline','ablation','optimized'):
                c = Clock()
                e = Engine(c.forward,8,mode)
                run = replay(e,rows,name=='pressure',c.read,c.sleep)
                ref = ref or run['token_ids']
                m = metrics(run,rows,ref)
                self.assertEqual(m['exact_fraction'],1)
                times = run['commit_ms']
                trigger = min((times[r['request_id']][3] for r in rows if r['steady']),default=0)
                for r in rows:
                    k = r['request_id']
                    scheduled = r['arrival_ms']+(0 if r['steady'] else trigger)
                    self.assertEqual(run['scheduled_arrival_ms'][k],scheduled)
                    self.assertGreaterEqual(times[k][0],scheduled)
                    self.assertEqual(len(times[k]),r['output_tokens'])
                if name=='pressure':
                    self.assertAlmostEqual(m['worst_gap_p95_ms'],max(
                        b-a for r in rows if r['steady'] for ts in [times[r['request_id']]]
                        for a,b in zip(ts,ts[1:])))

    def test_pacing(self):
        for variant in ('optimized','ablation'):
            engine = Engine(fake,8,variant)
            arrivals = [req(str(i),[3],n) for i,n in enumerate([12,4,4])]
            events = []
            for tick in range(4):
                events.append([])
                engine.step(arrivals if tick==0 else [],lambda k,t:events[-1].append(k))
            self.assertEqual(events[-1],['0','1'] if variant=='optimized' else ['0','1','2'])
            self.assertEqual(engine.deferred_decodes,2 if variant=='optimized' else 0)
