import json
import unittest
from pathlib import Path
from benchmark.prepare_inputs import prepare
from research.v06.practice import replay, metrics, p95
from research.v06.submission import Engine
from tests.test_engine import fake,req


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
        traces = prepare(json.loads(Path('benchmark/fixtures/public-workloads.json').read_text()),Tokenizer())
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
            engine.step([req('big',[1],40)],lambda *_:None)
            events = []
            for tick in range(10):
                arrivals = [req(i,[3],10) for i in range(3)] if not tick else []
                got = []
                engine.step(arrivals,lambda k,t:got.append(k))
                self.assertEqual(got[0],'big')
                if tick>=3:
                    events.append(got[1:])
            if variant=='optimized':
                for start in range(len(events)-2):
                    self.assertEqual(sorted(x[0] for x in events[start:start+3]),[0,1,2])
            else:
                self.assertTrue(all(x==[0] for x in events))

    def test_incumbents(self):
        e=Engine(fake,8,'optimized')
        e.step([req('a',[1],10),req('b',[1],10)],lambda *_:None)
        e.step([req('c',[2],60)],lambda *_:None)
        got=[]
        e.step([],lambda k,t:got.append(k))
        self.assertEqual(got,['a','b','c'])

    def test_burst_unchanged(self):
        from research.simulate import rows
        logs=[]
        for mode in ('optimized','ablation'):
            c=Clock()
            e=Engine(c.forward,8,mode)
            r=replay(e,rows('burst'),False,c.read,c.sleep)
            logs.append(r['commit_ms'])
        self.assertEqual(*logs)

    def test_recovery(self):
        from research.simulate import rows
        c=Clock()
        e=Engine(c.forward,8,'optimized')
        replay(e,rows('pressure'),True,c.read,c.sleep)
        self.assertGreater(e.repaid_chunks,0)
        self.assertEqual(e.blocked_rounds,0)
        self.assertFalse(e.has_work())
