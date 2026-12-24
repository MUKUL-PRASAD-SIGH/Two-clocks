"""CPU coverage for routing, receipts and paired schedule equivalence."""
import unittest
import random
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from research.v06.submission import Engine, make_engine
from research.simulate import rows
from research.sensitivity_v4 import reconstruct,project
from tests.test_engine import fake,req
from tests.test_practice import Clock
from research.v06.practice import replay


class V4Tests(unittest.TestCase):
    def test_singleton_tail_never_routes_to_decode(self):
        for length in [1,127,128,129,257,768]:
            engine=Engine(fake,8,'optimized')
            calls=[]
            def decode(ids,cache,commit):
                calls.append(len(cache))
                return fake(ids,cache,commit)
            engine.decode=decode
            engine.backend='piecewise'
            engine.step([req(0,[17]*length,5)],lambda *_:None)
            while engine.has_work():
                engine.step([],lambda *_:None)
            self.assertEqual(calls,list(range(length,length+4)))
            self.assertEqual(engine.fast_steps,4)

    def test_factory_token_equivalence(self):
        # Keep fake imports within this test. No GPU claim follows from it.
        mock=SimpleNamespace()
        mock.inference_mode=lambda: (lambda f:f)
        with patch.dict('sys.modules',{'torch':mock}):
            ctx=SimpleNamespace(device='cpu',max_active=8,target=None)
            for name in ['pressure','burst']:
                logs=[]
                for mode in ['optimized','ablation']:
                    e=make_engine(ctx,mode)
                    c=Clock()
                    e.decode=e.forward=c.forward
                    logs.append(replay(e,rows(name),name=='pressure',c.read,c.sleep))
                self.assertEqual(logs[0]['token_ids'],logs[1]['token_ids'])

    def test_random_interleaved(self):
        for seed in range(40):
            rng=random.Random(seed)
            batch=[req(i,[rng.randrange(9)]*rng.randint(1,768),rng.randint(1,64))
                   for i in range(24)]
            e=Engine(fake,8,'optimized')
            e.backend='piecewise'
            got=[[] for r in batch]
            def collect(k,t):
                got[k].append(t)
            for j in range(3000):
                e.step(batch[j:j+1],collect)
                if not e.has_work() and j>=len(batch):
                    break
            self.assertFalse(e.has_work())
            self.assertEqual(e.fast_steps,sum(r['output_tokens']-1 for r in batch))
            for r,out in zip(batch,got):
                self.assertEqual(len(out),r['output_tokens'])
                seq=tuple(r['prompt_ids'])
                for token in out:
                    expected,_=fake(seq,None,True)
                    self.assertEqual(token,expected)
                    seq+=(token,)

    def test_archived_timing_identity(self):
        data=json.loads(Path('results/v03/practice_v3.json').read_text())
        for name,group in data['workloads'].items():
            trace=rows(name)
            for t in group['optimized']['trials']:
                work=reconstruct(trace,t,.5)
                self.assertEqual(sum(x for x,_ in work),sum(r['output_tokens']-1 for r in trace))
                commits=project(trace,work,1)[1]
                for k,v in t['commit_ms'].items():
                    self.assertEqual(len(v),len(commits[k]))
                    for a,b in zip(v,commits[k]):
                        self.assertAlmostEqual(a,b,places=5)
