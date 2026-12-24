import unittest
from collections import Counter
from research.v06.submission import Engine
from research.simulate import stress,rows
from tests.test_engine import fake,req
from tests.test_practice import Clock
from research.v06.practice import replay


class TransferTests(unittest.TestCase):
    def test_equivalence_and_turn_bound(self):
        for seed in range(100):
            batch=stress(seed)
            if seed%2:
                for r in batch:
                    r['output_tokens']=1+seed%64
            def solve(cap):
                e=Engine(fake,8,'optimized')
                e.transfer_limit=cap
                got={x['request_id']:[] for x in batch}
                for step in range(2000):
                    owed={s.key for s in e.decoding if s.owed}
                    counts=Counter()
                    def emit(key,token):
                        got[key].append(token)
                        counts[key]+=1
                    e.step(batch if not step else [],emit)
                    self.assertTrue(owed<=counts.keys())
                    self.assertLessEqual(max(counts.values(),default=0),4)
                    self.assertLessEqual(len(e.decoding)+len(e.prefill),8)
                    self.assertEqual(e.live_tokens,sum(s.offset+max(0,s.generated-1)
                                     for s in [*e.decoding,*e.prefill]))
                    if not e.has_work():
                        break
                self.assertEqual(e.live_tokens,0)
                self.assertFalse(e.has_work())
                return got
            self.assertEqual(solve(0),solve(3))

    def test_public_transfer(self):
        for name in ('burst','pressure'):
            t=rows(name)
            for cap in (0,3):
                c=Clock()
                def forward(*args):
                    c.sleep(.02)
                    return 1,True
                e=Engine(forward,8,'optimized')
                e.transfer_limit=cap
                replay(e,t,name=='pressure',c.read,c.sleep)
                self.assertEqual(bool(e.transfers),bool(cap))
                self.assertEqual(e.live_tokens,0)

    def test_mixed_queue(self):
        e=Engine(fake,3,'optimized')
        e.transfer_limit=3
        e.step([req(i,[1],16) for i in range(3)]+[req(4,[1],32)],lambda *_:None)
        for _ in range(5):
            e.step([],lambda *_:None)
        self.assertEqual(e.transfers,0)
