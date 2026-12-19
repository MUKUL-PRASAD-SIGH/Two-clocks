from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace as Obj
from random import Random
from compare import archives, strict
from study_v9 import measure,public
from submission import PiecewiseDecode
from test_engine import req
import test_v11


class CandidateTest(TestCase):
    def test_strict_winner(self):
        self.assertEqual(strict([1.,1.1,1.2]),'WIN')
        self.assertEqual(strict([1.,1.,1.01]),'TIE')
        self.assertEqual(strict([1.,.999999999,1.1]),'MISS')
        for row in [[1.],[1.,float('nan')],[0.,1.],[1.,float('inf')]]:
            with self.assertRaises(ValueError):
                strict(row)

    def test_previous_limits(self):
        d=archives()
        self.assertEqual(len(d),17)
        self.assertEqual(round(min(x['pressure']['ttft_p95_ms'] for x in d.values()),2),6488.09)
        self.assertEqual(round(min(x['pressure']['peak_allocated_mib'] for x in d.values()),2),3051.13)

    def test_candidates_on_random_overflow(self):
        for seed in range(36):
            r=Random(seed)
            jobs=[req(i,[i%3]*r.choice([1,127,128,129,256,767,768]),
                      r.choice([1,4,12,16,48,64])) for i in range(21)]
            test_v11.FinalTests.exercise(self,jobs,r.randint(1,8),r.randint(1,13),'V12')

    def test_duplicate_delivery(self):
        for n in (1,128,129,768):
            for budget in (1,2,64):
                e,_=test_v11.FinalTests.exercise(self,[req(k,[3]*n,budget) for k in range(2)],mode='V12')
                self.assertEqual(e.shared_commits,budget)
                self.assertEqual(e.matches,1)

    def test_rename_requests(self):
        for w in ('burst','pressure'):
            rows=public(w)
            first=measure(rows,101,'V12')
            for i,r in enumerate(rows):
                r['request_id']=str(92-i)
            self.assertEqual(first,measure(rows,101,'V12'))

    def test_time_sensitivity(self):
        for factor in (.4,.65,1,1.5):
            m=measure(public('pressure'),761,'V12',.21,factor,stall=30)
            self.assertEqual(m['tokens'],320)
            self.assertGreater(m['catchups'],0)

    def test_block_control_and_ownership(self):
        calls=[]
        class Buf:
            device='fake'
            def copy_(self,x):return self
            def clone(self):return Buf()
            def view(self,*shape):return self
            def reshape_as(self,x):return self
            def tril_(self,diagonal):
                calls.append(('triangle',diagonal))
                return self
        class Cache:
            def __init__(self,config): self.n=0
            def get_seq_length(self):return self.n
            def update(self,k,v,i):
                if not self.n:
                    assert k is not scratch and v is not scratch
                calls.append(('cache',i))
                if i==1:self.n+=128
                return k,v
        scratch=Buf()
        g=PiecewiseDecode.__new__(PiecewiseDecode)
        g.width=128
        g.token,g.attn,g.pos=Buf(),Buf(),Buf()
        g.layers=[Obj(self_attn=Obj(scaling=1))]*2
        g.target=Obj(config=None)
        def attend(*args,**kw):
            calls.append(('attention',kw['is_causal']))
            return Buf(),None
        g.attend=attend
        graph=Obj(replay=lambda:None)
        g.segments=[(graph,(scratch,)*3)]*2+[(graph,17)]
        torch=Obj(as_tensor=lambda *a,**k:Buf(),arange=lambda *a,**k:Buf(),
                  ones=lambda *a,**k:Buf(),long=int,bool=bool)
        with patch.dict('sys.modules',{'torch':torch,'transformers.cache_utils':Obj(DynamicCache=Cache)}):
            with self.assertRaises(ValueError):
                g.block([1],None,True)
            y,cache=g.block([1]*128,None,False)
            self.assertIsNone(y)
            self.assertEqual(calls,[('cache',0),('attention',True),('cache',1)])
            calls.clear()
            y,again=g.block([2]*128,cache,True)
            self.assertIs(cache,again)
            self.assertEqual((y,cache.n),(17,256))
            self.assertEqual(calls,[('triangle',128),('cache',0),('attention',False),
                                    ('cache',1),('attention',False)])
