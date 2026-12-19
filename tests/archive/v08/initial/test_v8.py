from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace as Obj
from compare import decide
from submission import make_engine


class V8Tests(TestCase):
    def test_exact_tie_keeps_v6(self):
        self.assertFalse(decide([(1.,1.,1.,1.)]*9))

    def test_one_regression_vetoes_eight_wins(self):
        for col in (1,2,3):
            row=[1.,2.,2.,2.]
            row[col]=.99999999
            self.assertFalse(decide([(1.,2.,2.,2.)]*8+[tuple(row)]))

    def test_tied_memory_allowed(self):
        self.assertTrue(decide([(1.,2.,2.,2.)]*7+[(2.,2.,2.,2.)]*2))

    def test_missing_and_invalid_metrics(self):
        self.assertFalse(decide([(1.,2.,2.,2.)]*8))
        self.assertFalse(decide([(1.,2.,2.,2.)]*8+[(float('nan'),2.,2.,2.)]))

    def test_intermediate_only(self):
        calls=[]
        class Target:
            def model(self,**kw):
                calls.append('body')
                return Obj(past_key_values=1)
            def __call__(self,**kw):
                calls.append('full')
                return Obj(past_key_values=2,logits=Logits())
        class Logits:
            def __getitem__(self,k): return self
            def argmax(self): return self
            def item(self): return 3
        ctx=Obj(target=Target(),device='cpu',max_active=8)
        torch=Obj(inference_mode=lambda:lambda f:f,tensor=lambda *a,**kw:None,long=int)
        with patch.dict('sys.modules',{'torch':torch}):
            for mode in ('optimized','ablation','baseline'):
                calls.clear()
                e=make_engine(ctx,mode)
                seq=[]
                e.step([dict(request_id='test',prompt_ids=[5]*257,output_tokens=2)],lambda k,v:seq.append(v))
                while e.has_work():
                    e.step([],lambda k,v:seq.append(v))
                self.assertEqual(seq,[3,3])
                self.assertEqual(calls,(['body']*2 if mode=='optimized' else ['full']*2)+['full']*2)
                self.assertEqual(e.head_counter[0],2 if mode=='optimized' else 0)
