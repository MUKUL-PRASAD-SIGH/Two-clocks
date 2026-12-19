from unittest import TestCase
from study_v9 import measure,public,duplicates,mixed,case
from proof_v9 import verify
from submission import Engine

class V9Tests(TestCase):
    def test_exchange(self):
        rows=public('pressure')
        x=measure(rows,0,'v9')
        self.assertTrue(min(x['swaps'],x['catchups'],x['releases'])>0)
        self.assertEqual(x['hits'],0)
        self.assertLess(x['positions'],measure(rows,0,'no_release')['positions'])
        self.assertEqual(x,measure(rows,0,'kv'))

    def test_burst_invariance(self):
        for i in range(4):
            rows=public('burst')
            self.assertEqual(measure(rows,i,'v8'),measure(rows,i,'v9'))

    def test_guard(self):
        rows=public('pressure')[:8]
        self.assertEqual(measure(rows,100,'v8'),measure(rows,100,'v9'))
        self.assertGreater(measure(rows,100,'unrestricted')['swaps'],0)

    def test_formula(self):
        self.assertEqual(verify(),131485)

    def test_opaque_ids(self):
        rows=public('pressure')
        a=measure(rows,19,'v9')
        for i,row in enumerate(rows):
            row['request_id']=str(12-i)
        self.assertEqual(a,measure(rows,19,'v9'))

    def test_differential(self):
        for i in range(12):
            for rows in (duplicates(i,[0,5,10,25,50][i%5]),mixed(i),case(i)):
                for mode in ('kv','v9'):
                    self.assertEqual(measure(rows,i,mode)['tokens'],sum(x['output_tokens'] for x in rows))

    def test_eager_reference(self):
        from preflight import isolated
        from study_v9 import oracle
        from types import SimpleNamespace as Obj
        from unittest.mock import patch
        from contextlib import nullcontext
        class Scores:
            def __init__(self,x):self.x=x
            def __getitem__(self,key):return self
            def argmax(self):return self
            def item(self):return self.x
        def model(input_ids,past_key_values,**kw):
            seq=(past_key_values or [])+input_ids[0]
            self.assertTrue(1<=len(input_ids[0])<=128)
            return Obj(logits=Scores(sum((i+1)*x for i,x in enumerate(seq))%4093),past_key_values=seq)
        rows=[dict(request_id=str(i),prompt_ids=list(range(n)),output_tokens=o)
              for i,(n,o) in enumerate([(1,1),(128,3),(129,9),(768,64)])]
        with patch.dict('sys.modules',{'torch':Obj(tensor=lambda x,**kw:x,long=int,inference_mode=nullcontext)}):
            self.assertEqual(isolated(Obj(target=model,device='cpu'),rows),oracle(rows))
