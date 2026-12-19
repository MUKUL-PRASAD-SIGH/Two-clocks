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
                self.assertEqual(calls,(['body']*2 if mode!='baseline' else ['full']*2)+['full']*2)
                self.assertEqual(e.head_counter[0],2 if mode!='baseline' else 0)


class DuplicateTests(TestCase):
    def run_case(self,rows,limit):
        from test_engine import fake,predict
        from legacy_v10 import Engine
        def scheduler(limit):
            e=Engine(fake,limit,'optimized')
            e.transfer_limit=3
            e.age_aware=True
            e.fork=lambda parent,n:tuple(list(parent[:n]))
            return e
        from collections import Counter
        engine=scheduler(limit)
        engine.separate=True
        engine.backend='piecewise'
        def capture(ids,cache,gen,bank):
            token,seq=fake(ids,cache,True)
            bank.append(seq)
            return token,seq
        engine.capture=capture
        engine.project=predict
        got=[[] for r in rows]
        for step in range(2400):
            counts=Counter()
            def emit(k,t):
                counts[k]+=1
                got[k].append(t)
            engine.step(rows if step==0 else [],emit)
            self.assertLessEqual(max(counts.values(),default=0),8)
            self.assertLessEqual(len(engine.decoding)+len(engine.prefill),limit)
            if not engine.has_work():
                break
        self.assertFalse(engine.has_work() or engine.live_tokens or engine.retained or engine.bank
                         or engine.spare or engine.source or engine.destination)
        self.assertEqual(engine.computed+engine.reused+engine.repeated_prompt,
                         sum(len(r['prompt_ids']) for r in rows))
        self.assertEqual(engine.fast_steps+engine.projected-engine.matches,
                         sum(r['output_tokens']-1 for r in rows))
        for r,seq in zip(rows,got):
            context=tuple(r['prompt_ids'])
            self.assertEqual(len(seq),r['output_tokens'])
            for x in seq:
                self.assertEqual(x,predict(context))
                context+=(x,)
        return engine

    def test_exact_after_completion(self):
        from test_engine import req
        for n in (1,127,128,129,512,768):
            e=self.run_case([req(i,[7]*n,12) for i in range(2)],1)
            self.assertEqual((e.matches,e.projected),(1,12))

    def test_partial_or_early_match(self):
        from test_engine import req
        for prompt,budget,capacity in [([2]*128+[3],12,1),([2]*129,11,1),([2]*129,12,8)]:
            e=self.run_case([req(0,[2]*129,12),req(1,prompt,budget)],capacity)
            self.assertEqual(e.matches,0)

    def test_random_repeats(self):
        from test_engine import req
        import random
        for seed in range(60):
            r=random.Random(81000+seed)
            prompts=[[r.randrange(4)]*r.choice([1,128,129,512,768]) for _ in range(4)]
            rows=[req(i,r.choice(prompts),r.choice([1,8,24,64])) for i in range(18)]
            self.run_case(rows,r.choice([1,2,4,8]))
