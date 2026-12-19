"""CPU contract tests. The real tensor and logit checks run only on the T4."""
import random
import unittest
from collections import Counter
from types import SimpleNamespace as Obj
from unittest.mock import patch

from practice import build
from submission import Engine, fork_prefix
from test_engine import req, fake, predict


def scheduler(limit=8):
    e=Engine(fake,limit,'optimized')
    e.transfer_limit=3
    e.age_aware=True
    e.fork=lambda parent,n:tuple(list(parent[:n]))
    return e


class V6Tests(unittest.TestCase):
    def exercise(self, batch, limit=8, arrivals=1):
        e=scheduler(limit)
        got={x['request_id']:[] for x in batch}
        def emit(k,t):
            self.assertIs(type(t),int)
            got[k].append(t)
            counts[k]+=1
        for i in range(2200):
            counts=Counter()
            e.step(batch[i*arrivals:(i+1)*arrivals],emit)
            self.assertLessEqual(max(counts.values(),default=0),6)
            self.assertLessEqual(len(e.decoding)+len(e.prefill),limit)
            self.assertEqual(e.live_tokens,sum(s.offset+max(0,s.generated-1)
                                              for s in (*e.decoding,*e.prefill)))
            self.assertEqual(e.retained,sum(n for n,c in e.spare.values()))
            self.assertLessEqual(e.retained,512)
            for dest,(n,cache) in e.spare.items():
                self.assertIn(dest,(*e.prefill,*e.waiting))
                self.assertEqual(cache,dest.prompt[:n])
            if (i+1)*arrivals>=len(batch) and not e.has_work():
                break
        self.assertFalse(e.has_work())
        self.assertFalse(e.live_tokens or e.spare or e.retained)
        self.assertEqual(e.computed+e.reused,sum(len(r['prompt_ids']) for r in batch))
        for r in batch:
            seq=tuple(r['prompt_ids'])
            out=got[r['request_id']]
            self.assertEqual(len(out),r['output_tokens'])
            for t in out:
                self.assertEqual(t,predict(seq))
                seq+=(t,)
        return e

    def test_alignment_and_mismatch(self):
        source=(1,)*768
        for size in [1,127,128,129,255,256,257,511,512,767,768]:
            self.assertEqual(Engine.match(source,source[:size]),128*((size-1)//128))
        for j in [0,1,127,128,129,255,256,383,511,639,640,767]:
            dest=source[:j]+(2,)+source[j+1:]
            self.assertEqual(Engine.match(source,dest),min(640,128*(j//128)))
        self.assertEqual(Engine.match(source[:255],source),128)

    def test_live_fork_only_copies_prompt(self):
        batch=[req('a',[4]*255,24),req('b',[4]*256+[7],5)]
        e=self.exercise(batch,arrivals=1)
        self.assertEqual((e.reused,e.hits,e.grants),(128,1,0))

    def test_saturated_cache_and_fresh_engine(self):
        batch=[req(i,[i%2]*768,1) for i in range(6)]
        e=self.exercise(batch,limit=1,arrivals=6)
        self.assertGreater(e.grants,0)
        self.assertEqual(e.retained_peak,512)
        self.assertEqual(self.exercise(batch[:1]).hits,0)

    def test_late_request_cannot_access_finished_prefix(self):
        e=scheduler()
        for i in range(2):
            e.step([req(i,[2]*256,1)],lambda *_:None)
            while e.has_work():
                e.step([],lambda *_:None)
        self.assertEqual(e.reused,0)

    def test_random_sequences_match_single_request_oracle(self):
        for seed in range(64):
            r=random.Random(6453+seed)
            lengths=(1,127,128,129,256,257,384,512,639,640,641,767,768)
            batch=[]
            budget=r.randint(1,64)
            for i in range(1+seed%24):
                n=r.choice(lengths)
                ids=[r.randrange(3)]*n
                if i%3==0:
                    ids[r.randrange(n)]+=5
                batch.append(req(i,ids,budget if seed%2 else r.randint(1,64)))
            self.exercise(batch,arrivals=r.choice((1,3,6,24)))

    def test_equal_budget_age_priority(self):
        batch=[req(i,[i]*128,24) for i in range(18)]
        e=self.exercise(batch,arrivals=9)
        self.assertGreater(e.oldest_turns,0)
        self.assertGreater(e.finish_turns,0)

    def test_aged_short_requests(self):
        batch=[req(i,[i]*128,48 if i<4 else 16) for i in range(12)]
        e=self.exercise(batch,arrivals=4)
        self.assertGreater(e.bonus_turns,0)

    def test_factory_controls(self):
        ctx=Obj(target=Obj(model=object(),config=Obj()),device='cuda',max_active=8)
        with patch.dict('sys.modules',{'torch':Obj()}):
            # A decorator and a context manager in one mock.
            from contextlib import contextmanager
            @contextmanager
            def inference():
                yield
            import torch
            torch.inference_mode=inference
            with patch('submission.pinned_store'),patch('submission.PiecewiseDecode'), patch('legacy_v10.PiecewiseDecode'):
                from submission import CANDIDATE
                for mode in ('optimized','ablation','unpaired','v8','v9','v10c','baseline'):
                    e=build(ctx,mode)
                    self.assertEqual(e.fork is not None,mode!='baseline')
                    self.assertEqual(e.separate,mode!='baseline')
                    self.assertEqual(getattr(e,'capture',None) is not None,mode in ('v8','v9','v10c'))
                    self.assertEqual(e.omit[0],mode!='baseline')
                    self.assertEqual(e.isolate,mode not in ('baseline','v8'))
                    self.assertEqual(e.age_aware,mode!='baseline')
                    self.assertEqual(e.backend=='piecewise',mode!='baseline')
                    self.assertEqual(e.transfer_limit,0 if mode=='baseline' else 3)

    def test_layer_copy_is_independent(self):
        class Tensor:
            def __init__(self,values):
                self.data=list(values)
            def __getitem__(self,key):
                return Tensor(self.data[key[-2]])
            def clone(self,memory_format):
                return Tensor(self.data)
        class Cache:
            def __init__(self,config):
                self.layers=[]
            def update(self,k,v,i):
                assert len(self.layers)==i
                self.layers.append(Obj(keys=k,values=v))
            def get_seq_length(self):
                return len(self.layers[0].keys.data)
        src=Cache(None)
        for i in range(3):
            src.update(Tensor(range(300)),Tensor(range(300,600)),i)
        with patch.dict('sys.modules',{'torch':Obj(contiguous_format=0),
                        'transformers.cache_utils':Obj(DynamicCache=Cache)}):
            child=fork_prefix(src,256,None)
            for bad in [0,1,127,257,384]:
                with self.assertRaises(ValueError):
                    fork_prefix(src,bad,None)
        self.assertEqual(len(child.layers),3)
        for x,y in zip(src.layers,child.layers):
            self.assertEqual(y.keys.data,x.keys.data[:256])
            self.assertEqual(y.values.data,x.values.data[:256])
            y.keys.data[0]=-99
            self.assertEqual(x.keys.data[0],0)
