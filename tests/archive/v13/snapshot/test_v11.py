from collections import Counter
from unittest import TestCase
from unittest.mock import patch
from random import Random
import json
from pathlib import Path
from types import SimpleNamespace
from submission import Engine, configure, Stream
from test_engine import req, fake, predict
from practice import replay
from study_v9 import case, measure, public, mixed, duplicates
from validation import profile, extra_inputs


class FinalTests(TestCase):
    def exercise(self, jobs, width=8, chunks=24, mode='V11'):
        log=[]
        def service(*args):
            log.append('call')
            return fake(*args)
        engine=configure(Engine(service,width,'optimized'),mode)
        engine.age_aware=engine.separate=True
        engine.transfer_limit=3
        engine.fork=lambda c,n:c[:n]
        engine.timer=lambda:len(log)*.02
        got={j['request_id']:[] for j in jobs}
        for i in range(3000):
            counts=Counter()
            def emit(k,t):
                self.assertIs(type(t),int)
                counts[k]+=1
                got[k].append(t)
                log.append(k)
            engine.step(jobs[i*chunks:(i+1)*chunks],emit)
            self.assertLessEqual(max(counts.values(),default=0),8)
            self.assertLessEqual(engine.occupancy(),width)
            self.assertEqual(engine.paired_active,sum(x.follower is not None for x in
                             (*engine.decoding,*engine.prefill)))
            if (i+1)*chunks>=len(jobs) and not engine.has_work():
                break
        self.assertFalse(engine.has_work() or engine.spare or engine.live_tokens or engine.paired_active)
        self.assertEqual(engine.computed+engine.repeated_prompt+engine.reused,sum(len(r['prompt_ids']) for r in jobs))
        for r in jobs:
            y=got[r['request_id']]
            seq=r['prompt_ids'][:]
            self.assertEqual(len(y),r['output_tokens'])
            for value in y:
                self.assertEqual(value,predict(seq))
                seq.append(value)
        return engine,log

    def test_immediate_callbacks(self):
        jobs=[req(k,[8]*128,5) for k in ['x','y']]
        e,log=self.exercise(jobs)
        self.assertEqual(log,['call','x','y']*5)
        self.assertEqual(e.shared_commits,5)
        self.assertEqual(e.peak_active,2)
        self.assertFalse(hasattr(e,'bank'))
        self.assertFalse(self.exercise(jobs,mode='unpaired')[0].matches)

    def test_no_late_attach_or_near_match(self):
        a=req('x',[1]*129,8)
        for b in [req('y',[1]*128+[2],8),req('y',[1]*129,7)]:
            self.assertFalse(self.exercise([a,b])[0].matches)
        self.assertFalse(self.exercise([a,dict(a,request_id='z')],chunks=1)[0].matches)

    def test_queue_limits(self):
        for limit in (1,2,3,8):
            for n in (1,127,128,129,767,768):
                self.exercise([req(str(i),[8]*n,3) for i in range(24)],limit)
    def test_budget_sweep(self):
        for n in range(1,65):
            self.exercise([req(k,[n]*((n*17)%768+1),n) for k in ['a','b']])
    def test_prompt_sweep(self):
        for n in range(1,769):
            self.exercise([req(i,[n]*n,1) for i in (1,2)])
    def test_boundaries_with_divergence(self):
        for seed in range(28):
            rng=Random(202611+seed)
            jobs=[req(i,[i%3]*rng.choice([1,128,129,768]),rng.choice([1,7,12,16,48,64])) for i in range(24)]
            self.exercise(jobs,rng.randint(1,8),rng.randint(1,12))
    def test_no_label_dependency(self):
        for name in ('burst','pressure'):
            jobs=public(name)
            v=measure(jobs,101,'V11')
            for i,j in enumerate(jobs):
                j['request_id']=str(1001-i)
            self.assertEqual(measure(jobs,101,'V11'),v)
    def test_synthetic_controls(self):
        r=public('pressure')
        for mode in ('ablation','V11','unpaired'):
            for workload in (r,public('burst'),mixed(7),case(1),duplicates(8,50)):
                self.assertEqual(measure(workload,12,mode)['tokens'],sum(x['output_tokens'] for x in workload))
        self.assertEqual(measure(r,12,'V11'),measure(r,12,'unpaired'))
        self.assertEqual(measure(r,12,'V10C'),measure(r,12,'ablation'))
    def test_profile_boundaries(self):
        class Event:
            def __init__(self,**kwargs): pass
            def record(self):pass
            def elapsed_time(self,other):return 1.
        def factory(ctx,mode):
            e=configure(Engine(fake,8,'optimized'),'V11')
            e.fork=lambda c,n:c[:n]
            return e
        torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event,synchronize=lambda:None))
        jobs=extra_inputs()['mini_pressure']
        expected=replay(Engine(fake,8,'baseline'),jobs,True)['token_ids']
        with patch.dict('sys.modules',{'torch':torch}),patch('validation.build',factory):
            p=profile(None,jobs,expected,'optimized')
        self.assertEqual(len(p['marks']),sum(map(len,expected.values())))
        self.assertIn('silent',[op['op'] for op in p['ops']])
    def test_role_isolation(self):
        s=Path('submission.py').read_text()
        for word in ('steady','practice.json','public-workloads','legacy_v10','torch.load','requests.get','feature_step'):
            self.assertNotIn(word,s)

    def test_gpu_study_writer_on_cpu_standins(self):
        import study_gpu as gpu
        import tempfile,io
        from contextlib import redirect_stdout
        from test_practice import Clock
        timer=Clock()
        def factory(ctx,mode):
            def step(*args):
                timer.sleep(.02)
                return fake(*args)
            e=configure(Engine(step,8,'optimized'),'V13' if mode=='optimized' else 'V12' if mode=='v12' else mode)
            e.timer=timer.read
            return e
        def driver(e,rows,p=False):
            return replay(e,rows,p,timer.read,lambda dt:timer.sleep(max(dt,1e-9)))
        def oracle(ctx,rows):
            return driver(Engine(fake,8,'baseline'),rows,any(r['steady'] for r in rows))['token_ids']
        gpu_api=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None,reset_peak_memory_stats=lambda:None,max_memory_allocated=lambda:2**20))
        with tempfile.TemporaryDirectory() as folder,redirect_stdout(io.StringIO()),patch.object(gpu,'isolated',oracle),patch.object(gpu,'replay',driver),patch.object(gpu,'build',factory):
            path=Path(folder)/'data.json'
            data=gpu.study(None,gpu_api,111,2,{},path)
            self.assertEqual(len(data['traces']),8)
            for r in data['traces'].values():
                self.assertEqual(len(r['runs']),4)
                self.assertEqual(r['runs'][0]['policy'],r['runs'][-1]['policy'])
            self.assertEqual(json.loads(path.read_text()),data)
