"""Test the full writer and audit with synthetic in-memory model outputs and a fake clock."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import practice
import preflight
import compare
from submission import Engine
import validation
import legacy_v10
import legacy_v11,legacy_v12,legacy_v13
from test_engine import fake
from test_practice import Clock


class DriverTest(unittest.TestCase):
    def test_temporary_driver_and_corruption(self):
        original=Path.cwd()
        fixture=(original/'public-workloads.json').read_bytes()
        def noop():
            pass
        timer=Clock()
        cuda=Obj(get_device_name=lambda _: 'synthetic T4',device_count=lambda:1,
                 get_device_capability=lambda:(7,5),synchronize=noop,empty_cache=noop,
                 reset_peak_memory_stats=noop,max_memory_allocated=lambda:2**20)
        torch=Obj(cuda=cuda,__version__='2.12.0+cu126',version=Obj(cuda='12.6'),float16=None)
        tok=Obj(encode=lambda s,**kwargs:list(s.encode()),eos_token_id=0)
        hf=Obj(__version__='5.15.1',AutoTokenizer=Obj(from_pretrained=lambda *a,**kw:tok),
               Qwen2ForCausalLM=Obj(from_pretrained=lambda *a,**kw:Obj(to=lambda *_:Obj(eval=noop))))
        def factory(ctx,mode,old=False):
            def step(ids,cache,commit):
                if e.omit[0] and not commit:
                    e.head_counter[0]+=1
                timer.sleep(.022)
                return fake(ids,cache,commit)
            e=(legacy_v10.Engine if old else Engine)(step,8,'baseline' if mode=='baseline' else 'optimized')
            if mode!='baseline':
                e.backend='piecewise'
                e.transfer_limit=3
                e.age_aware=True
            if not old and mode!='baseline':
                practice.configure(e,practice.CANDIDATE if mode=='optimized' else mode)
                e.timer=timer.read
            e.omit[0]=mode in ('optimized','ablation')
            e.separate=mode in ('optimized','ablation')
            if mode in ('optimized','ablation'):
                e.fork=lambda cache,n:cache[:n]
            return e
        driver=practice.replay
        def replay(e,rows,pressure=False):
            return driver(e,rows,pressure,timer.read,timer.sleep)
        def isolated(ctx,rows):
            return replay(factory(ctx,'baseline'),rows,any(r.get('steady') for r in rows))['token_ids']
        def mock_profile(ctx,rows,ref,mode):
            run=replay(factory(ctx,mode),rows,True)
            marks=[[k,i] for i,(t,k) in enumerate(sorted((t,k) for k,v in run['commit_ms'].items() for t in v),1)]
            return dict(run,marks=marks,ops=[dict(op='decode',host_ms=1,stream_ms=1)]*len(marks))
        diagnostic=[dict(prompt=n,backend=b,host_ready_ms=[1.]*16)
                    for n in (128,512,768) for b in ('eager','piecewise') for _ in range(2)]
        replacement=patch.object(legacy_v13,'make_engine',lambda ctx,mode: practice.configure(factory(ctx,mode),'V13'))
        replacement.start()
        self.addCleanup(replacement.stop)
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
             patch.dict('sys.modules',{'torch':torch,'transformers':hf}), \
             patch.object(legacy_v12,'make_engine',lambda ctx,mode: practice.configure(factory(ctx,mode),'V12')), \
             patch.object(legacy_v11,'make_engine',lambda ctx,mode: practice.configure(factory(ctx,mode),'V11')), \
             patch.object(legacy_v10,'make_engine',lambda ctx,mode:factory(ctx,mode,True)), \
             patch.object(validation,'isolated',isolated),patch.object(validation,'profile',mock_profile), \
             patch.object(validation,'replay',replay), \
             patch.object(practice,'make_engine',factory),patch.object(practice,'replay',replay), \
             patch.object(preflight,'isolated',side_effect=lambda ctx,rows:replay(factory(ctx,'baseline'),rows,any(r.get('steady') for r in rows))['token_ids']), \
             patch.multiple(preflight,verify=lambda _:103,verify_blocks=lambda _:18,verify_parking=lambda _:3), \
             patch.object(preflight,'verify_features',return_value=16), \
             patch.object(preflight,'verify_silent',return_value=24), \
             patch.object(preflight,'verify_prefix',return_value=20), \
             patch.object(preflight,'measure_silent',return_value=[
                 dict(prefix=n,body_ms=[1.]*8,full_ms=[2.]*8) for n in (0,128,512)]), \
             patch.object(preflight,'measure_prefix',return_value=[
                 dict(length=n,fork_ms=[1.]*6,prefill_ms=[2.]*6) for n in range(128,641,128)]), \
             patch.object(preflight,'measure_decode',return_value=diagnostic):
            try:
                os.chdir(folder)
                Path('public-workloads.json').write_bytes(fixture)
                practice.main()
                file=Path('results/practice.json')
                self.assertFalse(file.with_suffix('.partial').exists())
                data=json.loads(file.read_text())
                self.assertEqual(data['environment']['gpu'],'synthetic T4')
                # Exercise validation in a temporary directory only.
                Path('reference_extract.json').write_text(json.dumps(dict(data,limits=compare.limits(data),v9=compare.limits(data))))
                self.assertFalse(compare.main())
                from evidence import export
                self.assertFalse(export([file],'evidence'))
                self.assertEqual(len(Path('evidence/trials.csv').read_text().splitlines()),73)
                with self.assertRaisesRegex(ValueError,'Duplicate timestamps'):
                    compare.main([file,file])
                backup=file.read_bytes()
                practice.main()
                self.assertEqual(next(Path('results').glob('practice_prior_*.json')).read_bytes(),backup)
                trial=data['workloads']['pressure']['optimized']['trials'][0]
                trial['reused_tokens']+=1
                file.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,'prompt token accounting'):
                    compare.main()
                trial['reused_tokens']-=1
                next(iter(trial['token_ids'].values()))[0]+=1
                file.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,'first difference'):
                    compare.main()
            finally:
                os.chdir(original)
