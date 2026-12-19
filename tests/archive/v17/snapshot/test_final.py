"""CPU-only checks. Synthetic timings in this file never become benchmark data."""
import unittest, tempfile, json, csv, contextlib, io
from pathlib import Path
from worker import save, record, order, summarize, research
from benchmark17 import export
from screen import trial, public

class Final(unittest.TestCase):
    def test_phase(self):
        rows=public('pressure')
        v=trial('V17',rows,780000)
        self.assertGreater(v['phase_checks'],0)
        for i,r in enumerate(rows):r['request_id']=str(999-i)
        self.assertEqual(v,trial('V17',rows,780000))
        self.assertEqual(trial('ablation',rows,780000)['phase_checks'],0)

    def test_research(self):
        for i,(name,rows) in enumerate(research(170001)):
            self.assertEqual(sum(x['steady'] for x in rows),4 if i>=4 else 0)
            for arm in ('V12','V14','V16','V17','ablation'):
                self.assertEqual(trial(arm,rows,77)['tokens'],sum(x['output_tokens'] for x in rows))

    def test_guards(self):
        def test(ttft,span):
            runs=[dict(arm=a,ttft_p95_ms=t,makespan_ms=s,worst_gap_p95_ms=20,exact_fraction=1)
                for a,t,s in [('FIFO',100,200),('V14',ttft,span)]]
            return summarize(dict(name='pressure',runs=runs,inputs=[{'steady':True}],arms=['FIFO','V14'],repeats=1))[1]['guard']
        self.assertTrue(test(125,250))
        self.assertFalse(test(125.01,250))
        self.assertFalse(test(125,250.01))

    def test_roundtrip(self):
        arms=['FIFO','V12','V14','V16','ablation','V17']
        names=['burst','pressure']
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            folder=Path(d)
            for i,name in enumerate(names):
                sub=folder/str(i)
                sub.mkdir()
                save(sub/'manifest.json',dict(finished=True,mode='primary',seed=1,source={},gpu='mock',torch='',transformers='',revision=''))
                rows=public(name)
                ref=json.loads(Path('v1ref.json').read_text())[name]
                ts={}
                arr={}
                for r in rows:
                    k=r['request_id']
                    arr[k]=r['arrival_ms']+(4 if i and not r['steady'] else 0)
                    ts[k]=[arr[k]+j+1 for j in range(r['output_tokens'])]
                runs=[record(dict(arm=a,repeat=j,order=p,token_ids=ref,commit_ms=ts,scheduled_arrival_ms=arr,
                                   peak_active=1,peak_allocated_mib=1),rows,ref)
                      for j,seq in enumerate(order(arms,1+i,3),1) for p,a in enumerate(seq,1)]
                path=sub/f'trace_{name}.json'
                t=dict(complete=True,name=name,inputs=rows,arms=arms,repeats=3,runs=runs,isolated=ref)
                save(path,t)
            export(folder,'primary',1,names)
            w=json.loads((folder/'practice.json').read_text())['workloads']
            for n in names:
                for variant in ['baseline','optimized','ablation']:
                    self.assertEqual(len(w[n][variant]['trials']),3)
            self.assertEqual(len((folder/'nine_metrics.csv').read_text().splitlines()),10)
            runs[-1]['makespan_ms']+=1
            save(path,t)
            with self.assertRaises(AssertionError): export(folder,'primary',1,names)
