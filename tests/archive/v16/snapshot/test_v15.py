import unittest,importlib,tempfile,json,csv
from pathlib import Path
from run15 import digest,order,record,summary,save
from screen15 import test as simulate
from workloads15 import cases
from test_engine import fake
class Experiments(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(digest('submission.py'),'3620a97c1dfa0979d02b994715a496f451c3a9584cf276612d47b6cc9237ae19')
        self.assertEqual(digest('legacy_v12.py'),'9a21cee0e7420d156eabc39f2b562ccfd90a22440f78ea0ed2929a34154174ce')
    def test_switches(self):
        for a in 'ABC':
            m=importlib.import_module('v15'+a)
            e=m.configure(m.Engine(fake,8,'optimized'),'V14')
            self.assertEqual((e.early,e.adaptive_admit,e.learn_cost),(a!='B',a!='A',a=='C'))
            self.assertTrue(e.deadlines)
    def test_mixed(self):
        for name,rows in cases('pilot',215001):
            self.assertEqual(sum(x['steady'] for x in rows),4)
            self.assertEqual(min(x['arrival_ms'] for x in rows if not x['steady']),0)
            for a in 'ABC':
                r=simulate(a,rows,42)
                renamed=[dict(x,request_id='r'+str(i)) for i,x in enumerate(rows)]
                self.assertEqual(r,simulate(a,renamed,42))
    def test_liveness(self):
        import v15C as m
        e=m.configure(m.Engine(fake,8,'optimized'),'V14')
        e.timer=lambda:1.
        e.decoding.extend(m.Stream(i,(1,),2,generated=20,emitted_at=.8) for i in range(6))
        e.prefill.extend(m.Stream(i,(1,),5) for i in range(6,8))
        self.assertEqual([e._protect(1) for _ in range(4)],[0,1,1,0])
        e.waiting.extend(e.prefill);e.prefill.clear()
        self.assertEqual([e._admission_capacity() for _ in range(3)],[6,6,8])
    def test_order(self):
        x=list(order(['FIFO','V14','A','B'],9,4))
        self.assertEqual(x[0],x[1][::-1]);self.assertEqual(x[2],x[3][::-1])
    def test_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('burst','pressure'):
                t=dict(arms=['FIFO','V12','V13','V14','C'],runs=[],name=name,complete=True,repeats=3)
                for a in t['arms']:
                    for j in range(3):
                        ref={'x':[1,2,3,4]}
                        rows=[dict(request_id='x',steady=name=='pressure',arrival_ms=0,output_tokens=4)]
                        r=dict(commit_ms={'x':[1,2,3,4]},token_ids=ref,scheduled_arrival_ms={'x':0},arm=a,peak_active=1,
                               peak_allocated_mib=0,early_holds=0,admit_holds=0,cuts=0,transfers=0)
                        t['inputs']=rows;t['runs'].append(record(r,rows,ref))
                save(Path(tmp)/('trace_'+name+'.json'),t)
            import contextlib,io
            with contextlib.redirect_stdout(io.StringIO()): summary(Path(tmp))
            self.assertEqual(len((Path(tmp)/'nine_metrics.csv').read_text().splitlines()),10)
