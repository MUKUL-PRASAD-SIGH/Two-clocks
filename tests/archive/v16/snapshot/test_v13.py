from unittest import TestCase
from random import Random
from study_v9 import measure,public
from submission import Stream,Parking
from practice import CORE,EXTRA,ORDERS
from compare import archives,historical_controls

def stress(seed):
    r=Random(seed)
    rows=public('pressure')
    for i,q in enumerate(rows):
        n=r.choice([1,127,128,129,256]) if q['steady'] else r.choice([383,384,511,512,639,640,767,768])
        q.update(request_id=str(seed*100+i),prompt_ids=[(i+seed)%7]*n,
                 output_tokens=r.randrange(37,65) if q['steady'] else r.randrange(4,17))
        if not q['steady']:
            q['arrival_ms']=r.randrange(501)
    rows.sort(key=lambda q:q['arrival_ms'])
    return rows

class V13Tests(TestCase):
    def test_all_controls(self):
        for order in ORDERS:
            self.assertCountEqual(order,CORE+EXTRA)
        self.assertEqual(len(historical_controls())+len(archives()),95)

    def test_park_restore(self):
        slots={}
        def save(c,n,i):
            self.assertNotIn(i,slots)
            slots[i]=c
        p=Parking(save,lambda n,i:slots.pop(i))
        a,b,c=[Stream(i,(7,)*768,15,offset=768,generated=1,served=i,cache=i) for i in range(3)]
        p.prepare(a,[a,b,c],2700,16)
        self.assertIs(p.cold,c)
        self.assertIsNone(c.cache)
        p.prepare(c,[a,b,c],2701,16)
        self.assertIs(p.cold,b)
        self.assertEqual(c.cache,2)
        p.prepare(b,[a,b,c],2200,16)
        self.assertEqual(b.cache,1)
        self.assertEqual(p.writes,p.reads)
        self.assertFalse(slots)

    def test_no_burst_moves(self):
        for i in range(5):
            x=measure(public('burst'),i,'V13',.08,.6,copy_ms=3)
            y=measure(public('burst'),i,'V12',.08,.6)
            self.assertEqual(x['swapped'],0)
            for k in y:self.assertEqual(x[k],y[k])

    def test_pressure(self):
        x=measure(public('pressure'),2,'V13',0,.61,copy_ms=2)
        self.assertGreater(x['swapped'],0)
        self.assertLess(x['device_peak'],x['positions'])
        self.assertEqual(x['tokens'],320)

    def test_variable_pressure(self):
        for seed in range(80):
            jobs=stress(801000+seed)
            x=measure(jobs,seed,'V13',.17,.6,stall=21,copy_ms=4)
            self.assertEqual(x['tokens'],sum(j['output_tokens'] for j in jobs))
