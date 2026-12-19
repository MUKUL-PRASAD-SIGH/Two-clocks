import unittest
from v16 import Engine,Stream,configure
from test_engine import fake
from screen16 import simulate
from workloads15 import pressure

class Policy(unittest.TestCase):
    def setUp(self):
        self.e=configure(Engine(fake,8,'optimized'),'V14')
        self.e.timer=lambda:1.
    def test_confidence(self):
        e=self.e
        e.samples[0].extend([.023]*8)
        self.assertGreater(e._forecast(0),.021)
        e.samples[0].extend([.050]*6)
        self.assertEqual(e._forecast(0),.021)
        e.samples[1].extend([.016]*8)
        self.assertEqual(e._forecast(1),.020)
    def test_last_block(self):
        e=self.e
        e.decoding.extend(Stream(i,(1,),2,generated=20,emitted_at=.94) for i in range(4))
        e.prefill.extend(Stream(i,(1,),6) for i in (4,5))
        self.assertEqual(e._protect(1),1)
        e.decoding[0].remaining=1
        self.assertEqual([e._protect(1) for _ in range(4)],[0,1,1,0])
    def test_ids(self):
        for kind in ('uniform','shared','mixed','sparse'):
            rows=pressure(517000,kind)
            a=simulate('V16',rows,1)
            self.assertEqual(a,simulate('V16',[dict(x,request_id='id'+x['request_id']) for x in rows],1))
            self.assertLessEqual(a['early'],3)
            self.assertLessEqual(a['admit'],4)
