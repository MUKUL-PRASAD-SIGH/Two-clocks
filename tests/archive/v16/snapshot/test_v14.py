from unittest import TestCase
from submission import Engine,Stream,configure
from test_engine import fake
from study_v9 import public,measure

class DeadlineTests(TestCase):
    def setUp(self):
        self.e=configure(Engine(fake,8,'optimized'),'V14')
        self.e.timer=lambda:1.
        self.e.decoding.extend(Stream(i,(1,),4,emitted_at=1.) for i in range(3))

    def test_rank_and_age(self):
        e=self.e
        self.assertEqual(e._limit_prefill(6),3)
        e.decoding[0].emitted_at=.89
        self.assertEqual(e._limit_prefill(6),1)
        self.assertEqual((e.cuts,e.deferred_blocks),(2,8))

    def test_infeasible(self):
        self.e.timer=lambda:2.
        self.assertEqual(self.e._limit_prefill(5),1)
        self.assertEqual(self.e.infeasible,1)

    def test_zero_or_uncontested(self):
        self.assertEqual(self.e._limit_prefill(0),0)
        self.e.decoding.clear()
        self.assertEqual(self.e._limit_prefill(6),6)
        self.assertEqual(self.e.cuts,0)

    def test_cost_sensitivity(self):
        e=self.e
        initial=e._limit_prefill(6)
        e.decode_cost=.038
        self.assertLess(e._limit_prefill(6),initial)
        e.block_cost=.045
        self.assertEqual(e._limit_prefill(6),1)

    def test_burst_unchanged(self):
        for i in range(5):
            a,b=[measure(public('burst'),i,m,.1,.65) for m in ('V13','V14')]
            self.assertEqual(b.pop('cuts'),0)
            self.assertEqual(a,b)

    def test_role_and_renaming(self):
        rows=public('pressure')
        a=measure(rows,1,'V14',0,.61,copy_ms=2)
        self.assertGreater(a['cuts'],0)
        self.assertGreater(a['swapped'],0)
        for i,x in enumerate(rows):
            x['request_id']=str(100-i)
        self.assertEqual(a,measure(rows,1,'V14',0,.61,copy_ms=2))
