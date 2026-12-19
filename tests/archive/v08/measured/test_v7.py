"""Exercise the V7 branch independently of real GPU service times."""
from unittest import TestCase
from test_v6 import scheduler
from test_engine import req
from test_practice import Clock
from practice import replay
from replay_v6 import public
from test_engine import fake
from submission import Stream


class AdmissionTests(TestCase):
    def test_completion_opens_slot(self):
        for separate in (True,False):
            e=scheduler(3)
            e.separate=separate
            e.clock=20
            for key,budget in enumerate([48,2,8]):
                e.decoding.append(Stream(key,(1,),budget-1,paceable=key>0,
                                           generated=1,offset=1,last=1,cache=(1,)))
            e.live_tokens=3
            e.step([req(3,[3]*256,5)],lambda *_:None)
            self.assertEqual(e.bonus_turns,1)
            self.assertEqual(e.postponed_prefill,int(separate))
            self.assertEqual(e.prefill[0].offset,0 if separate else 128)
            e.step([],lambda *_:None)
            self.assertGreaterEqual(e.computed,128)

    def test_public_equivalence(self):
        for name in ('pressure','burst'):
            outputs=[]
            for separate in (False,True):
                e=scheduler()
                e.separate=separate
                clock=Clock()
                def service(ids,cache,commit):
                    clock.sleep(.02 if len(ids)==1 else .04)
                    return fake(ids,cache,commit)
                e.forward=e.decode=service
                run=replay(e,public(name),name=='pressure',clock.read,clock.sleep)
                outputs.append(run['token_ids'])
                self.assertEqual(e.live_tokens,0)
                self.assertFalse(e.spare)
                self.assertEqual(bool(e.postponed_prefill),separate and name=='pressure')
            self.assertEqual(*outputs)

    def test_existing_prefill_gets_service(self):
        e=scheduler(4)
        e.separate=True
        e.clock=20
        for key,budget in enumerate([48,8,8]):
            e.decoding.append(Stream(key,(1,),budget-1,paceable=key>0,
                                       generated=1,offset=1,last=1,cache=(1,)))
        e.live_tokens=3
        e.prefill.append(Stream(3,(7,)*384,5))
        e.step([],lambda *_:None)
        self.assertEqual(e.bonus_turns,1)
        self.assertEqual(e.postponed_prefill,0)
        self.assertEqual(e.prefill[0].offset,128)
