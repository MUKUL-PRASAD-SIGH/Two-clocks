import unittest
from unittest.mock import patch
from rank_v10 import selection, ARMS, fingerprint
from study_v9 import public, measure, mixed, case, duplicates
from compare import interruption
import study_v9

class Ten(unittest.TestCase):
    def test_public_separation(self):
        for name in ('pressure','burst'):
            rows=public(name)
            run={p:measure(rows,2,p) for p in ('v8','v9',*ARMS)}
            if name=='pressure':
                self.assertEqual(run['V10B'],run['v8'])
                self.assertEqual(run['V10C'],run['v9'])
                self.assertGreater(run['V10A']['releases'],0)
                self.assertEqual(run['V10A']['swaps'],0)
            else:
                self.assertEqual(run['V10A'],run['v8'])
                self.assertEqual(run['V10B'],run['V10C'])
                self.assertGreater(run['V10C']['redirects'],0)

    def test_public_sequence(self):
        raw=[]
        driver=study_v9.replay
        def record(*args):
            run=driver(*args)
            raw.append(run)
            return run
        with patch.object(study_v9,'replay',record):
            for policy in ('v8','V10A','V10B','V10C'):
                measure(public('burst'),2,policy,noise=0,slow=1.2)
        self.assertEqual([interruption(t) for t in raw[:2]],[6,6])
        for t in raw[2:]:
            self.assertLessEqual(interruption(t),2)
            active=set()
            prev=None
            streak=0
            for _,k,i in sorted((v,k,i) for k,vs in t['commit_ms'].items() for i,v in enumerate(vs)):
                streak=streak+1 if prev==k else 1
                if len(active)>1 and k in active:
                    self.assertLessEqual(streak,2)
                active.add(k)
                if i+1==len(t['commit_ms'][k]):active.remove(k)
                prev=k

    def test_randomized_exactness(self):
        for i in range(6):
            for rows in (case(i+31),mixed(i),duplicates(i,25)):
                for p in ARMS:
                    self.assertEqual(measure(rows,i,p)['tokens'],sum(r['output_tokens'] for r in rows))

    def test_selection(self):
        runs={p:[dict(passed=False,cost=.1)] for p in ARMS}
        self.assertIn('V8 leads',selection(runs))
        runs['V10B']=[dict(passed=True,cost=.4)]
        runs['V10C']=[dict(passed=True,cost=.3)]
        self.assertIn('Provisional leader V10C',selection(runs))
        runs['V10C'].append(dict(passed=False,cost=.2))
        self.assertIn('Provisional leader V10B',selection(runs))
        runs['V10B'].append(dict(passed=True,cost=.3))
        self.assertIn('Best passing candidate V10B',selection(runs))
        del runs['V10A']
        self.assertIn('Incomplete',selection(runs))

    def test_relabelled_result(self):
        data={'experiment':'V10A','workloads':{n:{'optimized':{'trials':[{'commit_ms':{'q':[2]}}]}} for n in ('burst','pressure')}}
        self.assertEqual(fingerprint(data),fingerprint(dict(data,experiment='V10C')))
