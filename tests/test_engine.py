import random
import unittest
from research.v06.submission import Engine, quota


def req(key, prompt, n):
    return dict(request_id=key, prompt_ids=prompt, output_tokens=n)


def predict(seq):
    return sum(i * x for i, x in enumerate(seq, 1)) % 31


def fake(ids, cache, commit):
    seq = (cache or ()) + tuple(ids)
    return predict(seq) if commit else None, seq


class Tests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual([quota(i,3) for i in range(5)], [2,2,2,1,1])

    def test_no_early_emit(self):
        e = Engine(fake, 2, 'optimized')
        got = []
        emit = lambda k, t: got.append(t)
        e.step([req('a', [3]*129, 1)], emit)
        self.assertFalse(got)
        e.step([], emit)
        self.assertEqual(got, [predict([3]*129)])
        self.assertFalse(e.has_work())

    def test_continue_after_eos(self):
        import json
        from pathlib import Path
        fixture = json.loads(Path("benchmark/fixtures/adapter-canary.json").read_text())
        def scripted(ids, cache, commit):
            i = cache or 0
            row = fixture["next_token_logits"][i]
            return row.index(max(row)), i+1
        e = Engine(scripted, 1, 'optimized')
        got = []
        for i in range(4):
            e.step([fixture["request"]] if i == 0 else [], lambda k,t: got.append(t))
        self.assertEqual(got, fixture["expected_token_ids"])
        self.assertFalse(e.has_work())

    def test_pressure(self):
        calls = []
        def record(ids, cache, commit):
            calls.append(len(ids))
            return fake(ids,cache,commit)
        for variant, width in [('optimized',128), ('ablation',128)]:
            e = Engine(record, 8, variant)
            for i in range(4):
                e.step([req(i,[1],10)], lambda *_: None)
            got = []
            calls.clear()
            e.step([req(5,[9]*512,2)], lambda k,t: got.append(k))
            self.assertEqual(got[:4], list(range(4)))
            self.assertEqual(calls, [1]*4+[width])

    def test_oracle(self):
        for seed in range(20):
            r = random.Random(seed)
            requests = [req(i,r.choices(range(30), k=r.randint(1,390)),
                            r.randint(0,12)) for i in range(18)]
            expected = [[] for _ in requests]
            for i, request in enumerate(requests):
                for _ in range(request['output_tokens']):
                    expected[i].append(predict(request['prompt_ids'] + expected[i]))
            for variant in ['baseline','optimized','ablation']:
                e = Engine(fake, 1+seed%8, variant)
                got = [[] for _ in requests]
                for tick in range(1000):
                    e.step(requests[tick*3:tick*3+3], lambda k,t: got[k].append(t))
                    self.assertLessEqual(len(e.prefill)+len(e.decoding),e.limit)
                    if tick >= 5 and not e.has_work():
                        break
                self.assertFalse(e.has_work())
                self.assertEqual(got,expected)


if __name__ == '__main__':
    unittest.main()
