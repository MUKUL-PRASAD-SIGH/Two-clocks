import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

from benchmark import check_oracle
from submission import Engine


class CanaryTests(unittest.TestCase):
    def test_official_fixture(self):
        data = Path("benchmark/fixtures/public-oracle.json").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "76c633131688308f5fd94e00d63843b8524ed2d2383034ed15b3ab1df05a5739")
        self.assertEqual(check_oracle.load_fixture()["expected_token_ids"], [16, 13, 220, 16])

    @staticmethod
    def factory(ctx, mode):
        # Synthetic forward only exercises scheduling and comparison on CPU.
        tokens = iter([16, 13, 220, 16])
        return Engine(lambda ids, cache, commit: (next(tokens), 1), 8, mode)

    def test_fresh_replays(self):
        fixture = check_oracle.load_fixture()
        with patch.object(check_oracle, "make_engine", self.factory):
            outputs = check_oracle.check(None, fixture)
        self.assertEqual(list(outputs), ["baseline", "ablation", "optimized"])
        for tokens in outputs.values():
            self.assertEqual(tokens, fixture["expected_token_ids"])

    def test_first_difference(self):
        fixture = check_oracle.load_fixture()
        fixture["expected_token_ids"][2:] = [99, 88]
        with patch.object(check_oracle, "make_engine", self.factory):
            with self.assertRaisesRegex(ValueError, "baseline canary .*index 2: got 220, expected 99"):
                check_oracle.check(None, fixture)
