"""Exercise the measured lab in isolation and guard the root packaging."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from benchmark.audit_results import audit
from benchmark.check_phases import measure
from benchmark.lab import RECEIPT, unpack
from benchmark import practice


class V17Tests(unittest.TestCase):
    def test_lab_suite(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "lab"
            unpack(folder)
            subprocess.run([sys.executable, "-B", "-m", "unittest", "-q"],
                           cwd=folder, check=True)

    def test_receipt(self):
        path = Path("results/practice.json")
        with ZipFile(RECEIPT) as archive:
            self.assertEqual(path.read_bytes(), archive.read("results/practice.json"))
        summary = audit(path)
        self.assertAlmostEqual(summary["pressure"]["optimized"]["worst_gap_p95_ms"], 113.543, places=3)

    def test_corrupt_receipt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "practice.json"
            for field in ("token_ids", "commit_ms", "scheduled_arrival_ms"):
                data = json.loads(Path("results/practice.json").read_bytes())
                values = data["workloads"]["pressure"]["optimized"]["trials"][0][field]
                key = next(iter(values))
                if field == "scheduled_arrival_ms":
                    values[key] += 1
                else:
                    values[key][0] = -1
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    audit(path)

    def test_rerun_isolation(self):
        with redirect_stdout(StringIO()), TemporaryDirectory() as tmp, patch("tempfile.mkdtemp", return_value=tmp), \
                patch("subprocess.run", side_effect=RuntimeError("interrupted")) as run:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                practice.main()
            self.assertEqual(run.call_args.kwargs["cwd"], Path(tmp) / "lab")
            self.assertFalse((Path(tmp) / "lab/results").exists())

    def test_phase_limits_include_synchronization(self):
        events = []
        with redirect_stdout(StringIO()), patch("benchmark.check_phases.perf_counter", side_effect=[0, 120, 120, 211]):
            self.assertEqual(measure("init", 120, lambda: 42, lambda: events.append("init")), 42)
            with self.assertRaises(TimeoutError):
                measure("warmup", 90, lambda: None, lambda: events.append("warmup"))
        self.assertEqual(events, ["init", "warmup"])

    def test_publish_only_after_audit(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder / "practice.json"
            target.write_bytes(b"prior")
            receipt = folder / "run/lab/results/practice.json"
            receipt.parent.mkdir(parents=True)
            receipt.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                practice.publish_receipt(receipt, target)
            self.assertEqual(target.read_bytes(), b"prior")
            receipt.write_bytes(Path("results/practice.json").read_bytes())
            practice.publish_receipt(receipt, target)
            self.assertEqual(target.read_bytes(), receipt.read_bytes())
            self.assertEqual((folder / "run/previous-practice.json").read_bytes(), b"prior")
