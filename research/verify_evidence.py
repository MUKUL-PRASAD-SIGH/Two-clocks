"""Check archived files from the repository root without importing archived code."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def verify_files():
    checked = {}
    with Path("evidence/paths.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            path = Path(row["canonical"])
            if path not in checked:
                checked[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            if checked[path] != row["sha256"]:
                raise ValueError(f"Changed evidence: {path} (originally {row['original']})")
    for path in checked:
        if path.suffix == ".ipynb":
            notebook = json.loads(path.read_bytes())
            if not notebook["cells"]:
                raise ValueError(f"Empty notebook: {path}")
        elif path.suffix == ".zip":
            with ZipFile(path) as archive:
                bad = archive.testzip()
                if bad:
                    raise ValueError(f"Bad CRC: {path}/{bad}")
    print(f"{len(checked)} distinct files match the migration manifest")


def verify_v17():
    receipt = Path("results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip")
    with ZipFile(receipt) as run, ZipFile("labs/v17/TwoClock_V17_Lab.zip") as lab:
        source = lab.read("submission.py")
        if Path("submission.py").read_bytes() != source:
            raise ValueError("Root adapter differs from V17")
        if Path("results/practice.json").read_bytes() != run.read("results/practice.json"):
            raise ValueError("Judge JSON differs from V17")
        for name in ("submission.py", "results/submission.py"):
            if run.read(name) != source:
                raise ValueError(f"V17 lab differs from {name}")
        trials = list(csv.DictReader(run.read("results/trials.csv").decode().splitlines()))
        summaries = list(csv.DictReader(run.read("results/medians.csv").decode().splitlines()))
    arms = {"FIFO", "V12", "V14", "V16", "ablation", "V17"}
    if len(trials) != 36 or len(summaries) != 12:
        raise ValueError("Incomplete public panel")
    for trace in ("burst", "pressure"):
        for arm in sorted(arms):
            rows = [r for r in trials if (r["trace"], r["arm"]) == (trace, arm)]
            summary, = [r for r in summaries if (r["trace"], r["arm"]) == (trace, arm)]
            if len(rows) != 3 or len({r["repeat"] for r in rows}) != 3:
                raise ValueError(f"Missing repeat for {trace} {arm}")
            if any(float(r["exact_fraction"]) != 1 for r in rows) or summary["guard"] != "True":
                raise ValueError(f"Review exactness or guard for {trace} {arm}")
            gaps = ["burst_max_gap_ms"] if trace == "burst" else ["worst_gap_p95_ms", "delayed_max_ms"]
            for field in ["ttft_p95_ms", "makespan_ms", "peak_allocated_mib", *gaps]:
                if median(float(r[field]) for r in rows) != float(summary[field]):
                    raise ValueError(f"Median mismatch for {trace} {arm} {field}")
    print("V17 lab source matches the run. All 36 trial fractions, reported guards and latency/memory medians checked.")


if __name__ == "__main__":
    verify_files()
    verify_v17()
