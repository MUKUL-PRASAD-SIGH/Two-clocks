"""Recompute V17 public metrics from callbacks and check local V1 equality."""
import json
from math import isfinite
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from benchmark.lab import LAB, RECEIPT
from benchmark.practice import metrics


def audit(path):
    data = json.loads(path.read_bytes())
    with ZipFile(LAB) as lab:
        reference = json.loads(lab.read("v1ref.json"))
    with ZipFile(RECEIPT) as archive:
        expected = json.loads(archive.read("results/practice.json"))
        inputs = {name: json.loads(archive.read(f"results/trace_{name}.json"))["inputs"]
                  for name in ("burst", "pressure")}
    if data["environment"] != expected["environment"] or data["workloads"].keys() != inputs.keys():
        raise ValueError("Unexpected environment or public workloads")
    summaries = {}
    for name, rows in inputs.items():
        groups = data["workloads"][name]
        arms = {"baseline": "FIFO", "optimized": "V17", "ablation": "ablation"}
        if groups.keys() != arms.keys():
            raise ValueError(f"Unexpected variants for {name}")
        summary = summaries[name] = {}
        for mode, arm in arms.items():
            trials = groups[mode]["trials"]
            if [t["repeat"] for t in trials] != [1, 2, 3]:
                raise ValueError(f"Missing or unordered repeats for {name} {mode}")
            for t in trials:
                label = f"{name} {mode} repeat {t['repeat']}"
                times = t["commit_ms"]
                arrivals = t["scheduled_arrival_ms"]
                if (t["arm"] != arm or t["token_ids"] != reference[name]
                        or times.keys() != reference[name].keys() or arrivals.keys() != times.keys()):
                    raise ValueError(f"Wrong arm, request or token sequence in {label}")
                for key, seq in t["token_ids"].items():
                    if (len(times[key]) != len(seq) or any(type(x) is not int for x in seq)
                            or not all(map(isfinite, times[key])) or sorted(times[key]) != times[key]):
                        raise ValueError(f"Invalid callbacks in {label} {key}")
                trigger = min((times[row["request_id"]][3] for row in rows if row.get("steady")), default=0)
                for row in rows:
                    key = row["request_id"]
                    due = row["arrival_ms"] + (0 if row.get("steady") else trigger)
                    if arrivals[key] != due or times[key][0] < due:
                        raise ValueError(f"Invalid arrival in {label} {key}")
                computed = metrics(t, rows, reference[name])
                if any(t[k] != v for k, v in computed.items()) or not 0 < t["peak_allocated_mib"] < float("inf"):
                    raise ValueError(f"Invalid metrics in {label}")
            summary[mode] = {k: median(t[k] for t in trials)
                             for k in [*computed, "peak_allocated_mib"]}
        for mode, values in summary.items():
            for metric in (["makespan_ms", "ttft_p95_ms"] if name == "pressure" else ["makespan_ms"]):
                if values[metric] > 1.25 * summary["baseline"][metric]:
                    raise ValueError(f"Failed {metric} guard for {name} {mode}")
    return summaries


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="?", type=Path, default=Path("results/practice.json"))
    audit(parser.parse_args().receipt)
    print("V17 public audit passed")
