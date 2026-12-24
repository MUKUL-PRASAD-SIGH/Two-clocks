"""Compare public V17 trials, with explicit support for the historical V6 receipt."""
import argparse
import json
from pathlib import Path
from benchmark.audit_results import audit


def main(receipt=Path("results/practice.json")):
    if json.loads(receipt.read_bytes()).get("experiment") == "V6":
        from research.v06.compare import main as compare_v6
        return compare_v6(receipt)
    for name, modes in audit(receipt).items():
        metric = "ttft_p95_ms" if name == "burst" else "worst_gap_p95_ms"
        for mode, values in modes.items():
            print(name, mode, {k: round(v, 3) for k, v in values.items()})
        delta = modes["optimized"][metric] - modes["ablation"][metric]
        print(f"{metric} optimized minus ablation {delta:+.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="?", type=Path, default=Path("results/practice.json"))
    main(parser.parse_args().receipt)
