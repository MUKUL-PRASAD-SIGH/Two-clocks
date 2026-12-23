# V6 practice and validation

Use these commands from the repository root. The [judge factory](../submission.py) is self-contained. The driver and its controls are local tools.

| Order | Command | Purpose |
|---|---|---|
| 01 | `python benchmark/setup_t4.py` | Install the organizer stack in a fresh disposable T4 session. This changes installed packages. |
| 02 | `python -m benchmark.check_adapter` | Check greedy emission against the [adapter fixture](fixtures/adapter-canary.json) on CUDA. |
| 03 | `python -m benchmark.check_oracle` | Load pinned Qwen in FP16 and compare three fresh engines with the [official PS1 canary](fixtures/public-oracle.json). |
| 04 | `python -m benchmark.practice` | Prepare [public workloads](fixtures/public-workloads.json), run preflight, replay the panel and generate `results/practice.json`. |
| 05 | `python -m benchmark.compare` | Audit the generated receipt and compare with the live V5 control and the archived V5 run. |

For an offline review of the existing V6 measurement, run `python -B -m benchmark.compare results/v06/practice_v6.json`. No setup or model download is required for that command. Save any existing working output before a new run. The [V6 checkpoint](../docs/checkpoints/v06/status.md) records the decision.

The original organizer materials use paths relative to their starter kit. In this checkout, [prepare_inputs.py](prepare_inputs.py) reads the same fixture bytes from `benchmark/fixtures/`. Standalone notebooks and labs use their own layouts.
