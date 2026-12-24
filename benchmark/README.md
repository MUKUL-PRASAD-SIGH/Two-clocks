# V17 practice and validation

Use these commands from the repository root. The [judge factory](../submission.py) is self-contained. The driver and its controls are local tools.

| Order | Command | Purpose |
|---|---|---|
| 01 | `python benchmark/setup_t4.py` | Install the organizer stack in a fresh disposable T4 session. This changes installed packages. |
| 02 | `python -m benchmark.check_adapter` | Check greedy emission against the [adapter fixture](fixtures/adapter-canary.json) on CUDA. |
| 03 | `python -m benchmark.check_oracle` | Load pinned Qwen in FP16 and compare three fresh engines with the [official PS1 canary](fixtures/public-oracle.json). |
| 04 | `python -m benchmark.check_phases` | Measure model setup, engine creation and lab warmup in a fresh process for each mode. |
| 05 | `python -m benchmark.practice` | Prepare [public workloads](fixtures/public-workloads.json), run preflight, replay the panel and audit the new JSON in a fresh `reruns/v17-*/lab/results/` directory. |
| 06 | `python -m benchmark.compare` | Audit the working V17 receipt and compare with the same-session ablation. |

The phase diagnostic synchronizes CUDA after each phase and reports overruns when the operation finishes. It includes library imports and model loading in setup and excludes package installation. It uses the two lab warmup requests. Its times are local estimates of the organizer's untimed 300 s, 120 s and 90 s limits. Run it separately from measured practice.

The launcher validates the lab SHA-256 and root source, then extracts a clean copy. The lab runs preflight and a fresh worker for each trace. Save all output including partial runs. To review a new run again, pass its JSON path to `python -B -m benchmark.compare`. A successful rerun saves the prior JSON beside the lab and replaces the working results/practice.json. Use a disposable checkout. The packaging checks require the original V17 ZIP member. See the [checkpoint](../docs/checkpoints/v17/status.md).

The [historical V6 comparison](../research/v06/compare.py) remains available via `python -B -m benchmark.compare results/v06/practice_v6.json`.

The original organizer materials use paths relative to their starter kit. In this checkout, [prepare_inputs.py](prepare_inputs.py) reads the same fixture bytes from `benchmark/fixtures/`. Standalone notebooks and labs use their own layouts.
