# Drafts on Two Clocks · Research

**Mukul Prasad** · [Studies 01–09](studies/) · [All trace and arm medians](studies/medians.csv) · [File hashes](studies/inventory.csv)

This branch extends the V17 experiments with synthetic workloads. For the IICPC adapter and official practice paths, use `main`. The V1–V17 archive below provides the starting point for these studies.


**IICPC Winter AI Hackathon 2026**  ·  Algorithmic Inference & LLM Theory  ·  **Mukul Prasad**

[Problem and targets](docs/track/) · [V1–V17 journey](docs/history.md) · [Reproduce](#reproduce-on-a-hosted-t4) · [Raw evidence](results/) · [Verification](#verify-offline)

**How quickly can one GPU start a new answer while keeping four existing answers moving?** This project studies exact greedy inference with Qwen2.5-1.5B on one NVIDIA T4. Across 17 versions, it tests how prompt scheduling, CUDA graphs and key–value cache management affect the two delays users notice.

![V17 reduced Burst first-token p95 by 65.7% and Pressure steady-gap p95 by 72.5% relative to the same-session FIFO baseline.](docs/study/public-comparison.svg)

*Public practice on one T4. Each bar uses its own workload's FIFO scale. [Measured run](results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip) · [Chart source](research/plot_public.py)*

## Why this problem

In a shared coding assistant, one developer might submit a long source file while several others are reading streamed suggestions. A large prompt can interrupt all of those streams. Giving every available turn to the streams can leave the new request waiting.

**Drafts on Two Clocks** makes that decision measurable under a fixed hardware budget. Exact token agreement holds the output constant. A controlled ablation can then show whether a scheduling decision helped, where it shifted delay and what it cost in memory.

The same trade-off arises in document assistants and multi-user chat. The public traces isolate inference time. A deployment study would also need request distributions, network latency and sustained-load measurements.

## Research targets

| Objective | Acceptance test | IICPC points |
|---|---|---:|
| Exact greedy output | Every token matches the oracle, including tokens after EOS | 30 |
| Start new requests promptly | Minimize Burst p95 time to first token | 20 |
| Protect streams in progress | Minimize Pressure p95 of the maximum gap per steady stream | 20 |
| Explain the measured change | Reproducible runs, controlled ablation, raw evidence and participant report | 20 |
| Demonstrate the system | Fresh mini-trace, timestamps and code walkthrough | 10 |

**Target · 100 available points.** Each eligible trace reaches its latency ceiling at half the corresponding FIFO median. Both workloads require exact outputs and a makespan within 125% of FIFO. Pressure also requires first-token p95 within 125% of FIFO. The project tracks delayed-stream stalls and peak memory alongside the scored metrics. [Full operating limits and scoring rules](docs/track/)

| Choose a starting point | Implementation | Evidence |
|---|---|---|
| Latest measured experiment · V17 | [Standalone notebook](Notebooks/v17/TwoClock_V17_T4.ipynb) · [Source package](labs/v17/TwoClock_V17_Lab.zip) | [Public panel](results/v17/public/) |
| Root judge adapter · V6 | [Factory](submission.py) · [Practice driver](benchmark/practice.py) | [Audit and decision](docs/checkpoints/v06/status.md) |
| Earlier alternatives · V4 and V5 | [V4 notebooks](Notebooks/v04/) · [V5 notebook](Notebooks/v05/) | [V4 checkpoint](docs/checkpoints/v04/status.md) · [V5 checkpoint](docs/checkpoints/v05/status.md) |

The root adapter remains V6. V17 is a separate experiment pending a final selection.

## What the latest run shows

One public Tesla T4 session, seed 170001. Each of six arms ran three times on each of two workloads. All 36 recorded exact fractions were 1.0 and all 12 arm/workload summaries passed the public guards. These are local measurements. Hidden traces, the organizer's oracle and judge communication overhead remain unverified.

| Same-session arm | Burst TTFT p95 (ms) | Pressure steady gap p95 (ms) | Pressure delayed max (ms) | Pressure peak (MiB) |
|---|---:|---:|---:|---:|
| FIFO | 8,008.76 | 413.14 | 372.81 | 3,057.87 |
| V12 | 2,807.86 | 114.44 | 197.92 | 3,058.16 |
| V14 | 2,808.13 | 115.71 | 176.61 | 3,051.08 |
| V16 | 2,781.91 | 114.29 | 177.95 | 3,051.08 |
| V17 ablation | 2,792.65 | 113.15 | 198.72 | 3,058.16 |
| **V17** | **2,749.96** | **113.54** | **196.53** | **3,072.35** |

V17 had the lowest Burst first-token delay. Its ablation had a slightly shorter steady gap. V14 and V16 kept delayed gaps and peak Pressure allocation lower. The V17 median makespan was **5,281.69 ms** on Burst and **7,869.72 ms** on Pressure. Pressure TTFT p95 was **6,303.10 ms**. Burst maximum gap was **129.75 ms**, with **3,011.89 MiB** peak allocated.

TTFT measures time from arrival to first token. Pressure takes each steady stream's longest consecutive gap, then the nearest-rank 95th percentile across streams. Delayed max covers the other streams. The table reports medians across replays. See the [evaluation rules](docs/track/evaluation.md) and the run's `results/trials.csv` and `results/medians.csv`.

## Follow the experiments

| Versions | Question | Evidence |
|---|---|---|
| V1–V3 | Can rotating service prevent starvation while admitting new work? | [Quotas, pacing and repayment](docs/checkpoints/v03/results.md) |
| V4–V6 | How much time can graph capture, early release and prefix reuse save? | [V6 engineering record](docs/checkpoints/v06/research.md) |
| V7–V10 | Does rescuing one stream move the stall elsewhere? | [V10 branch measurements](evidence/sources/v10/measured/V10_STATUS.md) |
| V11–V14 | When do shared execution, prompt graphs and KV transfers help? | [V14 paired review](evidence/sources/v14/review/V14_MEASURED.md) |
| V15–V17 | Which scheduling changes survive controls, new traces and GPU memory limits? | [V15 runs](results/v15/) · [V16 runs](results/v16/) · [V17 runs](results/v17/) |

The [complete history](docs/history.md) links individual notebooks, repeat downloads and control panels. The [original Blue Paper](docs/study/TwoClock_Blue_Paper.html) is an archived HTML study. Download and open it locally. The study and its original tables predate some files in this checkout.

## Verify offline

From the repository root, use Python 3.10+ with the standard library. No model weights are needed.

```sh
python -B -m unittest -q
python -B -m research.verify_evidence
python -B -m benchmark.compare results/v06/practice_v6.json
```

The first command runs 30 root CPU tests. The second verifies file hashes, notebook structure, ZIP integrity, V17 source identity and the reported trial summaries. The last runs the V6 audit and paired comparisons, including all 7,296 token positions against the local V1 reference. These checks cannot establish CUDA equivalence on a new machine.

For the V6 scheduling projections run `python -B -m research.replay_v6`, `python -B -m research.sensitivity_v6` and `python -B -m research.stress_v6`. Their [saved outputs](evidence/simulations/) use modeled service costs. Run `python -B -m research.compare_v3` for the archived V3 comparison. Historical utilities live under [research/](research/).

## Reproduce on a hosted T4

Use a fresh, disposable Colab T4 session with internet access. Setup replaces runtime packages and removes torchaudio. The measured stack uses FP16, PyTorch 2.12.0+cu126, Transformers 5.15.1 and [Qwen/Qwen2.5-1.5B at the pinned revision](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323). Keep assertions enabled.

### V17 · latest experiment

Open the [standalone notebook](Notebooks/v17/TwoClock_V17_T4.ipynb), select a T4 and run all cells. For command-line reproduction, extract [the V17 lab](labs/v17/TwoClock_V17_Lab.zip) into an empty directory outside this checkout. Run these commands **inside the extracted lab**.

```sh
python -B -m unittest -q
python benchmark/setup_t4.py
python check_adapter.py
python benchmark17.py
```

The lab has 16 CPU tests. The last command runs the public panel. Save the complete `results/` directory, including `complete.json`, raw traces and source. Preserve interrupted attempts separately. The [lab README](evidence/sources/v17/snapshot/README.md) describes optional synthetic studies. The lab's pre-run instructions and measured ZIP serve different purposes.

V17 keeps KV on the GPU and estimates the cost of intermediate and final prompt blocks separately. The ablation disables expanded recovery on the same backend. V12, V14 and V16 are live controls. Inspect the [measured adapter](evidence/sources/v17/snapshot/submission.py) alongside the panel.

### V6 · root adapter

Use the [V6 notebook](Notebooks/v06/TwoClock_v6_T4.ipynb) or a separate clean checkout. Run `python benchmark/setup_t4.py` and `python -m benchmark.check_adapter` once. The reproduction command is **`python -m benchmark.practice`**. Validate the new working file with `python -m benchmark.compare`. Preserve each run before rerunning. The working path `results/practice.json` is generated locally. Never overwrite [archived V6](results/v06/practice_v6.json).

The judge enters through `submission.make_engine(context, variant)`. Each replay creates fresh state, queues overflow above eight active requests and emits Python integers immediately through the full budget, including EOS. Only arrived prompts are eligible for reuse.

| Arm | Scheduling and execution |
|---|---|
| baseline | FIFO eager decode, then the oldest 128-token prefill chunk |
| v5_control | Previous transfer and rotation rules, graph decode, private KV |
| ablation | V6 age-aware scheduling and graph decode, private KV |
| optimized | Same scheduler with independent copies of aligned exact prefix blocks and a recomputed final chunk |

[Preflight](benchmark/preflight.py) checks graph and prefix logits. [Practice](benchmark/practice.py) records 18 required replays and six controls. [Audit](benchmark/audit_results.py) checks arrivals, output tokens, timing and cache accounting. [Comparison](benchmark/compare.py) reports regressions against live and archived V5. V6 Pressure steady gap p95 reached 163.78 ms versus archived V5's 159.18 ms.

## Repository map

| Location | Contents |
|---|---|
| [Notebooks](Notebooks/) | 25 notebooks including the starter, branches, variants and independent source snapshots |
| [research](research/) | Offline scheduling studies, integrity checks and chart generation |
| [results](results/) | Raw JSON through V14 and original V15–V17 run bundles |
| [labs](labs/) | V16 and V17 source packages |
| [tests](tests/) | Active CPU tests and isolated [historical test sources](tests/archive/) |
| [evidence](evidence/) | File provenance, source excerpts, original tables, simulations and test logs |
| [docs](docs/) | Experiment history, earlier checkpoints, Blue Paper and organizer materials |
| [benchmark](benchmark/) | Organizer setup, fixtures, V6 practice, preflight and audit |

## Credits and release status

IICPC supplied the contract, fixtures, starter materials and setup. The implementation uses Qwen, [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE). Weights are downloaded separately. OpenAI tools assisted with code, experiments, analysis, documentation and archive organization.

**Contributor** · Mukul Prasad, individual participant. The participant-written `report.pdf` remains outstanding. Check organizer guidance on visibility and redistribution, verify the required lowercase submission paths on Linux, and run a clean pinned-runtime check before release.
