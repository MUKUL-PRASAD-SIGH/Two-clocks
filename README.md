<a name="top"></a>

<h1 align="center"><img width="100%" src="docs/study/two-clocks.svg" alt="Drafts on Two Clocks — one GPU, four live streams. Six other streams emit tokens while s0 waits 392.24 ms."></h1>

<p align="center"><strong>Mukul Prasad</strong> · Individual entry · Algorithmic Inference &amp; LLM Theory<br>
Qwen2.5-1.5B · NVIDIA Tesla T4 · Exact greedy inference</p>

<p align="center">
  <a href="#the-missing-token"><img src="docs/study/links/mystery.svg" alt="The mystery - Trace the 392 ms pause" width="236"></a>
  <a href="#the-results"><img src="docs/study/links/results.svg" alt="Results - Compare V17 with FIFO" width="236"></a>
  <a href="#inside-the-engine"><img src="docs/study/links/engine.svg" alt="How it works - Follow a request" width="236"></a>
  <br>
  <a href="#reproduce-on-a-hosted-t4"><img src="docs/study/links/run.svg" alt="Run V17 - Set up a Colab T4" width="236"></a>
  <a href="#experiment-log"><img src="docs/study/links/versions.svg" alt="All 17 versions - Explore the experiments" width="236"></a>
  <a href="#iicpc-submission-checklist"><img src="docs/study/links/iicpc.svg" alt="IICPC checklist - Review submission tasks" width="236"></a>
</p>

## The missing token

**Token 43 appeared. Then the answer froze.**

For 392 milliseconds, the reader of stream `s0` saw nothing new. Was the GPU idle?

[The timestamps](results/v01/practice_v1.json) show six other streams getting a turn. In the second V1 Pressure replay, `s0` emitted token 43 at 9,736.98 ms. By the time it emitted token 44 at 10,129.22 ms, the GPU had delivered six tokens to other readers. The gold dots show those six deliveries. The green dots mark the pause.

A **token** can be a word, part of a word or punctuation. For a reader, there are two kinds of waiting.

| The first clock · Burst | The second clock · Pressure |
|---|---|
| **How long until I see an answer?** | **Why did my answer stop halfway through?** |
| Several prompts arrive together. Measure the wait for each first token. | Four answers are streaming when more prompts arrive. Measure the longest pause in each original stream. |

Giving existing streams priority sounds like the obvious fix. In V2, their worst-gap metric fell from **392.24 to 255.69 ms**. But one newly arrived stream waited **about 4.36 seconds** for its second token. [V3 changed who got the next turn.](docs/checkpoints/v03/results.md)

## The results

**[V17](submission.py) is the final selected engine.** Against first-in, first-out scheduling (FIFO) in the same T4 session, it reduced Burst first-token p95 by **65.7%** and Pressure steady-gap p95 by **72.5%**.

![V17 against FIFO on the two public traces](docs/study/public-comparison.svg)

<p align="center">
  <a href="results/practice.json"><img src="docs/study/links/json.svg" alt="Practice JSON" width="166"></a>
  <a href="results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip"><img src="docs/study/links/panel.svg" alt="Full run ZIP" width="166"></a>
  <a href="docs/checkpoints/v17/status.md"><img src="docs/study/links/checkpoint.svg" alt="V17 notes" width="166"></a>
  <a href="docs/track/evaluation.md"><img src="docs/study/links/scoring.svg" alt="Scoring rules" width="166"></a>
</p>

All **5,472 token positions** in the 18 judge-facing replays matched the local V1 reference. All public guards passed. The full panel includes 18 more replays of V12, V14 and V16. These numbers come from one public T4 session. Hidden-suite results remain unknown.

<details>
<summary><strong>Compare the three judge-facing variants</strong></summary>

Each row gives medians over three replays. Exactness counts whole requests across all three. Times are milliseconds. The gap column shows the maximum gap on Burst and the p95 of per-stream maximum gaps across the four steady streams on Pressure.

| Trace | Variant | Exact | First token p95 | Gap | Makespan | Peak allocated MiB |
|---|---|---:|---:|---:|---:|---:|
| Burst | FIFO | 36/36 | 8,008.76 | 421.24 | 11,376.47 | 3,043.64 |
| Burst | Ablation | 36/36 | 2,792.65 | 131.06 | 5,358.61 | 3,011.89 |
| Burst | V17 | 36/36 | 2,749.96 | 129.75 | 5,281.69 | 3,011.89 |
| Pressure | FIFO | 36/36 | 11,935.93 | 413.14 | 13,287.19 | 3,057.87 |
| Pressure | Ablation | 36/36 | 6,559.22 | 113.15 | 7,890.36 | 3,058.16 |
| Pressure | V17 | 36/36 | 6,303.10 | 113.54 | 7,869.72 | 3,072.35 |

- **p95** is the 95th percentile. Sort the values and take the item at rank `ceil(0.95 × count)`. For four steady streams this picks the largest of their four longest gaps.
- **Makespan** is the elapsed time from the first arrival to the last token across all requests.
- **Median** means the middle of the three replay measurements. Calculate each p95 inside its own replay first.

</details>

## Inside the engine

<p align="center">
  <a href="submission.py"><img src="docs/study/links/source.svg" alt="View engine" width="166"></a>
  <a href="submission.py#L929"><img src="docs/study/links/cache.svg" alt="Cache copy" width="166"></a>
  <a href="tests/"><img src="docs/study/links/tests.svg" alt="CPU tests" width="166"></a>
  <a href="research/v06/submission.py"><img src="docs/study/links/rollback.svg" alt="V6 rollback" width="166"></a>
</p>

1. [Engine.step](submission.py#L479) admits up to eight requests and queues overflow. Each trial starts with fresh state.
2. [Prefix reuse](submission.py#L156) uses only arrived prompts. V17 keeps the attention cache on the GPU and shares work within a replay.
3. [Prompt scheduling](submission.py#L299) estimates the cost of intermediate and final prompt blocks separately. The 185 ms gap target guides scheduling. A request can still exceed it.
4. [Graph decode](submission.py#L997) emits greedy tokens immediately, breaking ties with the lowest token ID and continuing through the full budget, including EOS.

<details>
<summary><strong>Factory, variants and trade-offs</strong></summary>

[make_engine](submission.py#L954) exposes the optimized and ablation variants. The practice harness also uses FIFO as a baseline.

| Arm | Scheduling and execution |
|---|---|
| baseline | FIFO with eager execution |
| ablation | Same graph backend and resident cache as V17, with expanded late recovery disabled |
| optimized | V17 with expanded late recovery enabled |

The optimized Pressure steady gap was 0.39 ms higher than the ablation. Its delayed maximum fell from 198.72 to 196.53 ms. Burst showed zero phase checks, so the 42.69 ms difference in Burst first-token p95 cannot establish a recovery benefit.

</details>

## Reproduce on a hosted T4

<p align="center">
  <a href="Notebooks/v17/TwoClock_V17_T4.ipynb"><img src="docs/study/links/notebook.svg" alt="V17 notebook" width="166"></a>
  <a href="labs/v17/TwoClock_V17_Lab.zip"><img src="docs/study/links/lab.svg" alt="V17 lab ZIP" width="166"></a>
  <a href="benchmark/README.md"><img src="docs/study/links/guide.svg" alt="Setup guide" width="166"></a>
  <a href="#verify-offline"><img src="docs/study/links/verify.svg" alt="Offline checks" width="166"></a>
</p>

**Run from the repository** for the official canary and phase checks. For a standalone public replay, open the V17 notebook or extract the V17 lab ZIP into an empty directory.

### Prepare the T4

Use a fresh Colab T4 with internet access. From the repository root, run these commands in order. Setup replaces runtime packages and removes TorchAudio. Keep assertions enabled and stop if a check fails.

```sh
python benchmark/setup_t4.py
python -m benchmark.check_adapter
python -m benchmark.check_oracle
python -m benchmark.check_phases
```

The first check uses [synthetic scores](benchmark/fixtures/adapter-canary.json) to test ties and EOS. The [official PS1 canary](benchmark/fixtures/public-oracle.json) is a small known-answer test. Baseline, ablation and optimized must each produce `[16, 13, 220, 16]` from the same 16-token prompt. The archived V17 run has no official canary result. All three modes passed in the [separate T4 repeat](docs/checkpoints/v17/status.md#t4-repeat-d60v8sto).

### Run the public benchmark

Use a disposable checkout for this step. The launcher checks that the root adapter matches the pinned source, starts the six-arm panel, then audits its JSON. It prints the output path under `reruns/v17-*/lab/results/`. Keep that directory even if a run stops early. After a successful audit it backs up the previous JSON alongside the isolated lab and replaces `results/practice.json`. The archive verification and packaging test expect the original V17 ZIP member at that path and flag fresh timings as changes.

```sh
python -m benchmark.practice
```

The organizer clarified on 21 December that setup, engine initialization and warmup have separate untimed limits of 300, 120 and 90 seconds. Each private trace gets a fresh worker, repetitions reset state, and baseline and candidate run sequentially on the same T4. Only device capacity limits memory. The reference uses the pinned FP16 stack. The archived panel lacks separate phase timings. The separate phase diagnostic measures imports and model loading, factory creation and lab warmup in fresh processes. Judge phase boundaries may differ.

<details>
<summary><strong>Pinned environment and notebook</strong></summary>

The measured stack uses half precision (FP16), PyTorch 2.12.0+cu126, Transformers 5.15.1 and [Qwen/Qwen2.5-1.5B at the pinned revision](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323). The empty [requirements.txt](requirements.txt) declares no extra dependencies. The [V17 notebook](Notebooks/v17/TwoClock_V17_T4.ipynb) carries its own source snapshot. Use the root commands above for the new official check. [Benchmark guide](benchmark/)

</details>

## Verify offline

From the repository root, use Python 3.10+ with the standard library. No model weights are needed.

```sh
python -B -m unittest -q
python -B -m research.verify_evidence
python -B -m benchmark.compare
```

The CPU suite includes the isolated V17 lab tests. Evidence verification checks file hashes, notebooks, ZIP integrity, the packaged adapter and JSON, and the full 36-trial summaries. The comparison checks the 18 judge-facing trials against local V1 and recomputes latency guards. CUDA checks require the pinned T4.

<details>
<summary><strong>Offline simulations and historical utilities</strong></summary>

For the V6 scheduling projections run `python -B -m research.replay_v6`, `python -B -m research.sensitivity_v6` and `python -B -m research.stress_v6`. Their [saved outputs](evidence/simulations/) use modeled service costs. Run `python -B -m research.compare_v3` for the archived V3 comparison. Historical utilities live under [research/](research/).

</details>

## Experiment log

**What happened after V6?** The [full history](docs/history.md) follows the changes through V17. Each later experiment runs from its own snapshot. Different sessions can produce different timings, so the strongest comparisons use controls measured together.

| Versions | Turning point |
|---|---|
| [V1–V3](docs/checkpoints/v03/results.md) | A long pause exposed the cost of giving one group of streams priority. V3 rotated service and repaid skipped turns. |
| [V4–V6](docs/checkpoints/v06/research.md) | CUDA graphs reduced repeated launch work. V6 added prefix reuse and tracked waiting time. |
| [V7–V10](evidence/sources/v10/measured/V10_STATUS.md) | Rescue one stream and the worst stall can move to another. Three V10 branches separated the scheduling changes. |
| [V11–V14](evidence/sources/v14/review/V14_MEASURED.md) | Experiments shared duplicate work, captured full prompt blocks and moved cache data between CPU and GPU. |
| [V15–V17](results/v17/public/) | A [V16 stress run](evidence/notes/runtime-log.md) ran out of GPU memory on its eighth trace. V17 kept the cache on the GPU and tested when to resume prompt work. |

**V17 reached 2,749.96 ms on Burst and 113.54 ms on Pressure.** Its ablation was slightly better on the steady gap at 113.15 ms. The separate V17 panel remains available for inspection.

<details>
<summary><strong>V17 · six variants, 36 replays and standalone reproduction</strong></summary>

<p align="center">
  <a href="docs/study/public-comparison.svg"><img src="docs/study/links/chart.svg" alt="View chart" width="166"></a>
  <a href="results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip"><img src="docs/study/links/panel.svg" alt="Full run ZIP" width="166"></a>
  <a href="research/plot_public.py"><img src="docs/study/links/plot.svg" alt="Chart source" width="166"></a>
</p>

*Each bar uses its workload’s FIFO scale.*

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

### V17 · isolated reproduction

Open the [standalone notebook](Notebooks/v17/TwoClock_V17_T4.ipynb), select a T4 and run all cells. For command-line reproduction, extract [the V17 lab](labs/v17/TwoClock_V17_Lab.zip) into an empty directory outside this checkout. Run these commands **inside the extracted lab**.

```sh
python -B -m unittest -q
python benchmark/setup_t4.py
python check_adapter.py
python benchmark17.py
```

The lab has 16 CPU tests. The last command runs the public panel. Save the complete `results/` directory, including `complete.json`, raw traces and source. Preserve interrupted attempts separately. The [lab README](evidence/sources/v17/snapshot/README.md) describes optional synthetic studies. The lab's pre-run instructions and measured ZIP serve different purposes.

V17 keeps KV on the GPU and estimates the cost of intermediate and final prompt blocks separately. The ablation disables expanded recovery on the same backend. V12, V14 and V16 are live controls. Inspect the [measured adapter](evidence/sources/v17/snapshot/submission.py) alongside the panel.

</details>

<details>
<summary>All public sessions and arms in the V1–V17 history · expand for raw links</summary>

B is Burst TTFT p95 and P is Pressure steady gap p95, both in milliseconds. Each entry uses its own session. Compare paired controls before attributing changes to an implementation.

| Version and notebook | Run or arm | B (ms) | P (ms) |
|---|---|---:|---:|
| [V1](Notebooks/v01/TwoClock_T4.ipynb) | [practice_v1](results/v01/practice_v1.json) | 7,359.86 | 392.24 |
| [V2](Notebooks/v02/TwoClock_v2_T4.ipynb) | [practice_v2](results/v02/practice_v2.json) | 7,358.29 | 255.69 |
| [V3](Notebooks/v03/TwoClock_v3_T4.ipynb) | [practice_v3](results/v03/practice_v3.json) | 8,040.07 | 325.30 |
| [V4](Notebooks/v04/TwoClock_v4_T4.ipynb) | [practice_v4](results/v04/practice_v4.json) | 4,507.13 | 153.22 |
| [V5](Notebooks/v05/TwoClock_v5_T4.ipynb) | [practice_v5](results/v05/practice_v5.json) | 3,484.90 | 159.18 |
| [V6](Notebooks/v06/TwoClock_v6_T4.ipynb) | [practice_v6](results/v06/practice_v6.json) | 3,429.00 | 163.78 |
| [V7](Notebooks/v07/TwoClock_v7_T4.ipynb) | [practice_v7](results/v07/practice_v7.json) | 3,492.96 | 156.47 |
| [V8](Notebooks/v08/TwoClock_v8_T4.ipynb) | [practice_v8](results/v08/practice_v8.json) | 3,316.70 | 143.68 |
| [V9](Notebooks/v09/TwoClock_v9_T4.ipynb) | [practice_v9](results/v09/practice_v9.json) | 3,359.43 | 139.24 |
| [V10](Notebooks/v10/TwoClock_V10A_T4.ipynb) | [practice_v10a](results/v10/practice_v10a.json) | 3,209.21 | 156.02 |
| [V10](Notebooks/v10/TwoClock_V10B_T4.ipynb) | [practice_v10b](results/v10/practice_v10b.json) | 3,106.60 | 146.93 |
| [V10](Notebooks/v10/TwoClock_V10C_T4.ipynb) | [practice_v10c](results/v10/practice_v10c.json) | 3,314.87 | 149.52 |
| [V10](Notebooks/v10/TwoClock_V10C_T4.ipynb) | [practice_v10c_repeat](results/v10/practice_v10c_repeat.json) | 3,248.13 | 138.98 |
| [V11](Notebooks/v11/TwoClock_V11_T4.ipynb) | [practice_v11](results/v11/practice_v11.json) | 3,112.67 | 134.43 |
| [V11](Notebooks/v11/TwoClock_V11_T4.ipynb) | [practice_v11_repeat](results/v11/practice_v11_repeat.json) | 3,104.40 | 133.67 |
| [V12](Notebooks/v12/TwoClock_V12_T4.ipynb) | [practice_v12](results/v12/practice_v12.json) | 2,853.81 | 114.98 |
| [V12](Notebooks/v12/TwoClock_V12_T4.ipynb) | [practice_v12_repeat](results/v12/practice_v12_repeat.json) | 2,825.70 | 113.23 |
| [V13](Notebooks/v13/TwoClock_V13_T4.ipynb) | [practice_v13](results/v13/practice_v13.json) | 2,884.65 | 118.42 |
| [V14](Notebooks/v14/TwoClock_V14_T4.ipynb) | [practice_v14](results/v14/practice_v14.json) | 2,917.31 | 116.34 |
| [V14](Notebooks/v14/TwoClock_V14_T4.ipynb) | [practice_v14_repeat](results/v14/practice_v14_repeat.json) | 2,843.99 | 117.71 |
| [V15](Notebooks/v15/TwoClock_V15_A_T4.ipynb) | [A / 61608b9](results/v15/public/V15_A_primary_130013_0_0_61608b9.zip) | 2,728.50 | 111.01 |
| [V15](Notebooks/v15/TwoClock_V15_A_T4.ipynb) | [A / d78b20b](results/v15/public/V15_A_primary_130013_0_0_d78b20b.zip) | 2,762.25 | 111.68 |
| [V15](Notebooks/v15/TwoClock_V15_All_T4.ipynb) | [A / 3a396de](results/v15/public/V15_ABC_primary_130013_0_0_3a396de.zip) | 2,815.77 | 116.29 |
| [V15](Notebooks/v15/TwoClock_V15_All_T4.ipynb) | [B / 3a396de](results/v15/public/V15_ABC_primary_130013_0_0_3a396de.zip) | 2,834.33 | 115.98 |
| [V15](Notebooks/v15/TwoClock_V15_All_T4.ipynb) | [ABfixed / 3a396de](results/v15/public/V15_ABC_primary_130013_0_0_3a396de.zip) | 2,883.63 | 115.75 |
| [V15](Notebooks/v15/TwoClock_V15_All_T4.ipynb) | [C / 3a396de](results/v15/public/V15_ABC_primary_130013_0_0_3a396de.zip) | 2,842.64 | 118.44 |
| [V16](Notebooks/v16/TwoClock_V16_T4.ipynb) | [V16 / core fd6657a](results/v16/public/V16_primary_core_416001_0_0_fd6657a.zip) | 2,880.50 | 114.50 |
| [V16](Notebooks/v16/TwoClock_V16_T4.ipynb) | [V16 / full 80fa185](results/v16/public/V16_primary_full_416001_0_0_80fa185.zip) | 2,792.56 | 113.96 |
| [V17](Notebooks/v17/TwoClock_V17_T4.ipynb) | [V17 / eowu4xc](results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip) | 2,749.96 | 113.54 |

</details>

<p align="center">
  <a href="evidence/test-logs/"><img src="docs/study/links/logs.svg" alt="CPU logs" width="166"></a>
  <a href="evidence/tables/"><img src="docs/study/links/tables.svg" alt="Replay tables" width="166"></a>
  <a href="evidence/simulations/"><img src="docs/study/links/simulation.svg" alt="Simulations" width="166"></a>
  <a href="evidence/README.md"><img src="docs/study/links/provenance.svg" alt="File origins" width="166"></a>
</p>

Additional synthetic Studies 01–09 are organized separately on the [research branch](https://github.com/MUKUL-PRASAD-SIGH/Two-clocks/tree/research/studies). They cover 16 GPU bundles and 816 trace/arm medians, from recovery and request order through selective prefill. These observations use different workloads and stay outside the IICPC practice comparison.

## IICPC submission checklist

<p align="center">
  <a href="docs/track/problem-statement.md"><img src="docs/study/links/brief.svg" alt="Track brief" width="166"></a>
  <a href="docs/track/evaluation.md"><img src="docs/study/links/scoring.svg" alt="Scoring rules" width="166"></a>
  <a href="docs/track/"><img src="docs/study/links/files.svg" alt="Track files" width="166"></a>
</p>

- [x] [README](README.md), [judge factory](submission.py) and [additional dependencies](requirements.txt) are at the root.
- [x] [Raw practice output](results/practice.json) matches the V17 run ZIP. All 18 judge-facing trials passed offline checks.
- [ ] Add the participant’s hand-typed 3–5 page `report.pdf` covering hypothesis, design, measurements, a measured change and limitation, contributions and AI assistance.
- [ ] Verify all five paths in the judged commit and reproduce from a clean checkout on the pinned Colab T4. Prepare the live mini-trace, timestamps and scheduler walkthrough.
- [ ] Resolve the general privacy rule and the [track publication instruction](docs/track/problem-statement.md) with IICPC before release. Submit the approved repository URL and full commit SHA through the event channel.

<details>
<summary><strong>How IICPC allocates 100 points</strong></summary>

| Objective | Acceptance test | IICPC points |
|---|---|---:|
| Exact greedy output | Every token matches the oracle, including tokens after EOS | 30 |
| Start new requests promptly | Minimize Burst p95 time to first token | 20 |
| Protect streams in progress | Minimize Pressure p95 of the maximum gap per steady stream | 20 |
| Explain the measured change | Reproducible runs, controlled ablation, raw evidence and participant report | 20 |
| Demonstrate the system | Fresh mini-trace, timestamps and code walkthrough | 10 |

**Target · 100 available points.** Each eligible trace reaches its latency ceiling at half the corresponding FIFO median. Both workloads require exact outputs and a makespan within 125% of FIFO. Pressure also requires first-token p95 within 125% of FIFO. The project tracks delayed-stream stalls and peak memory alongside the scored metrics. [Full operating limits and scoring rules](docs/track/)

</details>

<details>
<summary><strong>Repository map · source, notebooks, evidence and logs</strong></summary>

| Location | Contents |
|---|---|
| [Notebooks](Notebooks/) | 25 notebooks including the starter, branches, variants and independent source snapshots |
| [research](research/) | Offline scheduling studies, integrity checks and chart generation |
| [results](results/) | Raw JSON through V14 and original V15–V17 run bundles |
| [labs](labs/) | V16 and V17 source packages |
| [tests](tests/) | Active CPU tests and isolated [historical test sources](tests/archive/) |
| [evidence](evidence/) | File provenance, source excerpts, original tables, simulations and test logs |
| [docs](docs/) | Experiment history, earlier checkpoints, Blue Paper and organizer materials |
| [benchmark](benchmark/) | Organizer setup, fixtures, isolated V17 practice and audit |

</details>

## Credits and AI assistance

IICPC supplied the contract, fixtures, starter materials and setup. The implementation uses Qwen, [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE). Weights are downloaded separately. OpenAI tools assisted with code, experiments, analysis, documentation and archive organization.

<p align="center">
  <a href="#top"><img src="docs/study/links/top.svg" alt="Back to top" width="166"></a>
</p>
