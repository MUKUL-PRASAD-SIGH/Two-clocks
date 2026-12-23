<h1 align="center"><img width="100%" src="docs/study/two-clocks.svg" alt="Drafts on Two Clocks — one GPU, four live streams. Six other streams emit tokens while s0 waits 392.24 ms."></h1>

<p align="center"><strong>Mukul Prasad</strong> · Individual entry · Algorithmic Inference &amp; LLM Theory<br>
Qwen2.5-1.5B · NVIDIA Tesla T4 · Exact greedy inference</p>

<p align="center">
<a href="#the-missing-token">The mystery</a> ·
<a href="#the-results">Results</a> ·
<a href="#inside-the-engine">How it works</a> ·
<a href="#reproduce-on-a-hosted-t4">Run V6</a> ·
<a href="#experiment-log">All 17 versions</a> ·
<a href="#iicpc-submission-checklist">IICPC</a>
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

**V6 is the engine in [submission.py](submission.py).** Compared with first-in, first-out scheduling (FIFO) in the same T4 session, V6 cut the wait for the first token by **58.0%** on Burst and the worst steady-stream gap by **61.5%** on Pressure. Both numbers use the 95th percentile (p95), which highlights long waits.

![V6 cut Burst first-token p95 from 8,171.88 to 3,429.00 ms (58.0%) and Pressure steady-gap p95 from 425.38 to 163.78 ms (61.5%).](docs/study/v6-latency.svg)

[Raw practice JSON](results/practice.json) · [Archived V6 copy](results/v06/practice_v6.json) · [Paired comparison](docs/checkpoints/v06/status.md) · [Scoring rules](docs/track/evaluation.md)

**Did faster scheduling change the words?** All **7,296 token positions** across 24 replays matched the local V1 reference. All public practice checks passed. The independent judge evaluates eight hidden traces. These public measurements establish no official score.

**Why keep V5?** V6 cut the longest pause for later arrivals from 529.59 to 449.38 ms, but the original four streams paid a price. Their worst-gap metric rose from 153.74 to 163.78 ms against the same-session V5 control. [Archived V5](results/v05/practice_v5.json) measured 159.18 ms in a separate session.

<details>
<summary><strong>Read the numbers · all four variants, exactness, latency and memory</strong></summary>

Each row combines three fresh replays of 12 requests. Exact counts all 36 complete answers. Times are milliseconds. Peak is allocated GPU memory in MiB. Each pair of bars uses its own workload’s FIFO median as the scale.

| Workload | Arm | Exact | TTFT p95 | Steady gap p95 | Makespan | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| Burst | baseline | 36/36 | 8,171.88 | — | 11,584.54 | 3,043.64 |
| Burst | ablation | 36/36 | 3,737.38 | — | 6,732.34 | 3,041.82 |
| Burst | optimized | 36/36 | 3,429.00 | — | 6,621.20 | 3,042.23 |
| Burst | V5 control | 36/36 | 3,456.86 | — | 6,707.57 | 3,043.87 |
| Pressure | baseline | 36/36 | 12,192.90 | 425.38 | 13,564.38 | 3,057.87 |
| Pressure | ablation | 36/36 | 7,001.80 | 169.25 | 8,678.31 | 3,083.18 |
| Pressure | optimized | 36/36 | 6,881.71 | 163.78 | 8,551.71 | 3,083.37 |
| Pressure | V5 control | 36/36 | 6,892.53 | 153.74 | 8,695.66 | 3,093.71 |

- **TTFT** means time to first token, measured from the scheduled arrival.
- **p95** is the 95th percentile. Sort the values and take the item at rank `ceil(0.95 × count)`. For four steady streams this picks the largest of their four longest gaps.
- **Makespan** is the elapsed time from the first arrival to the last token across all requests.
- **Median** means the middle of the three replay measurements. Calculate each p95 inside its own replay first.

</details>

## Inside the engine

Imagine two people paste the same long file but ask different questions at the end. Can the second request skip reading the shared text? **Yes, up to a carefully chosen boundary.**

1. **Read the prompt.** [Prefill](submission.py#L237-L275) processes up to 128 tokens at a time. The model stores earlier attention calculations in a key–value cache, usually called **KV**.
2. **Reuse a matching start.** [Prefix matching](submission.py#L70) checks token IDs from requests that have already arrived. V6 copies complete matching blocks into a private cache. It recomputes the final prompt chunk and never copies generated answers.
3. **Choose the next turn.** [The scheduler](submission.py#L143) can favor a nearly finished request to free a slot. It also tracks how long streams have waited so an older one can regain priority.
4. **Send one token.** [Decode](submission.py#L276) uses CUDA graphs to replay repeated GPU operations with less launch work. Greedy decoding picks the highest-scoring token, breaking ties with the lowest ID. The engine sends it immediately.

**What did reuse buy?** The optimized engine reused 512 prompt tokens in each public replay. Switching reuse off while keeping the V6 scheduler raised Burst first-token p95 from 3,429.00 to 3,737.38 ms. That **308.38 ms** difference is the reason to run an *ablation*, a comparison with one mechanism disabled.

<details>
<summary><strong>Trace a request in code · factory, variants and correctness checks</strong></summary>

Start at [`make_engine(context, variant)`](submission.py#L384). Every trial starts fresh. The engine queues requests beyond the eight active slots and emits Python integers through the full output budget, even after an end-of-sequence (EOS) token.

| Arm | Scheduling and execution |
|---|---|
| baseline | FIFO eager decode, then the oldest 128-token prefill chunk |
| v5_control | Previous transfer and rotation rules, graph decode, private KV |
| ablation | V6 age-aware scheduling and graph decode, private KV |
| optimized | Same scheduler with independent copies of aligned exact prefix blocks and a recomputed final chunk |

[Preflight](benchmark/preflight.py) checks model scores before timing. [Practice](benchmark/practice.py) runs 18 required trials and six V5 controls. [Audit](benchmark/audit_results.py) checks arrivals, tokens, timing and cache accounting. [Comparison](benchmark/compare.py) checks regressions against both V5 runs.

[Read the V6 engineering log](docs/checkpoints/v06/research.md) · [Inspect the cache copy](submission.py#L368) · [Browse CPU tests](tests/)

</details>

## Reproduce on a hosted T4

Use a fresh Colab T4 with internet access. From the repository root, run these commands in order. Setup replaces runtime packages and removes TorchAudio. Keep assertions enabled and stop if a check fails.

```sh
python benchmark/setup_t4.py
python -m benchmark.check_adapter
python -m benchmark.check_oracle
```

The first check uses [synthetic scores](benchmark/fixtures/adapter-canary.json) to test ties and EOS. The [official PS1 canary](benchmark/fixtures/public-oracle.json) is a small known-answer test. Baseline, ablation and optimized must each produce `[16, 13, 220, 16]` from the same 16-token prompt. The archived V6 run predates this check. **A T4 canary result is still pending.**

**Run the public benchmark** after saving any previous rerun. This command replaces `results/practice.json`.

```sh
python -m benchmark.practice
```

Audit the new run with `python -B -m benchmark.compare`. Keep the [archived measurement](results/v06/practice_v6.json) unchanged.

<details>
<summary><strong>Pinned environment and notebook</strong></summary>

The measured stack uses half precision (FP16), PyTorch 2.12.0+cu126, Transformers 5.15.1 and [Qwen/Qwen2.5-1.5B at the pinned revision](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323). The empty [requirements.txt](requirements.txt) declares no extra dependencies. The [V6 notebook](Notebooks/v06/TwoClock_v6_T4.ipynb) carries its own source snapshot. Use the root commands above for the new official check. [Benchmark guide](benchmark/)

</details>

## Verify offline

From the repository root, use Python 3.10+ with the standard library. No model weights are needed.

```sh
python -B -m unittest -q
python -B -m research.verify_evidence
python -B -m benchmark.compare results/v06/practice_v6.json
```

The first command runs 33 root CPU tests. The second verifies file hashes, notebook structure, ZIP integrity, V17 source identity and the reported trial summaries. The last runs the V6 audit and paired comparisons, including all 7,296 token positions against the local V1 reference. These checks cannot establish CUDA equivalence on a new machine.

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

![V17 reduced Burst first-token p95 by 65.7% and Pressure steady-gap p95 by 72.5% relative to the same-session FIFO baseline.](docs/study/public-comparison.svg)

*Public practice on one T4. Each bar uses its own workload's FIFO scale. [Measured run](results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip) · [Chart source](research/plot_public.py)*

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

[CPU logs](evidence/test-logs/) · [Replay tables](evidence/tables/) · [Simulation outputs](evidence/simulations/) · [File provenance](evidence/README.md)

Additional synthetic Studies 01–09 are organized separately on the [research branch](https://github.com/MUKUL-PRASAD-SIGH/Two-clocks/tree/research/studies). They cover 16 GPU bundles and 816 trace/arm medians, from recovery and request order through selective prefill. These observations use different workloads and stay outside the IICPC practice comparison.

## IICPC submission checklist

- [x] [README](README.md), [judge factory](submission.py) and [additional dependencies](requirements.txt) are at the root.
- [x] [Raw practice output](results/practice.json) matches the V6 receipt. The 18 required trials and six additional controls passed local checks.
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
| [benchmark](benchmark/) | Organizer setup, fixtures, V6 practice, preflight and audit |

</details>

## Credits and AI assistance

IICPC supplied the contract, fixtures, starter materials and setup. The implementation uses Qwen, [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE). Weights are downloaded separately. OpenAI tools assisted with code, experiments, analysis, documentation and archive organization.
