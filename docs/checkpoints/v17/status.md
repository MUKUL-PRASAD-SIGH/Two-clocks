# V17 | Final selected submission

On 24 December 2026 the owner selected V17. The [root adapter](../../../submission.py) matches both copies in the [public run ZIP](../../../results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip) and the [lab](../../../labs/v17/TwoClock_V17_Lab.zip). The [judge receipt](../../../results/practice.json) is the unchanged results/practice.json member of that run. Seed 170001 covers two public traces in one T4 session. No hidden score is available.

## Evidence

The 18 judge-facing replays include FIFO, optimized and ablation. Each matched 36/36 complete requests per workload over three repeats. The six-arm panel adds V12, V14 and V16. All reported public guards passed. The recorded preflight counts are 18 block, 103 graph, 20 prefix and 24 silent checks. The lab compared isolated greedy output with a local V1 reference. The separate T4 repeat below records the official four-token canary.

| Median metric | FIFO | V17 ablation | V17 |
|---|---:|---:|---:|
| Burst first-token p95, ms | 8,008.76 | 2,792.65 | 2,749.96 |
| Burst makespan, ms | 11,376.47 | 5,358.61 | 5,281.69 |
| Burst peak allocated, MiB | 3,043.64 | 3,011.89 | 3,011.89 |
| Pressure first-token p95, ms | 11,935.93 | 6,559.22 | 6,303.10 |
| Pressure steady-gap p95, ms | 413.14 | 113.15 | 113.54 |
| Pressure delayed maximum, ms | 372.81 | 198.72 | 196.53 |
| Pressure makespan, ms | 13,287.19 | 7,890.36 | 7,869.72 |
| Pressure peak allocated, MiB | 3,057.87 | 3,058.16 | 3,072.35 |

The factory inherits the V14 policy configuration and enables expanded late recovery only for optimized. Both variants use resident KV and the same graph backend. The ablation had a slightly shorter Pressure steady gap. Burst had zero phase checks. The public evidence cannot isolate a recovery benefit there.

## Judging checks

The 21 December organizer reply specifies a fresh worker per private trace, resets between repeats, sequential baseline and candidate on one T4 and pinned FP16 references. The V17 lab uses an isolated worker per trace and fresh engines after warmup. Peak allocated memory during replay excludes some device allocations and setup peaks. The T4 capacity is the only stated memory limit.

Follow the [T4 runbook](../../../benchmark/README.md). The archive lacks separate setup, initialization and warmup times. The local diagnostic checks 300, 120 and 90 seconds respectively. Judge phase boundaries and cold download times may differ. The participant report, clean judged checkout verification and publication-rule clarification remain open. Keep the [V6 rollback](../../../research/v06/submission.py) and all historical receipts intact.

## T4 repeat d60v8sto

The separate Colab upload matched the selected adapter byte for byte. The synthetic adapter check passed. Baseline, ablation and optimized each returned [16, 13, 220, 16] for the official PS1 canary. Each phase ran within its local limit. Setup includes imports and model loading after the canary, which may have populated the download cache. Package installation is separate.

| Mode | Setup (300 s) | Initialization (120 s) | Warmup (90 s) |
|---|---:|---:|---:|
| Optimized | 14.489 | 0.604 | 0.282 |
| Ablation | 11.990 | 0.575 | 0.257 |
| Baseline | 12.286 | 0.000 (rounded) | 0.737 |

All 10,944 token positions across 36 replays matched local V1. The 18 judge-facing trials passed the callback audit. Burst first-token p95 was 2,822.56 ms against FIFO 8,030.49 ms. Pressure steady-gap p95 was 117.07 ms against FIFO 423.30 ms. The optimized gap was 0.518 ms lower than ablation here and 0.391 ms higher in the original session. The direction varied across sessions.

Local repeat ZIP SHA-256 `e2778082b2947b1f73edfee70998413dcc4b137ac4edb7a5c02040a12f5085ed`. The repeat is stored outside the judged files. The original judge JSON remains unchanged.
