# V3 T4 checkpoint | 16 December 2026

The original V3 Colab download is archived as results/practice_v3.json. The historical V3 package also held these bytes under results/practice.json. That path is reserved for fresh output in V4. Keep the archive before rerunning. The notebook snapshot is in notebooks/TwoClock_v3_T4.ipynb. The V3 label denotes optimized, the same-session V2 control is ablation, and baseline is the organizer-specified FIFO policy. The previous V2 file uses optimized for V2.

## Verified medians

| Metric | Archived V2 | V2 in this session | V3 |
| --- | ---: | ---: | ---: |
| Delayed maximum gap, ms | 4356.33 | 4448.20 | 871.70 |
| Steady p95 worst gap, ms | 255.69 | 349.70 | 325.30 |
| Pressure p95 TTFT, ms | 11169.69 | 11765.71 | 11275.27 |
| Pressure makespan, ms | 13670.96 | 13925.61 | 13786.46 |
| Pressure peak allocation, MiB | 3078.02 | 3078.02 | 3095.93 |
| Burst p95 TTFT, ms | 7358.29 | 8094.08 | 8040.07 |
| Burst makespan, ms | 11746.99 | 11736.26 | 11669.33 |
| Burst peak allocation, MiB | 3043.91 | 3043.91 | 3043.91 |

## Pressure diagnostics

| Trial | V2 delayed max, ms | V3 delayed max, ms | V3 location | V3 p3 first gap, ms |
| --- | ---: | ---: | --- | ---: |
| 1 | 4538.68 | 985.05 | p1 tokens 7–8 | 913.8 |
| 2 | 4448.20 | 871.70 | p3 tokens 4–5 | 725.5 |
| 3 | 4367.90 | 834.38 | p3 tokens 4–5 | 723.8 |

Each optimized Pressure run recorded 79 deferred turns and 10 recovered chunks. Both counters were zero on Burst. The same-session V2 control also had slower steady gaps than the archived V2 run. Three trials do not establish the cause of session differences. The delayed gap improved by 80.4% relative to same-session V2. FIFO still had a smaller delayed median maximum of 386.09 ms. The 1,000 ms engineering target had only 14.95 ms of margin in trial 1.

## Decision and reproduction

Keep V3 as a candidate. The local benchmark guards passed, including exact comparison across 5,472 token positions in 18 replays. Independent hidden oracle results are unknown. The stricter project requirement to preserve every metric failed on Pressure peak allocation against both controls and on four timing medians against archived V2.

Inside the original V3 measured bundle, run python -B -m unittest -v and python -B compare.py at the root. The current V4 comparison expects V4 data. The comparison deliberately reports REVIEW when either historical or current controls outperform V3. The research simulations predate these measurements. Do not treat them as additional GPU trials.

Before another scheduling change, separately profile live KV lengths and peak allocations around prefill recovery without modifying timed trials. Repeat the paired comparison on a fresh hosted T4. Keep the raw receipts and review all three trials, including regressions. No automatic promotion or submission.
