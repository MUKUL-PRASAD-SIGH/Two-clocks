# TwoClock V8 | Measured T4 checkpoint

**V8 leads the public comparison.** All nine medians passed the unrounded thresholds. Eight improved and Pressure memory tied. V6 remains the fallback. The independent hidden evaluation and organizer acceptance of duplicate feature reuse remain unresolved.

## Measured medians

Each row compares three trials per arm. The ceiling is the minimum of both current controls and the corresponding V6 and V7 medians in the previous paired experiment. Values below are rounded for display.

| Metric | Paired V6 | Paired V7 | Strict ceiling | V8 | Reduction vs ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burst first token, ms | 3334.13 | 3383.31 | 3334.13 | 3316.70 | 0.52% |
| Burst maximum gap, ms | 189.34 | 196.77 | 189.34 | 183.58 | 3.04% |
| Burst makespan, ms | 6581.14 | 6602.44 | 6487.98 | 6091.52 | 6.11% |
| Burst peak MiB | 3042.42 | 3042.23 | 3042.23 | 3027.95 | 0.47% |
| Pressure first token, ms | 6839.02 | 6830.26 | 6671.06 | 6579.50 | 1.37% |
| Pressure steady gap, ms | 170.50 | 147.94 | 147.94 | 143.68 | 2.88% |
| Pressure delayed maximum gap, ms | 479.73 | 464.03 | 432.76 | 422.12 | 2.46% |
| Pressure makespan, ms | 8478.06 | 8481.95 | 8324.09 | 8264.04 | 0.72% |
| Pressure peak MiB | 3083.37 | 3083.37 | 3083.37 | 3083.37 | Tie |

## Audit

The upload reports a Tesla T4 on the pinned stack and 179 full-vector comparisons. The 30 trials across five arms matched 9,120 positions against the local V1 reference and passed all practice guards. Burst first-token latency was 41.36% of FIFO. Pressure steady gap was 40.05% of FIFO. Both are within the public latency caps. The three V8 steady gaps were 159.33, 142.80 and 143.68 ms. Each maximum occurred on s0, after token 17, 11 and 13 respectively. The separate 130 ms target remains unmet.

V8 skipped 14 intermediate vocabulary projections in each Burst run and 36 in each Pressure run. In every Burst trial one identical 512-token prompt used 24 fresh GPU projections from retained features. This path never ran in Pressure. Burst makespan with duplicate reuse disabled was 6687.11 ms. On Pressure the ablation recorded a shorter delayed gap of 416.78 ms than the full build's 422.12 ms. Three runs give limited evidence about small differences. The no-regression rule compares V6 and V7, not the diagnostic ablation.

## Retention and reproduction

Run python -B compare.py and python -B inspect_v8.py to reproduce V8_AUDIT.txt and V8_CHECK.txt. The first validates all arms. The second independently recomputes the comparison from timestamps. The upload is unchanged in results/practice_v8.json and results/practice.json. Preserve both before rerunning. SHA-256 is d6dee4cf592667d22ee82c0c53086b280053f03044b541a5b8af468260af1b0c.

Keep this build private. Confirm whether the organizer accepts same-replay reuse of normalized hidden vectors for identical greedy continuations before selecting that path for submission. The participant must write the report. No Git action or publication is included in this checkpoint.
