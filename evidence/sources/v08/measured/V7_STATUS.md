# TwoClock V7 | Measured T4 checkpoint

**V7 leads on Pressure. Retain V6 as the comparison build.** The 130 ms steady-gap target and the strict no-regression goal remain unmet. Both builds reach the public latency caps. The hidden score is unknown.

The uploaded run reports Tesla T4, torch 2.12.0+cu126, Transformers 5.15.1, the pinned revision and 123 preflight comparisons. All 7,296 emitted positions across 24 trials agree with the archived local reference. All variants passed their practice guards. The independent oracle is held by the organizer.

## Medians of three trials

All times in milliseconds. V5 and V6 are controls measured in this same session. Lower is better.

| Metric | FIFO | V5 | V6 | V7 | Change vs V6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pressure steady gap | 398.01 | 166.99 | 167.74 | 156.47 | −6.72% |
| Pressure delayed maximum gap | 398.49 | 528.59 | 479.98 | 432.76 | −9.84% |
| Pressure p95 first token | 12524.07 | 6890.82 | 6817.98 | 6671.06 | −2.15% |
| Pressure makespan | 14180.13 | 8651.07 | 8501.60 | 8324.09 | −2.09% |
| Pressure peak MiB | 3057.87 | 3093.71 | 3083.37 | 3083.37 | unchanged |
| Burst p95 first token | 8412.43 | 3545.34 | 3348.64 | 3492.96 | +4.31% |
| Burst maximum gap | 390.11 | 410.13 | 193.05 | 209.07 | +8.30% |
| Burst makespan | 11961.42 | 6858.39 | 6487.98 | 6732.98 | +3.78% |
| Burst peak MiB | 3043.64 | 3043.87 | 3042.23 | 3042.23 | unchanged |

## Trace evidence

V7 postponed prefill once in every Pressure trial. The s3 interval from token 36 to 37 fell from 173.02, 165.06 and 163.10 ms in V6 to 127.76, 127.62 and 124.57 ms in V7. The remaining maxima occurred on s0 after outputs 18, 21 and 42. The three V7 maxima were 173.43, 145.98 and 156.47 ms. No whole trial met 130 ms. The earlier 152.77 ms projection underestimated the measured median by 3.70 ms.

The rule never fired on Burst. Within each of three paired rounds V6 and V7 emitted exactly the same sequence of request keys. All three V7 Burst first-token times were slower. The timing difference is real in this sample but the evidence does not identify its cause. Repeat with counterbalanced ordering on a fresh T4 before switching globally. For further Pressure work, profile durations between commits across all streams. Never use fixture IDs or known token positions in scheduling.

## Reproduction

Run python -B compare.py and python -B inspect_v7.py. See V7_AUDIT.txt and trace_v7.txt. Both results/practice.json and results/practice_v7.json contain the unchanged upload with SHA-256 d4969b00f37018a85e99eeedf9268efd012c5d18bf398b45cee2c18773aaae36. Preserve both before running another experiment. The participant-authored report and final release remain outstanding.
