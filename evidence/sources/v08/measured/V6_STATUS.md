# TwoClock V6 | Measured T4 checkpoint

17 December 2026. **Use V6 as the leading public candidate and retain V5 for comparison.** Both builds reach the public latency caps. V6 reduces the largest Burst stall by half and improves eight of nine tracked medians against the paired V5 control. The steady Pressure gap regressed. A strict no-regression requirement remains unmet. The eight hidden traces are unmeasured.

## Verification

The uploaded notebook matches the distributed V6 notebook byte for byte. The results identify Tesla T4, PyTorch 2.12.0+cu126, Transformers 5.15.1 and the pinned target revision. They record 103 graph and 20 branch logit checks. The offline audit recomputed the release times, gaps, medians and guards. All 7,296 token positions in 24 trials, including the six V5 controls, matched the archived local V1 reference. All variants passed their practice guards. The organizer's independent oracle remains the final check.

## Three-run medians

Lower is better. Times are milliseconds. The V5 control ran in the same session. The no-reuse arm uses V6 scheduling.

| Metric | FIFO | V5 control | No reuse | V6 | V6 vs V5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burst p95 first token | 8171.88 | 3456.86 | 3737.38 | 3429.00 | −0.81% |
| Burst maximum gap | 419.21 | 402.12 | 194.73 | 197.70 | −50.84% |
| Burst makespan | 11584.54 | 6707.57 | 6732.34 | 6621.20 | −1.29% |
| Burst peak MiB | 3043.64 | 3043.87 | 3041.82 | 3042.23 | −0.05% |
| Pressure p95 first token | 12192.90 | 6892.53 | 7001.80 | 6881.71 | −0.16% |
| Pressure steady gap | 425.38 | 153.74 | 169.25 | 163.78 | +6.53% |
| Pressure delayed maximum gap | 405.95 | 529.59 | 443.99 | 449.38 | −15.15% |
| Pressure makespan | 13564.38 | 8695.66 | 8678.31 | 8551.71 | −1.66% |
| Pressure peak MiB | 3057.87 | 3093.71 | 3083.18 | 3083.37 | −0.33% |

The primary metrics are 41.96% and 38.50% of FIFO respectively. Both fall below the 50% public cap threshold. The only internal stretch goal met was Burst maximum gap below 250 ms. Tiny shifts in first-token times are inconclusive over three trials. Against archived V5 the steady gap also increased, from 159.18 to 163.78 ms.

## What the controls show

Scheduling alone reduced Burst stalls to 194.73 ms while increasing first-token latency. Adding reuse cut 308.38 ms from Burst first-token time and 120.09 ms from Pressure first-token time versus that scheduling-only arm. Each optimized replay reused 512 prompt positions, across two Burst or four Pressure hits. The isolated prefix-copy medians ranged from 2.18 to 2.40 ms, compared with 44.31 to 171.12 ms for recomputation. End-to-end gains depend on actual prefix matches.

In all three Pressure trials the largest steady pause occurred between outputs 36 and 37 of s3. The measured gaps were 170.02, 163.50 and 163.78 ms. The intervening commits were p0, p3, s0, s1 and s2. The offline reconstruction reproduced every Pressure commit in order. It places an additional short-stream turn and an intermediate prefill call inside this interval. The scheduling-only arm had an even larger median gap. The evidence points to scheduling as the first place to investigate. It does not prove a single cause.

## Next controlled test

Keep this measured snapshot unchanged. In a separate build, defer the second short-stream turn when a prefill chunk is also due. Use only live queue state. Compare against unchanged V6 and V5 on the same T4, including delayed gaps and first-token timing. Never hardcode request keys, token indices or fixture labels. Treat this as a hypothesis until measured.

## Files and release

Run python -B compare.py and python -B inspect_pressure_v6.py from the project root. The audit and trace are saved as V6_AUDIT.txt and pressure_trace_v6.txt. The original JSON is archived as results/practice_v6.json and duplicated unchanged at results/practice.json. Its SHA-256 is e3fc12276cc74accb06306d35391ef98844706e1b0e97e48782d150b20e6e38c.

The participant still needs to write and type report.pdf, disclose AI assistance and resolve the repository visibility conflict with the organizer. No commit, push or publication is authorized by this checkpoint.
