# TwoClock V5 | Measured public T4 results

16 December 2026. V5 is the leading candidate on the two public scoring metrics. Keep V4 as the rollback option. The stricter requirement to avoid all regressions failed. The results do not establish a hidden score.

## Run verification

The uploaded notebook matches the distributed V5 notebook byte for byte. The original practice_v5.json is archived in results/ and duplicated as practice.json for comparison. The file reports Tesla T4, torch 2.12.0+cu126, Transformers 5.15.1, pinned target revision and 103 preflight vectors. The audit verified all 18 records and 5,472 token positions across variants against the archived local V1 reference. This includes repeated measurements. The organizer oracle remains independent.

Medians across three runs. Paired V4 is the ablation with graph replay enabled. Baseline uses FIFO and eager decode.

| Metric | Baseline | Paired V4 | V5 |
| --- | ---: | ---: | ---: |
| Burst p95 first token, ms | 8228.92 | 4474.90 | 3484.90 |
| Burst makespan, ms | 11666.66 | 6596.06 | 6742.48 |
| Burst worst stream gap, ms | 388.30 | 182.80 | 413.21 |
| Burst peak allocated MiB | 3043.64 | 3052.46 | 3043.87 |
| Pressure p95 first token, ms | 12213.66 | 7002.54 | 6897.75 |
| Pressure steady worst gap, ms | 412.71 | 159.25 | 159.18 |
| Pressure delayed maximum gap, ms | 404.84 | 541.63 | 534.34 |
| Pressure makespan, ms | 13595.64 | 8738.52 | 8705.25 |
| Pressure peak allocated MiB | 3057.87 | 3104.48 | 3093.71 |

## Interpretation

- Both scored medians are below half the local FIFO medians. The public formula caps at 20 points each. Assuming the local baseline agrees with the oracle, the two public examples imply a 70/70 numerical proxy. The official result uses eight separate hidden traces. The report and live check are separate.
- Peak KV occupancy fell from 2,933 to 2,618 positions on Burst and 4,651 to 4,257 on Pressure. The observed memory savings were 8.59 and 10.77 MiB. V5 moved 45 and 4 turns per trial respectively. Each graph variant ran 276 Burst and 308 Pressure decode calls. The eager control recorded none.
- Worst Burst pauses were 415.88 ms for b6 between outputs 4 and 5, then 413.21 and 410.24 ms for b7 between outputs 2 and 3. The median was 2.26 times the paired V4 value. Burst makespan increased 2.22%. The V5 policy improved first responses at the expense of already-streaming users.
- The 0.07 ms steady-gap difference versus paired V4 is too small to establish an advantage. V5 was slower than the earlier archived V4 run on Pressure first token, steady gap and makespan. All three V5 delayed maxima were below 558 ms.
- Run python -B -m unittest -v and python -B compare.py. REVIEW flags are expected. Do not overwrite the archived raw files or publish automatically.

## Next controlled experiment

Freeze this build. In a separate candidate limit the waiting time of a donor before transferring its next turn, using only arrived state. Keep graph decode, workload, order and memory accounting fixed. Aim to reduce Burst gaps while keeping Burst p95 first token below half the paired FIFO time. This run had about 630 ms of margin, not a guarantee on other traces. Recheck held-out synthetic shapes and real T4 runs. The participant must independently write the final report.
