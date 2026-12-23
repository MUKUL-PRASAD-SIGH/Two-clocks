# TwoClock V6 | Measured candidate, not yet promoted

**IICPC packaging update, 23 December 2026.** The [judge-facing JSON](../../../results/practice.json) is a byte-for-byte copy of the [archived V6 run](../../../results/v06/practice_v6.json). Rerunning practice replaces the working copy. The adapter and measurements remain unchanged.

The official PS1 canary arrived after this measurement. No official canary pass is claimed for V6. See the [official reference](../../../benchmark/fixtures/public-oracle.json) and [checker](../../../benchmark/check_oracle.py).

This checkpoint describes the root adapter. See the [V1–V17 history](../../history.md) for later notebooks, controls and raw runs.

**17 December 2026 · Hosted NVIDIA T4 practice run complete.** V6 was the measured candidate at this checkpoint. Keep V5 and V4 as rollback options: the public Pressure steady-gap p95 regressed against both the same-session V5 control and the archived V5 result. This public run does not establish a score on the organizer's hidden suite.

## Run and validation

- Environment: Tesla T4, PyTorch 2.12.0+cu126, Transformers 5.15.1, pinned Qwen2.5-1.5B revision `8faed761d45a263340a0528343f099c05c9a4323`, FP16.
- Preflight: 103 graph logit checks and 20 prefix-branch checks passed. The post-run diagnostic contains 12 decode probes and six fork/recompute samples at each of five prefix lengths.
- Trials: three runs each of FIFO baseline, V6 ablation and V6 optimized for both public workloads, plus six same-session V5 controls.
- The raw result passed `audit_results.py` and `compare.py`. All 7,296 emitted token positions match the archived local V1 reference; this is not an independent organizer-oracle check.
- All variants passed the public exactness and makespan guards; Pressure also passed its TTFT guard. The CPU suite passed all 30 tests.

Raw T4 evidence: [`results/v06/practice_v6.json`](../../../results/v06/practice_v6.json). The V5 comparison is documented in [`docs/checkpoints/v05/status.md`](../v05/status.md).

## Median public measurements

Times are milliseconds; memory is peak allocated MiB. V5 control is measured in the V6 session and may differ from the separately archived V5 run. Pressure steady-gap p95 is the primary Pressure metric; delayed maximum is shown as a diagnostic.

| Variant | Burst TTFT p95 | Burst max gap | Burst makespan | Burst peak MiB | Pressure TTFT p95 | Pressure steady-gap p95 | Pressure delayed max | Pressure makespan | Pressure peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO baseline | 8,171.88 | 419.21 | 11,584.54 | 3,043.64 | 12,192.90 | 425.38 | 405.95 | 13,564.38 | 3,057.87 |
| V5 control, same session | 3,456.86 | 402.12 | 6,707.57 | 3,043.87 | 6,892.53 | 153.74 | 529.59 | 8,695.66 | 3,093.71 |
| V6 ablation, no prefix reuse | 3,737.38 | 194.73 | 6,732.34 | 3,041.82 | 7,001.80 | 169.25 | 443.99 | 8,678.31 | 3,083.18 |
| V6 optimized | 3,429.00 | 197.70 | 6,621.20 | 3,042.23 | 6,881.71 | 163.78 | 449.38 | 8,551.71 | 3,083.37 |

## Decision

- V6 reduced Burst TTFT by 0.81% versus archived V5 and reduced the Burst maximum gap from 413.21 ms to 197.70 ms. Burst makespan also fell from 6,742.48 ms to 6,621.20 ms.
- Pressure TTFT and delayed maximum improved slightly versus archived V5. However, the scored Pressure steady-gap p95 rose from 159.18 ms to 163.78 ms (+2.89%); it is also 6.53% higher than the same-session V5 control. This is a material enough trade-off to keep V5 available rather than promote V6 automatically.
- Peak allocation fell from archived V5's 3,043.87 to 3,042.23 MiB on Burst and from 3,093.71 to 3,083.37 MiB on Pressure. The cache-disabled V6 arm shows the scheduling contribution separately; these public measurements do not prove the same behavior on hidden traces.
- Every exactness result is relative to the local V1 reference. Only the organizer can validate against the independent hidden oracle.

Keep the raw result unchanged. Review individual trials and hidden-suite risks before changing the preferred candidate. The participant must write the required report in their own words; this file is an engineering checkpoint, not that report.
