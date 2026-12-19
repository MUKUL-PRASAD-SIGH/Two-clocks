# TwoClock V6 | Final candidate for this round

**17 December 2026 · Awaiting the hosted T4 run.** V5 remains the last measured build. Keep its notebook and raw measurements intact. This is an engineering checkpoint for the private project.

## Run and decide

1. Open TwoClock_v6_T4.ipynb in a fresh hosted Google Colab runtime. Choose T4 GPU before selecting Run all. The notebook is self-contained. The installer changes the runtime and downloads model dependencies.
2. Expect 26 CPU tests, the CUDA canary, 103 graph comparisons and 20 cache branch comparisons. Any mismatch stops preflight. No local test establishes GPU parity.
3. The notebook runs 24 timed trials and downloads practice_v6.json. Keep the raw file even if the audit flags a regression. Upload that JSON for review. No notebook outputs or screenshots are needed.
4. Review exact sequences against the local reference before timing. Check both makespan guards and the Pressure first-token guard. Compare each V6 metric to the new V5 control and the archived run. Treat small differences over three trials cautiously.
5. Keep V5 if correctness fails, a guard fails or a meaningful regression remains unexplained. Inspect the cache-disabled arm to decide whether a slowdown follows scheduling or prefix reuse. Check the prefix microbenchmark for copy costs. Never select individual trials to hide regressions.

## Evidence available now

All 30 repository tests passed on CPU, including a temporary synthetic experiment that checks file writing, the audit, and rejection of modified tokens and cache totals. The notebook passed the 26 tests that do not need the older V3 timing archive. The source archive was unpacked and matched to the project files. Two independent batches of 10,000 paired synthetic traces were used during development. The results below use the second batch and final policy.

| Public metric | V5 measured on T4 | V6 offline estimate | Internal goal |
| --- | ---: | ---: | ---: |
| Burst p95 first token | 3,484.90 ms | 3,363.90 ms | <3,000 ms |
| Burst maximum gap | 413.21 ms | 198.21 ms | <250 ms |
| Burst makespan | 6,742.48 ms | 6,593.23 ms | Preserve |
| Pressure p95 first token | 6,897.75 ms | 6,875.67 ms | <6,000 ms |
| Pressure steady gap | 159.18 ms | 159.18 ms | <130 ms |
| Pressure delayed maximum gap | 534.34 ms | 464.97 ms | <400 ms |
| Pressure makespan | 8,705.25 ms | 8,546.78 ms | Preserve |

The V6 column reorders V5 service intervals and assumes a 1 ms copy. It cannot establish a GPU improvement. The Pressure steady gap had no clear benefit in the timing sweep. Mixed-budget synthetic Pressure showed a small median gap increase. Equal-budget Pressure showed higher median first-token latency. On synthetic inputs, peak logical occupancy often increased. Actual peak allocated GPU memory needs measurement.

## What changed

- Reuse the longest eligible exact prompt prefix available from an active decoder when there is no reservation. Retain at most 512 positions in total for already arrived requests when a source completes. Never reuse across replays. Always run the destination’s last prompt chunk on the target.
- Give old decoders priority under equal-budget contention. Limit the special decode loop to six synchronous commits per step. In mixed rounds, allow one additional short stream when it has waited at least 12 model calls.
- Preserve the measured V5 graph operations, model, precision and 128-token boundaries. Baseline, V6 without reuse, full V6 and a separate V5 policy control share one runtime.
- Retain all 18 required trials under workloads and six extra V5 trials under v5_control. Compare 7,296 emitted token positions including repeats. A match with local V1 is a regression check. Only the organizer has the independent scoring oracle.

## Remaining release work

The official suite uses eight hidden traces. The public measurements cannot establish an official score. Generate results/practice.json on the required T4. The participant must write and type report.pdf and disclose AI assistance. Keep the repository private pending clarification of the event’s conflicting visibility instructions. Each commit and push requires separate approval.
