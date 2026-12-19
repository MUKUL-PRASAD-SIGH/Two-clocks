# TwoClock V8 | V6 leads until proven otherwise

**V6 remains the reference.** V8 has passed offline checks. There is no V8 T4 measurement yet. No V8 score or promotion is claimed.

## Decision rule

V8 must preserve or improve every unrounded median versus both same-session controls and the best values from the previous paired V6/V7 experiment. It must strictly improve at least one metric against each of those three comparisons. A complete tie fails. All token lists must agree with the local reference, all practice guards must pass and the projection counters must reconcile. Any failed audit, missing measurement or regression leaves V6 in front. The independent judge remains the authority on hidden correctness.

| Metric | Prior ceiling, displayed rounded |
| --- | ---: |
| Burst p95 first token | 3348.64 ms |
| Burst maximum pause | 193.05 ms |
| Burst makespan | 6487.98 ms |
| Burst peak allocated | 3042.23 MiB |
| Pressure p95 first token | 6671.06 ms |
| Pressure worst steady gap | 156.47 ms |
| Pressure maximum delayed gap | 432.76 ms |
| Pressure makespan | 8324.09 ms |
| Pressure peak allocated | 3083.37 MiB |

The separate 130 ms steady gap stretch goal is still open. Peak logical KV counts are diagnostics. The promotion check uses allocated GPU MiB.

## Experiment

Open TwoClock_v8_T4.ipynb in a fresh hosted Colab T4 and select Run all. It performs 37 CPU checks, a canary, 179 full-vector comparisons, 30 timed runs and separate diagnostics. Preserve the downloaded practice_v8.json even on a performance miss. The comparison uses three runs per arm and workload. It prints V6 LEADS if the performance test fails. An exception or an incomplete run also leaves V6 in front.

The five arms are FIFO, V6, V7, V8 without exact duplicate reuse, and full V8. The last two use V7 scheduling and skip unnecessary output projections on intermediate prompt chunks. Only full V8 may retain normalized GPU hidden vectors for a waiting identical prompt with the same output length. The source emits each output immediately. The destination runs the target vocabulary projection and greedy selection on the GPU at each of its own turns. No ready token list is replayed. Partial recordings are discarded when the destination starts early. The bank belongs to one replay.

## What the evidence says

41 CPU tests passed in the repository. The 37 embedded tests exclude four historical checks. Synthetic tests exercise exact matches, early starts, different output budgets and near misses. The timing screen uses 200 seeds per public shape and cost scenario. The central synthetic scenario gives 3290.09 ms Burst first-token time, 192.98 ms worst gap and 6357.31 ms makespan. Pressure estimates of 6744.53 ms first token, 157.53 ms steady gap, 440.24 ms delayed gap and 8277.71 ms makespan miss three historical thresholds. These values cannot be substituted for T4 runs. No allocated-memory conclusion is available.

See RESEARCH.md for assumptions. Preserve V6 and V7 raw files and notebooks. No Git action, publication or submission is part of this experiment.
