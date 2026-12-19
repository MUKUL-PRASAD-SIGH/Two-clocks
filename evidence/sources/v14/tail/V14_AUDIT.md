# V14 on two T4 research runs
18 December 2026 · Private development notes

Run `python -B audit.py` from the extracted folder. The script regenerates the inputs and alternating run order, compares the adapter digest, verifies output IDs against the stored isolated outputs and recomputes TTFT, makespan, steady and delayed gap metrics. This is an offline audit. It does not rerun the model. The included engine files support reproduction of this audit.

## Paired findings

For each trace compare the median of four V14 runs with the median of four control runs. The summary is the median percentage change across traces with equal weight. Lower is better. Pair wins use the same repeat index. The raw files are separate experiments, with different controls.

| Metric | Challenge vs V13 | Traces improved | Seed vs V12 | Traces improved |
|---|---:|---:|---:|---:|
| First-token p95 | +0.56% |5/13| +0.01% |4/8|
| Makespan | −0.01% |7/13| +0.07% |3/8|
| Largest delayed or nonsteady gap | −18.57% |13/13| +0.02% |4/8|
| Steady worst gap p95 | +2.74% |6/13| −0.80% |1/2|
| All-gap p95 | −1.26% |10/13| −0.20% |6/8|

The challenge had 32,864 compared positions and seed 110001 had 35,232 across both arms including repetitions. Every run matched the stored isolated reference. Neither experiment includes FIFO, so neither establishes guard passage or an official score.

V14 lowered the maximum delayed gap in 50/52 paired challenge runs. Counts above 185 ms fell from 403 to 25, with 15/52 V14 runs still exceeding the threshold. Restricting to the 12 traces with a limiter intervention, the median change was −18.82% for the delayed maximum and +0.91% for TTFT. On challenge 140452 the limiter intervened without any transfers and the delayed maximum fell 11.82%. On 140000 neither mechanism fired and the gap still improved 6.65%, illustrating timing variability.

All 104 challenge runs reached their largest steady gap before any steady stream finished. These inputs give steady requests longer output budgets than delayed requests. The homogeneous recovery condition prevents the late limiter from directly protecting those early mixed-budget intervals. Differences in the steady gap alone cannot establish that the limiter caused regressions. For 140420, the worst gap occurred between tokens 9 and 10 in six of eight runs. Log per-step prefill durations, queue age and next decode order during mixed service.

The challenge generator uses 13 fixed keys. Seed 130013 changes order. Only four traces have four steady streams and all four have a positive first delayed offset. None exactly matches the official Pressure release contract. The direction on these four was favorable on delayed maximum in all four, but steady maxima worsened on three. The challenge is a selected stress test, not a random hidden-test estimate.

Seed 110001 had no V14 cuts or transfers. Random Burst TTFT was 4.60% slower in median and lost all four pairs. Random Pressure delayed maximum was about 395 ms, with 294 delayed gaps over 185 ms versus 295. These are distinct problems from the late recovery case.

## Next experiment

Freeze V12 and V14. Compare them with an early admission policy on fresh four-stream traces with one delayed arrival at offset zero, plus FIFO on the same inputs. Keep equal-budget handling fixed. Compare predicted next commit times with and without one extra prompt block. Limit consecutive deferrals and track queue age. Stratify by arrival spacing, output lengths and prefix overlap. Keep any KV-layer experiment separate. Check exactness and kit guards first, then paired steady gaps, Burst TTFT, delayed gaps and peak allocation. Repeat random Burst in a fresh session before assigning a cause.
