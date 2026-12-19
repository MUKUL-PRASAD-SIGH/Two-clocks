# TwoClock V10-C retest | 18 December 2026

**Build V11 from V10-C. Keep V8 as the release candidate under the existing internal rule.** C improved all nine medians against its paired V8 in both T4 runs. It also improved all nine against archived V8 on the repeat. C passed 5/9 stricter comparisons in the first run and 8/9 in the second. Every recorded run counts. The additional Pressure gap limits use the better of archived and paired V9 alongside both V8 controls. These are project targets. Public data cannot establish the hidden score.

| Median across three trials, lower is better | C first | C repeat | V8 in repeat | Repeat limit | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Burst TTFT p95 (ms) | 3314.873 | 3248.132 | 3275.942 | 3275.942 | Pass |
| Burst max gap (ms) | 168.693 | 163.184 | 212.814 | 183.580 | Pass |
| Burst makespan (ms) | 6172.633 | 6034.193 | 6216.863 | 6091.518 | Pass |
| Burst peak (MiB) | 3027.538 | 3027.538 | 3027.948 | 3027.948 | Pass |
| Pressure TTFT p95 (ms) | 6808.223 | 6488.094 | 6544.753 | 6544.753 | Pass |
| Pressure steady p95 (ms) | 149.518 | 138.981 | 146.462 | 139.236 | Pass |
| Pressure delayed max (ms) | 258.908 | 262.846 | 430.578 | 247.073 | Miss |
| Pressure makespan (ms) | 8594.972 | 8178.632 | 8232.499 | 8232.499 | Pass |
| Pressure peak (MiB) | 3083.264 | 3083.264 | 3083.373 | 3083.373 | Pass |

The delayed gap fell 38.96% versus paired V8 but exceeded paired V9 by 15.77 ms (6.38%). It rose 3.94 ms from the first C run. The repeat's steady gaps were 138.981, 128.995 and 143.454 ms. Only one fell below the optional 130 ms goal. The two primary medians were 40.85% and 31.40% of FIFO.

## What to test next

The two C records have distinct timestamps. Both passed the local accuracy and timing checks, with 18,240 token positions across all arms agreeing with the archived V1 output. These files cannot establish separate GPU sessions or organizer acceptance. Confirm eligibility of the generated-feature path before submission and preserve the KV-only control.

In all six paired Pressure trials, C and V9 emitted the same sequence of 320 request IDs. C recorded zero fairness redirects. The three repeat maxima occurred at p1 tokens 2–3, p1 tokens 12–13 and p0 tokens 11–12 respectively. The first interval determined the C median. The same interval in V9 trial one lasted 243.556 ms. Commit times alone cannot distinguish silent prefill, decode and host overhead.

Keep the Burst path fixed. In a separate diagnostic run, measure time by operation during long gaps for all delayed streams. Compare paired runs with the same input and vary only one scheduling choice at a time. Keep diagnostics out of the timed evaluation and avoid request-specific logic. Repeat the unchanged nine checks on any V11 candidate.

## Reproduce the retest

Run the following in the extracted repository. The first command audits all four raw files. The second reconstructs Pressure intervals from callback timestamps.

```sh
python -B rank_v10.py results/practice_v10a.json results/practice_v10b.json results/practice_v10c.json results/practice_v10c_repeat.json
python -B inspect_pressure.py
```

See V10_REPEAT_AUDIT.txt for both outputs. The original three-run comparison below is preserved for history. Its proposed C rerun is complete.

---

# Initial V10 comparison before the retest

18 December 2026 · Three uploaded Tesla T4 sessions, one per candidate

**Keep V8 as the incumbent. Retest C first.** C improved all nine metrics against its same-session V8 control. B recorded the fastest absolute Burst timings. No candidate cleared every internal condition. Three timed repetitions per arm within one file do not establish cross-session reproducibility.

| Median, lower is better | Archived V8 | A | B | C | V8 paired with C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burst TTFT ms | 3316.70 | 3209.21 | 3106.60 | 3314.87 | 3445.66 |
| Burst maximum gap ms | 183.58 | 193.35 | 165.34 | 168.69 | 192.73 |
| Burst makespan ms | 6091.52 | 6038.86 | 5991.83 | 6172.63 | 6275.49 |
| Burst MiB | 3027.948 | 3028.112 | 3028.030 | 3027.538 | 3027.948 |
| Pressure TTFT ms | 6579.50 | 6879.59 | 6556.02 | 6808.22 | 6950.52 |
| Pressure steady gap ms | 143.68 | 156.02 | 146.93 | 149.52 | 177.15 |
| Pressure delayed gap ms | 422.12 | 457.80 | 407.46 | 258.91 | 486.55 |
| Pressure makespan ms | 8264.04 | 8587.98 | 8223.76 | 8594.97 | 8617.37 |
| Pressure MiB | 3083.373 | 3083.291 | 3083.373 | 3083.264 | 3083.373 |
| Strict checks passed | — | 3/9 | 5/9 | 5/9 | — |

## Evidence

The audit verified 90 timed trials and 27,360 token positions against the local archived reference, plus equality with the fresh isolated reference in each file. The three records report the pinned T4 environment and 179 preflight checks each. Each candidate met both half-FIFO public primary thresholds and the practice timing guards. The hidden score is unknown.

- A activated one early release per Pressure trial. Its Pressure memory fell by 84 KiB versus live V8. Six metrics missed the stricter gate.
- B reduced Burst TTFT by 4.75%, maximum gap by 9.99% and makespan by 0.89% versus paired V8. The b2 count between b3's first two commits was one in each trial. B missed Burst memory by 84 KiB, Pressure makespan by 30.50 ms, steady gap by 15.64 ms and delayed gap by 168.39 ms. The two gap ceilings came from paired V9. B's Pressure callback order matched paired V8 in all three runs.
- C reduced the Burst maximum gap by 12.47%, steady gap by 15.60% and delayed gap by 46.79% versus its paired V8. It missed archived V8 Burst makespan by 81.12 ms, Pressure TTFT by 228.72 ms and Pressure makespan by 330.93 ms. Its steady median missed paired V9 by 17.66 ms. Its three steady maxima were 130.064, 149.518 and 151.347 ms. The first trial came close to the optional 130 ms goal. The median decides.
- C had 23 exchanges, four early release turns and zero fairness redirects on every Pressure trial. Its Pressure callback order matched V9 at all 320 positions in each corresponding trial. This does not prove identical kernel timings or prefill order. The timing difference cannot by itself establish that the fairness policy caused the steady-gap miss.

B's FIFO Burst TTFT was 8061.26 ms and C's was 9211.32 ms. Direct cross-session rankings are descriptive. Repeating C in another idle T4 session is the most informative next test. Preserve all runs. A repeat cannot erase earlier misses under the current selection rule. Do not combine B's best Burst numbers and C's Pressure numbers into a fictitious run. Keep the experimental generated-feature path subject to organizer clarification.

## Reproduction

Run `python -B rank_v10.py results/practice_v10a.json results/practice_v10b.json results/practice_v10c.json` from this archive. See V10_AUDIT.txt for the complete comparison. The three original downloads are preserved. No winner was copied to results/practice.json.
