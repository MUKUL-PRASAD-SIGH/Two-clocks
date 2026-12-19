# TwoClock V14 | Limiting prefill while streams are waiting

Private engineering notes · 18 December 2026

**Decision.** Run V14 against the frozen V12 and V13 adapters. Keep the V12 development reference until T4 evidence supports changing it. All V14 figures below come from CPU simulation. No V14 T4 result or organizer score exists here.

## Why change the schedule

In the V13 receipt, the worst delayed gap occurred between the second and third tokens of the same stream in all three Pressure trials. Its median was 231.102 ms versus 182.383 ms for paired V12. The first intervening callback took 179–181 ms. The V13 GPU-only control still reached 227.329 ms. This made consecutive prompt work the first hypothesis to test. The evidence cannot identify GPU kernel cost from callbacks alone.

V13's Pressure first-token median was 6,569.750 ms, 292.187 ms faster than live V12 but 179.461 ms slower than the original target. V13's measured peak of 3,051.131 MiB cleared the earlier 3,057.870 MiB ceiling. Its staged cache reserved 45.5 MiB of pinned host RAM. Keep GPU and host costs visible.

## Decision implemented in submission.py

V14 keeps V13's admission forecast, transferable idle KV cache and 128-token model boundaries. After a qualifying homogeneous recovery has begun, before it spends prefill credit, it considers each decoding owner in service order. For owner i with one-based rank i, compute

    available_i = 185 ms − age since last callback − i × estimated decode cost
    room = minimum available_i − 6 ms
    allowed = min(proposed, max(1, floor(room / estimated block cost)))

The reserve allows for a transfer or host variability. Costs start at 24 ms per decode and 28 ms per prompt block. Decode estimates update after completed calls, with weight 0.20 on the newest measurement. Block estimates use weight 0.25 on completed multi-block runs. An asynchronous silent block alone cannot provide a complete host timing. Both estimates are bounded. A zero allocation from the memory policy remains zero. If no whole block fits, one block can still run to ensure progress. This makes 185 ms a soft scheduling target. It does not cap every gap or include an extra guarantee for double service, new arrivals or GPU stalls.

The three new counters track shortened runs, withheld blocks and decisions where even one estimated block would not fit. A withheld block keeps its credit. Only actual work consumes it. The adapter uses no request labels or future inputs for this decision. The notebook includes V12 and V13 byte-for-byte from their measured sources.

## What the simulations support

A nine-value sweep from 150 to 220 ms used 24 timing seeds per value on three profiles. The 185 ms choice kept the delayed gap near the lower plateau while retaining more first-token progress than 180 ms on the V13 profile. It is an engineering choice. Other budgets were competitive. See sweep14.csv.

The following separate timing seeds used 40 repetitions per profile, 5% simulated jitter and a nominal 2 ms per direction for a 768-token KV transfer. Transfer time scales with positions. Each row contains simulated medians in ms.

| Cost profile | Policy | First token p95 | Delayed maximum | Steady gap | Makespan |
|---|---|---:|---:|---:|---:|
| V12 first | V12 | 6278.49 | 183.79 | 124.88 | 7696.49 |
| V12 first | V13 | 6001.75 | 192.18 | 124.88 | 7732.03 |
| V12 first | V14 | 6075.02 | 171.60 | 124.88 | 7732.06 |
| V12 repeat | V12 | 6170.23 | 179.56 | 121.93 | 7563.71 |
| V12 repeat | V13 | 5898.08 | 187.97 | 121.93 | 7599.34 |
| V12 repeat | V14 | 5970.09 | 168.92 | 121.93 | 7599.33 |
| V13 first | V12 | 6423.43 | 186.24 | 128.40 | 7873.02 |
| V13 first | V13 | 6140.21 | 195.11 | 128.40 | 7908.59 |
| V13 first | V14 | 6215.10 | 175.46 | 128.40 | 7908.61 |

V14 kept about 74% of the simulated first-token advantage over V12 on the V13 profile. It gave up 74.89 ms against V13. The simulated V13 gap underestimates the real gap by 35.99 ms, and its simulated first-token time is about 430 ms too low. The table cannot establish attainment of any absolute T4 target. With an 8 ms transfer assumption, V14's simulated delayed maximum on that profile rose to 199.68 ms and makespan to 8017.43 ms.

## Fresh workload check

The sensitivity and fresh-layout screen contains 2,100 replays and 692,466 synthetic integer-oracle positions. The 500 new Pressure layouts use seeds 140000 through 140499. One paired run per layout uses the V13 cost profile. Exactly 12 layouts triggered the limiter and 11 transferred KV. The optional challenge replays those 12 plus a single inactive layout against V13. This selected sample cannot measure population prevalence.

| V14 metric | Better / tied / worse vs V13 | Better / tied / worse vs V12 |
|---|---:|---:|
| First token | 4 / 488 / 8 | 10 / 488 / 2 |
| Delayed maximum | 10 / 490 / 0 | 6 / 493 / 1 |
| Steady gap | 0 / 500 / 0 | 0 / 500 / 0 |
| Makespan | 9 / 488 / 3 | 1 / 488 / 11 |

The worst first-token regression against V13 was 4.53%. The worst delayed-gap regression against V12 was 4.10%. The overall median effects were zero. A rare intervention can help a particular queue shape while leaving nearly all other layouts unchanged. No general speedup follows.

## T4 decision procedure

1. Run the notebook on a fresh hosted T4 with optional studies disabled. Keep the resulting practice_v14.json even if any metric loses. Repeat in an independent runtime.
2. Check exact tokens, timing guards, memory and transfer counts first. Check whether deadline_cuts fired. A gain without activation does not demonstrate a scheduling effect.
3. Compare V14 with live V13 for the cost of the limiter, live V12 for the seven protected rows and the V14 GPU-only arm for the cost of staging. Inspect the longest actual callback gaps. The 72 timed replays cover 21,888 positions. The local oracle does not replace the private judge.
4. Retain the original goals of 6,390.289 ms Pressure TTFT and 3,057.870 MiB peak as separate comparisons. The expanded all-arm scorecard includes 95 historical arms and eight live versions. Ties do not count as strict wins. The earlier historical rule still keeps V8 as formal fallback.
5. Check organizer acceptance of host KV staging and identical live requests before submission. The participant writes the final report. No Git operation, publication or submission occurred.
