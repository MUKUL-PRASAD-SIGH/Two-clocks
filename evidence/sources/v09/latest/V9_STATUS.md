# TwoClock V9 | Candidate checkpoint

17 December 2026 · Engineering evidence for private review

**Decision — keep measured V8 in front.** V9 is ready for a paired T4 experiment. No V9 GPU timing, exactness, allocated-memory or official result exists here. V6 remains the fallback. No publication, commit or push.

## What changed

V9 checks whether queued prompts are expensive enough and their output budgets sufficiently separated from active streams to justify a policy switch. When it switches, one prefill block competes with two aged short decodes. Missed prompt opportunities can be recovered later. A forecast of KV growth can give a nearly complete request extra turns. The full ablation restores V8 scheduling. The two additional controls repeat the scheduler comparison with generated-feature reuse switched off.

## Decision table

Lower is better. Column two is measured on a T4. Columns three and four are separate synthetic experiments using the same cost model for both versions. Compare those columns only with each other. The last column gives a paired median difference and a 95% bootstrap interval across simulated service seeds. Peak GPU allocation has no CPU substitute.

| Metric | Measured V8 | Simulated V8 | Simulated V9 | Simulated V9 − V8 |
| --- | ---: | ---: | ---: | ---: |
| Burst TTFT, ms | 3316.70 | 3349.88 | 3349.88 | 0 |
| Burst maximum gap, ms | 183.58 | 198.95 | 198.95 | 0 |
| Burst makespan, ms | 6091.52 | 6416.15 | 6416.15 | 0 |
| Burst peak allocated, MiB | 3027.95 | — | — | Unmeasured |
| Pressure TTFT, ms | 6579.50 | 6811.26 | 6741.33 | −70.39 [−73.88, −67.87] |
| Steady maximum gap, ms | 143.68 | 158.33 | 141.25 | −16.97 [−17.50, −16.53] |
| Delayed maximum gap, ms | 422.12 | 440.59 | 263.20 | −177.76 [−179.59, −176.77] |
| Pressure makespan, ms | 8264.04 | 8445.88 | 8446.36 | −0.15 [−3.50, +1.58] |
| Pressure peak allocated, MiB | 3083.37 | — | — | Unmeasured |

The difference of makespan medians is +0.48 ms. The median of paired differences is −0.15 ms. Both indicate an unresolved change. Logical Pressure KV occupancy went from 3,879 to 3,875 positions, equivalent to 112 KiB of tensor payload. V8's 25.50 MiB excess over FIFO remains open. The 130 ms stretch goal was missed in all 200 modeled Pressure runs. Public Burst scheduling was unchanged in 100 pairs. See study_v9.csv and study_v9.txt for exact samples.

## How far does this extend?

- The final study includes 10,100 synthetic arm replays and 4,330,059 generated integer-oracle positions. The 1–768 by 1–64 sweep separately checked 49,152 requests and 1,597,440 positions. A small-state enumeration checked the local release equation 131,485 times. These establish scheduler checks only.
- For 500 traces with short-output, long-prompt arrivals and longer-running decoders, steady gaps improved 338 times and tied 162. Delayed gaps improved 353 times, tied 146 and worsened once. TTFT improved 154 times, tied 146 and worsened 200 times. Six losses exceeded 10%. None failed the modeled FIFO guards.
- For 1,000 heterogeneous Burst traces the primary metric tied 999 times and worsened once. For 1,000 heterogeneous Pressure traces it always tied. The guard often leaves the V8 policy intact. The unrestricted policy was faster on many Pressure cases but incurred 180 Burst TTFT losses over 10% and a simulated Pressure guard failure.
- In the simulated host-stall condition, 17 of 100 steady gaps worsened. The policy measures work in calls. It cannot predict host pauses.
- A high duplicate rate alone does not imply reuse. At 50%, only 21 of 400 duplicate opportunities actually reused complete recorded features. Direct answer reuse is an offline payload comparison only.

## Promotion procedure

Use the self-contained notebook on a fresh hosted T4. Keep the optional extra study disabled initially. Save the raw practice_v9.json unchanged. Check exact greedy positions, control identities, all 30 trials, three-trial medians, both public caps, 125% timing guards and all nine paired and archived ceilings. Report every regression. A public pass is evidence for a candidate only. Repeat across independent T4 sessions before claiming a reproducible gain.

The organizer must resolve the scope of generated-feature retention and the conflicting repository visibility guidance. The participant must supply the hand-typed final report. No substitute report or simulated practice file has been added.
