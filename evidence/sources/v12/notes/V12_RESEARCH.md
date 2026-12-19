# TwoClock V12 | Decision record

18 December 2026 · Private engineering notes · Drafts on Two Clocks

**V8 remains the measured incumbent.** V12 is ready for a hosted T4 experiment. Its GPU correctness, latency and peak memory remain unmeasured. A clean CPU rehearsal checks control flow, arithmetic examples and receipt handling. Only the pinned runtime can validate actual attention, graph replay, greedy equality and allocation.

## What changed the decision

I recomputed 576 medians from the original timestamp arrays of 64 arms across 14 archived public receipts. Their 116,736 emitted positions match the local V1 token sequences. V3 has no measured receipt in the available archive. Historical timing differences can reflect host load and GPU clocks. The same-session controls help separate those effects.

| Pressure, ms | V11 | Paired V8 | Change vs V8 |
|---|---:|---:|---:|
| First token p95, first session | 6,566.37 | 6,656.03 | −1.35% |
| First token p95, repeat | 6,720.93 | 6,695.42 | +0.38% |
| Makespan, first session | 8,309.23 | 8,300.97 | +0.10% |
| Makespan, repeat | 8,431.51 | 8,332.80 | +1.18% |

V11 lost makespan twice against live V8. Its first-token result split across sessions. Both first-token results exceeded the 6,390.29 ms achieved by the V9 control in the V10-B run. This distinction matters when attributing regressions.

## Two ways to count wins

The first count compares V12 to the best optimized result recorded for each metric and six live versions. The stricter scorecard adds every historical control, including FIFO and ablations. In both comparisons, a lower median wins, a tie remains a tie and any live prior version can lower the target. Each cell uses the median of three trials. Maximum gaps are computed per replay before taking the median. The audit uses unrounded values.

| Metric | Best archived optimized | Strongest archived value across all arms | Source for the stronger limit |
|---|---:|---:|---|
| Burst first token p95, ms | 3,104.40 | 3,037.70 | V11 ablation |
| Burst makespan, ms | 5,991.83 | 5,991.83 | V10-B |
| Burst maximum gap, ms | 163.18 | 163.18 | V10-C repeat |
| Burst peak allocated, MiB | 3,020.78 | 3,020.78 | V11 and its ablation |
| Pressure first token p95, ms | 6,488.09 | 6,390.29 | V9 control in V10-B |
| Pressure makespan, ms | 8,178.63 | 8,084.95 | V9 control in V10-B |
| Pressure steady gap p95, ms | 133.67 | 126.39 | V11 repeat without joining |
| Pressure delayed maximum gap, ms | 237.92 | 237.92 | V11 |
| Pressure peak allocated, MiB | 3,057.95 | 3,057.87 | V1 ablation |

A best-of-history target combines measurements from different sessions. No one previous engine achieved the whole column. This is a private selection rule. The supplied evaluation gives the two primary latency scores full credit at half of FIFO if the exactness and timing guards pass. The private judge uses four traces per family. Winning these public rows cannot establish a hidden score.

## What seed 110001 tells us

The audit regenerated all eight input lists, their randomized trial orders and callback release times. All 35,232 positions across 64 T4 runs agree with the stored isolated references. Repeats reuse inputs. They measure timing variation on one layout per setting.

| Seed workload | V11 first-token change | Makespan change | Maximum gap change | Interpretation |
|---|---:|---:|---:|---|
| No duplicates | +0.92% | +0.93% | −1.60% | Joining never fired |
| 5% | −10.12% | −1.56% | +2.98% | One pair helped admission and hurt the largest gap |
| 10% | −23.25% | −4.15% | +1.02% | Two pairs, similar tradeoff |
| 25% | −44.59% | −14.30% | −25.29% | Five pairs |
| 50% | −52.96% | −47.98% | −60.89% | Ten pairs and 42.51 MiB lower peak allocation |
| Random Burst | +9.31% | +1.66% | −0.44% | No pairs, so causality is unresolved |
| Unequal budgets | −2.40% | −1.15% | +0.77% | Steady gap rose 6.17% in the median and lost all four pairs |
| Random Pressure | −0.05% | −0.31% | +0.38% | Steady gap rose 2.86%, with no spare turns or barriers |

The first six rows use V11 with joining disabled as control. The last two use the older mixed-service schedule. Positive changes mean slower. Compare within each row because copying prompts changes total work. V12 retests the same trace generator directly against V11. Reserve new GPU seeds for additional evidence and disclose CPU exploration.

## Why the new implementation could help

1. **Burst ordering.** For uniform budgets, let longer prompts expose reusable work first. Allow one recent job to win a length tie. Avoid preempting a partially processed prompt. Only identical, already arrived, unstarted jobs with the same output budget can share live computation. Both count against the eight active slots and receive immediate callbacks. This removes one decode sequence per successful pair. Earlier arrivals may wait longer, and the number of possible joins depends on runtime speed.
2. **Pressure scheduling.** During qualifying mixed service, allow one short decode or one prompt block per exchange. Eliminate V11's discretionary second short decode. Trigger service after four intervening calls. Spend missed prompt opportunities when the larger budgets drain. Start with at most five blocks, then use completed multi-block timings to choose two through six, targeting 155 ms of block work. That target bounds a scheduling estimate, not an observed gap. The 72 MiB soft position budget equals 2,633 positions at 28 KiB each. Allow progress when all decoders have drained. Actual peak allocation also includes weights, graph buffers, temporary allocations and cache appends.
3. **Full-block execution.** Capture repeated fixed-shape Qwen2 computations at width 128. Leave cache growth and attention dynamic. For a prefix of length P, row i may attend to columns j ≤ P + i. Copy first-block KV out of shared scratch and keep owner caches independent. A silent block stops immediately after the last layer's KV update. No future layer consumes its final attention output. A final block computes the last-position vocabulary projection. Partial blocks keep the original eager call. Decode keeps V11's one-token path. The eager-prompt ablation changes the block implementation while retaining the V12 scheduling rules. Observed costs can change later scheduling decisions.
4. **Correctness before speed.** The notebook checks the full KV contents at every layer on 18 blocks, including interleaved chains, a branch and silent blocks. It compares full logits on committing blocks and 103 decode probes, checks prefix forks and unused heads, runs the canary and compares all 18,240 timed positions against freshly isolated execution and the archived local reference. These are planned GPU tests. A mismatch blocks acceptance.

The graph implementation assumes sequential replay within each engine. See [PyTorch 2.12 CUDA graph memory management](https://docs.pytorch.org/docs/2.12/notes/cuda.html#sharing-memory-across-captures). Do not invoke this engine concurrently. The new graph and its extra persistent storage are the largest unmeasured risks.

## How much speed is needed

In the first V11 post-run Pressure profile, 308 decodes took 6,463.40 ms of summed host intervals. The 36 silent and 12 final prompt calls took 1,882.35 ms. In the repeat, the same counts took 6,446.34 and 1,938.79 ms respectively. Host and CUDA intervals overlap. Do not add them. To recover the repeat's 346.56 ms makespan deficit against the strongest control, unchanged decode and scheduler costs would require about 7.22 ms savings per prompt call. The first-token constraint also depends on the ordering of those calls.

The CPU sensitivity study uses a deterministic integer oracle, one synthetic duration distribution with 10% jitter and 48 timing seeds per public case. The assumed cost multiplier applies to every prompt call. It is a what-if experiment. It cannot measure CUDA speed or actual MiB.

| Schedule and assumed prompt duration | Burst first token | Burst span | Burst max gap | Pressure first token | Pressure span | Steady gap | Delayed max gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| V11, 100% | 3,198 | 6,314 | 166.8 | 6,733 | 8,434 | 134.6 | 245.5 |
| V12, 100% | 3,062 | 5,802 | 145.2 | 7,103 | 8,438 | 126.9 | 209.3 |
| V12, 85% | 2,932 | 5,666 | 137.9 | 6,857 | 8,168 | 120.9 | 183.4 |
| V12, 70% | 2,801 | 5,531 | 132.7 | 6,564 | 7,898 | 115.1 | 200.7 |
| V12, 55% | 2,681 | 5,400 | 131.7 | 6,295 | 7,629 | 112.1 | 172.6 |

**Pressure first-token latency is the main risk.** Even a 30% reduction in assumed prompt time missed the strict first-token target. At 45% reduction, the seven simulated latency measures cleared their historical targets. This yields no GPU wins yet. The median logical peak moved from 1,773 to 1,256 positions on Burst and from 3,875 to about 2,600 on Pressure. Logical positions cannot settle either measured memory comparison.

Across 640 simulated replays, 239,452 output positions passed the integer oracle. At equal operation costs on seed 110001's unequal case, V12 shaved 5.02 simulated ms off the steady gap but added 22.09 ms to first-token time. The next nine unequal layouts tied on steady gaps. On nine more random Pressure layouts, steady gaps improved twice and worsened three times, with four ties. These results leave generalization unresolved.

## Run and decision

Use a fresh hosted T4. Run the notebook once, preserve the downloaded JSON and inspect every row. Repeat independently without changing source. Keep failures and all timestamps. Run the optional comparison on 110001 and on new seeds separately. The repository includes raw archives, an offline verification command, the complete scenario CSV, and the precise sources. The owner must write the technical report and confirm live duplicate eligibility with the organizer. No claim of novelty, publication readiness, hidden rank or contest victory follows from this experiment.
