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


---

# TwoClock V13 | Can earlier admission pay for KV transfers?

18 December 2026 · Private research record · Qwen2.5-1.5B FP16 on one T4

**Keep the measured V12 build intact. Run V13 as a controlled experiment.** The current evidence supports a narrow hypothesis about first-token latency. It does not establish nine wins, general superiority, or publication readiness. V8 remains the fallback under the historical project rule.

## 1. What the measurements establish

The supplied V12 receipts have distinct callback timestamps and the same adapter hash. The six optimized Pressure trials each recorded twelve prefill holds and a 2,600-position logical peak. The final first token belonged to the same request every time. Across all six trials, five delayed streams had already completed by then. The two other delayed streams had emitted four and three tokens respectively. This is evidence that service order matters. The six identical hold counts cannot explain differences between runs.

| Metric | V12 first | V12 repeat | Toughest archived result including V12 controls |
|---|---:|---:|---:|
| Burst first-token p95, ms | 2,853.81 | 2,825.70 | 2,825.70 |
| Burst makespan, ms | 5,491.76 | 5,439.64 | 5,439.64 |
| Burst maximum gap, ms | 135.21 | 133.69 | 133.69 |
| Burst allocated MiB | 3,011.887 | 3,011.887 | 3,002.129 |
| Pressure first-token p95, ms | 6,652.08 | 6,552.39 | 6,390.29 |
| Pressure makespan, ms | 7,990.40 | 7,868.63 | 7,868.63 |
| Pressure steady gap p95, ms | 114.98 | 113.23 | 113.00 |
| Pressure delayed maximum gap, ms | 200.20 | 197.06 | 188.02 |
| Pressure allocated MiB | 3,058.158 | 3,058.158 | 3,048.373 |

The original two misses were 162.104–261.788 ms of first-token time and 0.288 MiB above the previous memory record of 3,057.870 MiB. The new all-arm memory limit comes from V12 with eager prompt execution. The notebook separately reports the earlier comparison, live V12 regressions and the expanded comparison. It reconstructs limits from 16 historical receipts and 84 arms. No V3 GPU receipt was available.

The supplied evaluation scores exact greedy output, Burst first-token p95 and Pressure steady gap. Pressure TTFT and makespan are eligibility guards within 125% of FIFO. Peak memory and maximum delayed gap are reporting and engineering objectives. V12 already saturated both public latency formulas. Improving a private record at the cost of hidden correctness would be a poor trade. No actual hidden score is observable here.

## 2. Research synthesis and decisions

| Evidence | Result relevant to V13 | Engineering decision |
|---|---|---|
| [Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) | Prompt chunks can limit interference with decoding. Its batching and hardware differ from this adapter. | Preserve 128-token boundaries and the one-request target path. V13 changes how many blocks run before yielding. |
| [SLOWeave](https://arxiv.org/abs/2609.07883) | Predict the largest prefill compatible with the earliest decode deadline. Its guarantee assumes a feasible decode step and accurate costs. | Measure completed blocks. Cap recovery width at six. Our time heuristic has no deadline guarantee. |
| [Reservoir](https://arxiv.org/abs/2612.10091) | Reports TTFT attainment rising from 69.6% to 82.7% at 85% load using a 7B model and vLLM. Prediction errors motivate keeping slack. | The challenge penalizes a single large steady gap. Avoid spending previously accumulated slack during incumbent service. Revisit quantile reserves only with more timing samples. |
| [FastServe](https://arxiv.org/abs/2305.05920) | Token-level preemption and movement of intermediate state between GPU and host are established techniques. | Stage at most one idle stream and compare with identical scheduling on the GPU. Offloading itself is prior art. |
| [PagedAttention](https://arxiv.org/abs/2309.06180) and [vAttention](https://arxiv.org/abs/2405.04437) | Both address dynamic cache growth through different allocation and addressing schemes. | A logical position count cannot identify fragmentation. Preserve contiguous dynamic cache semantics and record actual peak allocations. A new attention kernel is a separate numerical experiment. |
| [Understanding Bottlenecks for Efficiently Serving LLM Inference With KV Offloading](https://arxiv.org/abs/2601.19910) | In transfer-heavy settings PCIe costs can dominate. | Charge both directions, count round trips, and include a GPU-only control. No assumed free overlap. |
| [Etalon](https://arxiv.org/abs/2407.07000) | Aggregate serving metrics can conceal interruptions. | Keep delayed maxima and counts above 130 ms visible alongside the scored gap. The counts are diagnostics, not Etalon's fluidity index. |
| [Transformers cache guide](https://huggingface.co/docs/transformers/en/kv_cache) and [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.12/notes/cuda.html) | Moving cache state and reusing graph allocations require explicit lifetime management. | Preserve FP16, move whole caches on one stream and test both host slots before timing. Never replay these graph buffers concurrently. |

These are design analogies. Published speedups do not transfer directly to this task. The V13 T4 experiment does not reproduce the papers. Quantized KV, approximate eviction and draft-only outputs were excluded to protect the exact greedy requirement. Recomputing a large evicted prompt is an alternative, but V12 already spent significant time on full prompt blocks. It requires its own matched control.

## 3. Derivation and mechanism

For 28 layers, two KV heads, head width 128, two tensors and two bytes per FP16 element, one cached position costs 28 × 2 × 128 × 2 × 2 = 28,672 bytes. A 768-token cache is 21 MiB. Eleven fewer resident positions would save 0.301 MiB of raw KV if nothing else changed. Chunk-sized admission means that even this small reduction can move an entire prompt across a completion boundary. Reducing the cap alone can therefore increase TTFT.

For a 12-request trace, nearest-rank p95 is rank 12. Moving the last first-token commit ahead by about 7–12 long-context decode calls at approximately 23 ms each would address the two observed deficits, before transfer overhead. The scheduler never reads request IDs for priority, future releases or the offline trace labels.

1. Keep V12's Burst, prefix sharing, graph prefill and mixed service. Trigger the new forecast only during recovery, when outstanding work exceeds the earlier soft budget, budgets are uniform and there is no overflow queue.
2. Forecast the calls before all currently arrived prompts start under the existing 72 MiB policy and an 88 MiB logical budget. The forecast includes outstanding reserved prefixes. Reject if estimated savings are under four calls, the larger logical budget would overflow, or a single evicted cache appears insufficient. Four calls is a heuristic. The model ignores future arrivals, some prefix matches, exact timing and later width changes.
3. When pending work alone approaches the larger budget and at least two requests decode, allow an earlier completion before starting a fresh prompt. This intentionally delays some starts to make more room for the last group. Each request still receives every committed token immediately.
4. Above a forecast of 2,480 positions, stage one recently served, sufficiently long inactive cache. Restore it before use. Two pinned buffers avoid overwriting an incoming cache during rotation. The host reservation is 45.5 MiB per optimized engine. All inference runs on the assigned GPU. A staged cache is excluded from fork sources. After every request has started and received a second token, allow two turns in small homogeneous groups to amortize transfers.
5. The GPU-only ablation keeps the new scheduling rules without host storage. Comparing it with V12 isolates the policy change approximately. Comparing it with V13 measures staging plus timing feedback and possible changes in available fork sources.

Nine full round trips at 768 positions move about 378 MiB. At 2 ms per direction, that is about 36 ms. Reduced GPU residency comes with real host memory and traffic costs. The logical peak includes staged positions. The device-position proxy excludes the staged owner, and neither is the actual allocator peak. Check the organizer's interpretation of local host staging and live joining before submission.

## 4. What was tested

### Sensitivity and component isolation

Two profiles use each V12 session's median short and long decode intervals after excluding gaps of 34 ms or more. Prompt costs are the mean profiled host durations of silent and committing blocks. These estimates can miss queueing, kernel overlap and stalls. Each scenario has 40 timing seeds with 5% jitter. The model uses integer arithmetic for output checks. It cannot establish real Qwen logits.

| Profile and policy | First token | Makespan | Steady gap | Delayed max | Logical peak | Estimated device positions |
|---|---:|---:|---:|---:|---:|---:|
| First, V12 | 6,276.81 | 7,696.00 | 124.76 | 183.88 | 2,600 | 2,600 |
| First, V13 | 6,000.10 | 7,730.65 | 124.76 | 193.00 | 3,123 | 2,438 |
| Repeat, V12 | 6,168.57 | 7,563.30 | 121.80 | 179.69 | 2,600 | 2,600 |
| Repeat, V13 | 5,896.42 | 7,597.96 | 121.80 | 188.81 | 3,123 | 2,438 |

Times are simulated ms, assuming 2 ms per direction. The V12 first-token estimates undershoot measured values by 375–384 ms, larger than the targeted improvement. Use paired differences only as hypotheses. A 162-position reduction corresponds to 4.43 MiB of raw KV and may not close the expanded memory gap. Simulated public Burst service was unchanged. Real timing can still vary.

In the ungated component sweep at the first profile and 2 ms per direction, 72 MiB without grouping yielded 6,357.51 ms first-token time. The larger cap alone yielded 6,580.80 ms. Grouping at the original limit yielded 6,896.54 ms. Combining them yielded 6,000.10 ms. All four experiments had the staging machinery enabled. The interaction merits testing. No isolated mechanism explains the result.

### Generalization and backtracking

The profile study covered 1,120 simulated replays and 430,264 positions, including the original eight synthetic layouts on seeds 110001–110010. The final guard left those synthetic layouts inactive. The separate component sweep covered 1,920 replays. These totals include repeated timing scenarios and overlapping configurations.

An earlier uniform-budget version moved caches in 92 of 120 development cases. TTFT worsened in 56 and improved in 44. I added the two-policy forecast after this result. The revised guard activated in two development cases. The 500 subsequent layouts used untouched seeds 132000–132499. They vary incumbent counts, prompt sizes, delays and budgets. Each gets one paired simulation with 6% jitter. These are generated layouts, not independent GPU trials.

| Held-out outcome relative to V12 | Better | Equal | Worse |
|---|---:|---:|---:|
| First-token p95 | 5 | 493 | 2 |
| Steady gap | 0 | 500 | 0 |
| Delayed maximum gap | 0 | 493 | 7 |
| Makespan | 0 | 493 | 7 |
| Estimated device positions | 7 | 493 | 0 |

Only 1.4% activated. Among those, the largest TTFT regression was about 1%, the largest makespan regression 0.54% and the largest delayed-gap regression 15.96%. The median across all 500 was unchanged. This is a narrow optimization with a measurable downside. No general speedup is established. The optional T4 challenge deliberately includes the seven active layouts and one inactive case. Never infer population frequency from that selected sample.

## 5. What would change the decision

Run the notebook privately. Preserve every receipt. Check eager versus graph logits, token equality, cache round trips, CUDA peak, host cost, actual transfer counts and all six live V12 Pressure first-token timestamps across two runs. A failure of one of the seven protected metrics must be visible. Compare the original 6,390.289 ms and 3,057.870 MiB targets, then the expanded all-arm records separately. No rounding or post-hoc best-trial selection.

If GPU-only V13 improves TTFT and staged V13 harms gaps, keep the scheduling evidence and reject staging. If the GPU-only control also loses, reject the forecast for that workload. If the T4 gains hold, replicate across independent sessions and randomly generated unseen workloads with paired confidence intervals before claiming generalization. The research question is whether forecasted completion order can identify when a one-owner transfer buys enough admission progress to justify its cost. The components have substantial prior art. This remains an open hypothesis.

The attached source contains screen13.csv, factors13.csv, generalize13.csv and holdout13.csv. Reproduction commands are in README.md. These notes are an engineering record. The participant must independently write the required report.


---

# Frozen development history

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


---

# TwoClock V11 • T4 synthetic study 110001

**Live sharing reduced first-token latency and makespan in all 16 duplicate-bearing pairs.** The mixed-budget scheduler lost all four steady-gap comparisons on the unequal trace. Keep the previous submission decision unchanged.

The audit regenerated the eight inputs and trial order, verified the adapter hash and environment against the measured project, checked releases and output counts, and recomputed timing metrics. All 35,232 timed output positions across 64 runs matched their supplied isolated references. The four repeats per arm reuse one trace at each setting. No independent GPU rerun was performed here.

| Workload | V11 TTFT ms | Control TTFT ms | TTFT change | Makespan change | Largest gap change across all streams |
|---|---:|---:|---:|---:|---:|
| 0% duplicates |12629.95|12515.24|+0.92%|+0.93%|−1.60%|
| 5% |11282.42|12553.10|−10.12%|−1.56%|+2.98%|
| 10% |9498.15|12375.41|−23.25%|−4.15%|+1.02%|
| 25% |6717.40|12122.97|−44.59%|−14.30%|−25.29%|
| 50% |4385.59|9323.45|−52.96%|−47.98%|−60.89%|
| Random Burst |1245.42|1139.38|+9.31%|+1.66%|−0.44%|
| Unequal budgets |6562.53|6723.73|−2.40%|−1.15%|+0.77%|
| Random Pressure |5618.50|5621.11|−0.05%|−0.31%|+0.38%|

Changes are ratios of four-run medians. Negative favors V11. The first six rows compare against joining disabled. The last two compare against the mixed-service ablation. No FIFO or V10-C comparison was run here.

The designated steady gap rose from 136.81 to 145.26 ms (+6.17%) for unequal budgets and from 209.74 to 215.74 ms (+2.86%) for random Pressure. Random Pressure recorded no extra turns, barriers or reserves. Random Burst joined no requests. Timing differences alone cannot identify their cause.

At 50% duplication, peak allocation fell by 42.51 MiB. Each duplicate sweep uses 20 simultaneous requests and forces matched prompts and budgets. Replacing jobs also changes total work, so compare arms within each row. The sweep does not establish a universal break-even point. Complete seeds 110002 through 110010 with four balanced repeats each. Track the steady-gap regressions and preserve failed or inactive cases. Keep synthetic studies separate from public receipts.

Run from the measured V11 repository with PYTHONPATH=. python -B path/to/seedcheck.py path/to/seed_110001.json. In audit.txt each metric lists V11 median, control median, percentage change and count of strict paired wins.

---

# V11 replication | Two public T4 records

**Decision — retain V8 under the predeclared rule.** Freeze V11 for the wider research study. Both runs cleared the public correctness and timing requirements. The original V8/V9 comparison passed 7/9 then 6/9. Against paired V10-C, V11 improved three metrics in the first run and six in the second. Pressure memory tied both times.

| Median | V11 first | V11 repeat | Repeat V8 | Repeat V10-C | Repeat limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burst TTFT ms | 3112.671 | 3104.398 | 3371.753 | 3346.644 | 3316.703 |
| Burst gap ms | 183.367 | 167.455 | 190.479 | 167.871 | 183.580 |
| Burst makespan ms | 6181.851 | 6117.044 | 6243.180 | 6189.437 | 6091.518 |
| Burst peak MiB | 3020.775 | 3020.775 | 3027.948 | 3027.538 | 3027.948 |
| Pressure TTFT ms | 6566.367 | 6720.931 | 6695.418 | 6608.581 | 6579.504 |
| Pressure steady gap ms | 134.429 | 133.669 | 158.500 | 135.561 | 139.236 |
| Pressure delayed gap ms | 237.919 | 246.279 | 435.109 | 259.646 | 263.590 |
| Pressure makespan ms | 8309.226 | 8431.514 | 8332.797 | 8318.056 | 8264.043 |
| Pressure peak MiB | 3083.264 | 3083.264 | 3083.373 | 3083.264 | 3083.373 |

Burst TTFT improved 6.66% and 7.24% versus paired V10-C. Delayed gaps improved 7.51% and 5.15%. Pressure TTFT and makespan regressed both times. The steady comparison changed direction, from 2.29% slower to 1.40% faster. One of three trials in each run broke 130 ms. Neither median did.

Both receipts match the adapter and have distinct timing fingerprints. Across 84 timed replays, 25,536 output positions matched the archived local reference. All 398 additional positions matched isolated execution. These repeated inputs cannot establish independent hardware sessions or hidden performance. No joining happened on Pressure, so the lower 126.387 ms steady median of the repeat unpaired control cannot be attributed to disabling joins.

Reproduce with `python -B evidence.py results/practice.json results/practice_repeat.json`. See repeat.txt and evidence/paired.csv for the combined audit. V11_AUDIT.txt and longest_gaps.csv describe the first run. The participant-authored report remains outstanding. Next run the optional study with fresh seeds, preserve all results and keep the public evaluation separate.

---


# V11 | First measured T4 run

18 December 2026 · Public practice · One uploaded run, three trials per arm and workload

**Keep V8 as the incumbent under the existing internal rule.** V11 passed all local correctness and timing checks. It improved eight of nine medians against the V8 control in this run. Against the stricter V8/V9 limits it passed seven of nine. It improved three metrics, tied one and lost five against paired V10-C. The extra veto therefore also applies.

The device record reports Tesla T4, torch 2.12.0+cu126, Transformers 5.15.1 and the specified checkpoint. The recorded adapter hash matches submission.py. All 42 timed trials agreed with the archived V1 output and the fresh isolated reference at 12,768 output positions across arms and repetitions. The 199 extra positions agreed with their isolated outputs. Those counts include repeated inputs. This audit used the uploaded record and performed no new hardware run.

| Median, lower is better | Live V8 | Live V10-C | V11 | V11 vs V10-C | Project limit | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Burst TTFT p95, ms | 3243.317 | 3334.853 | 3112.671 | −6.662% | 3243.317 | Pass |
| Burst worst gap, ms | 203.597 | 167.361 | 183.367 | +9.563% | 183.580 | Pass |
| Burst makespan, ms | 6233.869 | 6151.110 | 6181.851 | +0.500% | 6091.518 | Miss |
| Burst peak, MiB | 3027.975 | 3027.538 | 3020.775 | −0.223% | 3027.948 | Pass |
| Pressure TTFT p95, ms | 6656.033 | 6537.189 | 6566.367 | +0.446% | 6579.504 | Pass |
| Pressure steady gap, ms | 146.562 | 131.417 | 134.429 | +2.292% | 139.236 | Pass |
| Pressure delayed gap, ms | 421.662 | 257.233 | 237.919 | −7.509% | 263.590 | Pass |
| Pressure makespan, ms | 8300.965 | 8255.414 | 8309.226 | +0.652% | 8264.043 | Miss |
| Pressure peak, MiB | 3083.373 | 3083.264 | 3083.264 | Equal | 3083.373 | Pass |

Unrounded comparisons determine results. The two makespan limits come from archived V8. Burst exceeded that limit by 90.33 ms despite beating live V8 by 52.02 ms. Pressure exceeded its limit by 45.18 ms and trailed live V8 by 8.26 ms. The steady trials were 126.163, 134.429 and 143.770 ms. Only the first cleared the optional 130 ms goal.

## Public scoring context

The 3112.671 ms Burst TTFT was 36.62% of FIFO. The 134.429 ms steady gap was 32.03% of FIFO. Both are below half of baseline and would saturate the latency formula on these public inputs. Live V8 and V10-C also reached both caps. The official numerical result depends on the eight private traces and independent oracle.

## Evidence to retain

Keep results/practice.json unchanged. SHA-256 is 559d29780e169aaaa9b55a259a4e022d36fe99e727db846ab116bdab23436873. V11_AUDIT.txt contains the full reconstruction. evidence/trials.csv and evidence/paired.csv contain all arms. Run `python -B inspect_v11.py` to reconstruct evidence/longest_gaps.csv. Gaps use one-based token numbers. Historical comparisons across sessions have different runtime conditions.

For replication run the unchanged notebook in a fresh T4 session and store the second file as results/practice_repeat.json. Run `python -B evidence.py results/practice.json results/practice_repeat.json`. A repeat tests reproducibility. It cannot erase this run's misses under the existing rule. The required participant-authored report.pdf is still outstanding. Check organizer eligibility and repository visibility instructions before any release.

## Controlled comparisons and limitations

**Joining.** Against the same implementation with joining disabled, Burst TTFT fell from 3340.717 to 3112.671 ms (6.83%), makespan from 6731.690 to 6181.851 ms (8.17%) and peak allocation from 3035.084 to 3020.775 MiB. Every V11 Burst trial recorded 24 shared callbacks and 253 graph decodes. The unpaired arm had zero shared callbacks and 276 graph decodes. The 23-forward difference matches the saving for one 24-token duplicate after the initial prompt. In all 72 observed b2/b10 callback pairs, the callbacks were adjacent and their median separation was 5.065 microseconds. This is callback separation within a pair, not the GPU cost per token.

**Mixed service.** In Pressure, the ablation restores V10-C exchange and recovery rules while preserving the new duplicate logic. V11 lowered the median steady gap from 152.837 to 134.429 ms (12.04%) and the delayed gap from 280.952 to 237.919 ms (15.32%). The new policy deferred the last prompt block 13 times per trial and spent 13, 17 and 17 extra turns. In contrast, V10-C itself reached 131.417 ms on the steady metric. A favorable ablation result alone cannot establish overall superiority. Neither Pressure arm used a shared callback.

**Where the time went.** The timed V11 median steady maximum was s0 tokens 40 to 41 in trial two, between 4514.026 and 4648.455 ms. The s1, s2 and s3 callbacks occurred inside that interval. Its final 71.350 ms contained no other callback. In trial three, a single 81.186 ms interval without callbacks fell inside both the steady and delayed maxima. Timestamps alone do not distinguish computation, scheduling and host stalls. In the separate diagnostic run the worst delayed V11 gap involved ten decodes, one silent prefill and one fork. The ablation’s longest delayed interval included four silent prefills and four decodes. These separate runs demonstrate a possible mechanism but cannot explain a specific timed interval conclusively.

**Counterevidence.** V11 and its mixed-service ablation produced identical 288-position Burst callback order in each corresponding trial. Neither activated mixed-service exchanges. Nevertheless, their median worst gaps differed by 16.416 ms. This warns against attributing small differences to the policy. Compared with V10-C, median all-stream counts of gaps above 130 ms rose from 88 to 124 in Burst and fell from 70 to 46 in Pressure. The public pair supports a trade-off. The earlier simulated Burst gap and makespan gains against V10-C did not carry over to this run.

No T4 research sweep accompanies this file. Retain zero-duplicate controls, separate session-level replication and exactness checks before making a general performance claim. The empirical question is whether live sharing reduces work enough to offset the extra active slot and whether a shorter delayed gap is reproducible without worsening the steady maximum.

---

## Pre-measurement record retained below

# TwoClock V11 | Experimental record

18 December 2026 · Private research notes for a single-T4 exact greedy serving study. The challenge report must be written separately by the participant.

**Research question.** Can an online scheduler conserve active slots and reduce the longest gaps among delayed streams without increasing the largest gap of the already active streams? Does the answer depend on the number of identical prompts that are still unstarted when their peers arrive?

**Evidence level.** The project has V8, V9 and V10-C measurements. V11 currently has CPU experiments and a prepared GPU protocol. Neither independent GPU replication nor general superiority has been established. The strongest candidate contribution is a controlled study of the interaction between when a stream starts, which outstanding requests can share one live decode, and how well a scheduler protects the worst single gap.

## Why the bottleneck matters

The supplied scoring document uses exact requests, Burst p95 time to first token and the p95 of four individual steady-stream maxima. Nearest-rank p95 of four selects the largest. A single long gap survives every later fast iteration in the same trial. The maximum across delayed streams is a separate internal fairness diagnostic. The official latency formula per eligible trace is 20 times the smaller of one and B/(2 max(0.001,T)). Once T is below half of FIFO, a further reduction on that trace has no numerical reward. A guard violation or any inexact request can remove its entire latency contribution. The official suite has four traces per family.

V10-C’s latest delayed maximum of 262.846 ms exceeded paired V9 by 15.773 ms. Their Pressure callback order matched at all 320 positions in each of six paired trials across both files. That observation motivated a separate profile recording operation boundaries. Callback order cannot apportion host, kernel, prefill and cache time.

## Decision log and prior art

| Prior work | Implication for this experiment |
| --- | --- |
| [Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) | Chunked prefill helps manage interference. Keep the reference 128-token arithmetic boundaries and vary service order. |
| [SLOWeave, arXiv 2609.07883](https://arxiv.org/abs/2609.07883) | Deadline-based chunk selection suggests checking available time before discretionary work. V11 controls a spare decode with fixed chunk size. |
| [Reservoir, arXiv 2612.10091](https://arxiv.org/abs/2612.10091) | Its cumulative deadlines and residual reserve address prediction error. Here an earlier fast token cannot undo a single maximum gap, so credit pays for deferred prompt work only. V11 never drops a request. |
| [Fairness in Serving Large Language Models, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/sheng) | Service costs matter. Record both delayed and incumbent stalls. The two-turn constraint in selected phases supplies no universal fairness theorem. |
| [SGLang](https://arxiv.org/abs/2312.07104) and [PagedAttention](https://arxiv.org/abs/2309.06180) | Prefix sharing and KV management have substantial prior art. This implementation copies a bounded number of complete blocks into separate DynamicCache storage. It has no paged allocator. |
| [Vosti, arXiv 2609.38981](https://arxiv.org/abs/2609.38981) | Identical logical requests can still differ under changed arithmetic. Keep target shapes fixed and compare full logits. These checks cannot substitute for formal verification. |
| [Etalon](https://arxiv.org/abs/2407.07000) | One maximum does not describe all user-visible interruptions. Report p95 across gaps and counts above 130 ms separately. Those counters are local diagnostics. |
| [Streamfold](https://github.com/joelvarun/streamfold) and [llm-dedup](https://github.com/SiluPanda/llm-dedup) | Existing gateway implementations already combine deterministic requests. V11 studies a narrower in-engine operation with two charged slots, no earlier output replay and immediate host callbacks. |

These sources motivated design decisions. No literature benchmark number is directly comparable with these practice timings. The repositories above are implementation references, not independent publication evidence. A priority or first-in-literature claim would require a wider systematic review.

## Mechanism and derivations

### 1. Two active requests can share a live result

At the start of an untouched prompt, compare complete token tuples and budgets. Both requests must already have arrived. The candidate joins at most one untouched peer without a reserved fork. An unstarted prefill can relinquish its admission reservation to a waiting peer. The displaced job goes to the front of the waiting queue. Once generation begins, later duplicates cannot attach. Both request IDs receive immediate synchronous callbacks for the current result. The owner keeps the sole logical decoder state. There is no saved completion or generated feature bank in submission.py.

Let D be the count of active decoding owners, P the active prefill owners and F the attached followers. At step boundaries occupancy is D+P+F. Admission requires this value below the active limit. Joining two admitted jobs replaces one prefill with one follower. Joining a queued peer releases one untouched reservation first. Completion removes the owner and its follower together. A follower has the same number of callbacks as its owner. Contested priority steps perform at most seven service turns, below the per-request limit of eight.

For a prompt of L tokens and identical output budget m, one isolated job uses ceil(L/128) prefill forwards and m−1 decode forwards. Against two independent cold jobs, a successful pair saves exactly one such sequence. If a separate peer could fork h prompt blocks, the incremental saving is ceil(L/128)−h+m−1 target forwards, excluding the fork cost. For L=512, m=24 and h=3 this is 24 forwards. Against V10-C's generated-feature path, the saving is instead up to 24 separate output projections and the vector snapshots. Neither expression predicts wall-clock time under a changed queue order.

The exactness argument assumes fixed weights, precision, position, causal prefix, kernel behavior and deterministic lowest-index argmax. Equality of initial token tuples gives the same logical first logits. Given equal prefixes through output j, the same next live target evaluation extends both by the same token at j+1. Distinct output budgets and near matches take separate paths. This reasoning does not prove equivalence of different numerical implementations. Full-logit probes and an isolated target run provide empirical checks.

Under homogeneous backlog, a duplicate candidate costs two slots. The prefill rank uses prompt length divided by estimated slot count, largest first, with unique jobs favored at a tie. A partial head is never reordered. This heuristic can penalize short jobs. Counting a potential match may overestimate savings if a reservation prevents joining. The unpaired arm keeps this order, isolating the effect of actually joining.

### 2. Finishing a prefill creates another streaming obligation

Suppose a round serves k ongoing decodes, one per stream. Let their combined time be C. A nonfinal prompt chunk costs P and a short decode costs d. Stacking a prompt and two short turns gives a nominal interval C+P+2d. Exchanging the two kinds of work bounds the nominal round cost by C+max(P,2d) with stable membership and order. This is a local cost model. Reordering, preemption, callbacks, cache transfer and jitter invalidate a hard real-time bound.

V11 applies the exchange only to guarded mixed queues inherited from V10-C. When the head prompt has at most one block left and the oldest paced decoder needs more than two more outputs, V11 can defer the final block. If a single short turn is selected and one quarter of its budget has been served, a second turn can fill the exchange. After the first turn, 3g ≥ r is equivalent to g/(g+r) ≥ 1/4 for generated g and remaining r. The second turn still requires room under the streak cap.

Let c be measured preceding service time per nonpaced decoder. The moving mean is initialized from the first observation and updated as μ′=0.8μ+0.2c. If c exceeds the previous mean while g<r, V11 withholds the optional turn. A slow round changes scheduling only. Prompt credit is bounded at 48 opportunities. Recovery spends at most three prompt chunks on one head when the larger class has drained and KV space permits. The ablation restores the original two-turn exchange and four-chunk recovery without the new timing hint or final-block deferral. The official ablation therefore isolates the mixed-service policy as a unit. It cannot identify each subrule's causal effect.

### 3. Cache economics

The [Qwen2.5-1.5B configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json) uses 28 transformer layers, two KV heads, 128 dimensions per head and two-byte FP16 elements. The ideal KV footprint per position is 2 × 28 × 2 × 128 × 2 = 28,672 bytes. A 128-position fork therefore copies 3.5 MiB of tensor payload. The 512-position reservation cap corresponds to 14 MiB. Transient appends, allocator rounding, graph buffers and weights are outside that expression. The simulator's 239-position median Burst reduction translates to 6.535 MiB of ideal payload. Only the measured CUDA allocation statistic can establish a peak memory change.

## Completed synthetic evidence

The frozen policy used fresh seeds starting at 800000 after an exploratory screen with seeds starting at 700000. The public-shaped arrivals are known and were used during design, so the fresh seeds test timing sensitivity rather than unseen workload generalization. The rolling integer oracle is a deterministic local recurrence. Its checks exercise ordering and cache bookkeeping. It does not evaluate Qwen. Default costs are 20–23 ms per decode depending on context, 37 or 39 ms for prompt work, 2.3 ms per fork and 4 ms for a legacy projection, with independent uniform ±20% jitter by operation order. A service path change can pair different kinds of operations at the same random draw. Pressure uses a simulated fourth-commit trigger. Prompt topics proxy shared prefixes.

| Paired median change from V10-C | V11 minus V10-C | 95% bootstrap interval |
| --- | ---: | ---: |
| Burst TTFT | −104.217 simulated ms | −110.945 to −101.029 |
| Burst maximum gap | −6.615 simulated ms | −8.187 to −5.961 |
| Burst makespan | −97.629 simulated ms | −99.180 to −95.307 |
| Burst peak logical positions | −239 | −239 to −239 |
| Pressure TTFT | −0.757 simulated ms | −2.784 to +1.819 |
| Pressure steady maximum | −0.152 simulated ms | −0.490 to +0.018 |
| Pressure delayed maximum | −16.979 simulated ms | −19.277 to −13.286 |
| Pressure makespan | −0.917 simulated ms | −3.099 to +1.450 |
| Pressure peak logical positions | 0 | 0 to 0 |

Each public-shaped family contains 160 paired simulations. Intervals use 1,000 paired resamples and the median difference, with seed 91217 and empirical order positions 25 and 975. No multiplicity adjustment. Use study_v9.interval on the per-seed V11 minus V10C columns in study_v11.csv. The median of paired differences can differ from the difference of medians.

**Counterevidence.** The steady interval crosses zero. Of 160 scenarios, 89 improved, one tied within 0.001 ms and 70 worsened. Burst had a median three more gaps above the optional threshold despite its lower maximum. The 400 random Pressure cases tied on the primary, and the 400 random Burst cases had 12 wins, 372 ties and 16 losses. In the separated-budget group the worst simulated TTFT regression was 391.14 ms. With 0% duplicate jobs all 40 duplicate-study cases tied. General dominance is unsupported.

Across 1,800 input scenarios, four policies returned 3,047,272 matching integer positions. Another 2,000 synthetic scenarios across three policies returned 2,818,476. Reproduce via `python -B study_v11.py` and `python -B extended_cpu.py`. Raw measurements and seed ranges are retained. development_screen.txt is historical output from the preliminary policy, before the timing guard, with different seeds. It cannot isolate the timing guard effect.

## Publication experiment plan

1. Freeze the source hash. Record the runtime identifier, hardware, clock state when available, software versions and complete receipt hashes. Use the two official practice traces for the hackathon and a separate synthetic study for inference. Do not pool the two populations.
2. For the synthetic T4 study, predeclare seeds 110001–110010 before running. Each invocation uses four repetitions with balanced order in each pair, five duplicate shares (0%, 5%, 10%, 25%, 50%), a separated-budget trace and two randomized workloads. Each workload has a fresh isolated target comparison. This is 64 timed runs per seed. A fresh seed does not imply independent hardware. Restart sessions independently and retain all failures.
3. For each seed and workload, compare the median across repetitions against the corresponding control. Keep joins versus unpaired distinct from mixed-service versus ablation. Preserve exact-request fraction, makespan, per-stream maxima, both first-token metrics, allocated peak, slot usage, trigger time, service counters and interruption counts. Inspect whether no-match inputs incur avoidable overhead.
4. Use a session as the statistical unit for repeated practice runs. evidence.py exports all trials and computes bootstrap intervals only with at least ten distinct supplied records. Verify independence manually. Simultaneous comparisons are exploratory unless adjusted. Report paired estimates, dispersion, ties, failures and any hardware exclusions with reasons.
5. Re-run with a matched reference serving implementation when resources permit. Match precision, checkpoint, chunk boundaries, input IDs and exactness requirements before comparing speed. Evaluate at least one other model and GPU separately for external validity. The hackathon adapter remains fixed. Establish latency improvements under duplicate-free workloads before making a general serving claim.
6. Investigate adverse cases. Which other job waits when a pair uses two slots? Is the reduction in delayed stalls caused by a later first commit? Does polling reserve too many turns on a thermally throttled T4? Can a faster source complete before its duplicate arrives? Compare p95 TTFT, maximum gap, makespan and stall counts together. A result restricted to duplicate-rich inputs is still informative if the boundary is explicit.

The current artifact is an experiment package. A paper submission still needs actual hardware results, independent replication, a defensible comparison set, disclosure of AI assistance and permission to publish all included materials.

---

# Archived development records

Older below-the-line notes describe their respective experiments and may contain superseded recommendations or paths.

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

## Earlier CPU screening and design notes

# TwoClock V10 | A, B and C

18 December 2026 · Private planning and CPU evidence

V8 remains the measured incumbent. V9 introduced no new Burst interventions in the recorded session. Six b2 commits fell between the first two b3 commits in every V9 trial. The trace identifies an interruption that the inherited policy permits. It does not establish that a new V9 mechanism caused the timing difference. Check this only after a replay, with no fixture-specific rules inside the adapter.

## Candidate hypotheses

- A isolates the V9 growth forecast on V8. V8 never accumulates V9 recovery credit, so A evaluates the forecast at completed prompt boundaries when the waiting queue is empty and service is outside a mixed or priority round. It may spend up to two early turns. A future arrival or prefill can invalidate the forecast. This arm is not expected to repair Burst.
- B adds a two-turn cap when priority scheduling has competing decoders. Redirect a third pick to the oldest eligible peer. Keep the streak across calls, restrict donated turns, and let three or more active decoders share up to seven opportunities. After a redirect, permit a second prompt chunk when at most three decoders remain with homogeneous budgets and no external backlog. These changes form one scheduling policy. A separate experiment would be needed to isolate the cap from the adjusted prompt quota.
- C combines B with V9’s guarded exchange, recovery and release timing. C limits extra release turns using the current streak. It preserves the original recovery condition for V9 release, so this is not a pure factorial interaction test of A and B.

## Synthetic results

The final screen ran 4,500 arm replays on 900 paired workload and seed combinations. Times are simulated milliseconds. The integer reference validates ordering and state, not Qwen logits. Use screen_v10.csv for individual samples.

| Policy | Burst TTFT | Burst max gap | Burst span | Pressure TTFT | Steady gap | Delayed gap | Pressure span | Pressure KV positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V8 | 3344.43 | 197.70 | 6416.34 | 6806.24 | 158.67 | 440.05 | 8440.33 | 3879 |
| V9 | 3344.43 | 197.70 | 6416.34 | 6730.41 | 141.83 | 262.99 | 8441.71 | 3875 |
| A | 3344.43 | 197.70 | 6416.34 | 6806.22 | 158.67 | 440.05 | 8440.32 | 3876 |
| B | 3317.20 | 177.86 | 6415.46 | 6806.24 | 158.67 | 440.05 | 8440.33 | 3879 |
| C | 3317.20 | 177.86 | 6415.46 | 6730.41 | 141.83 | 262.99 | 8441.71 | 3875 |

The default Burst simulation can miss the six-commit event because modeled service changes which arrivals are available. Increasing prompt service time by 20% reproduced the interruption in the deterministic test. B and C reduced it to two. Under jitter, C improved TTFT in 97 of 100 default Burst pairs and 95 of 100 slower-prompt pairs versus V8. Slower-prompt makespan rose by 0.44 ms in the marginal medians. The randomized Burst primary was better in 31 pairs, tied in 139 and worse in 30. Random Pressure steady gaps improved in 60, tied in 108 and regressed in 32. Random Pressure median TTFT rose from 4263.39 to 4423.20 ms. The separated mixed family had 140 steady wins, 60 ties and no losses.

C is the leading hypothesis. Its modeled Pressure span slightly exceeds V8. The simulations do not demonstrate a clean sweep. The comparison notebook requires a strict improvement over each V8 reference, no regression on the nine metrics and both V9 gap ceilings. It reports the six-commit exposure, inactive mechanisms and the 130 ms stretch goal separately. Keep raw files from all sessions. Processing multiple distinct receipts cannot establish independent runtimes. The organizer must clarify generated-feature reuse before final selection.

## Earlier measured checkpoints

# TwoClock V9 | Measured T4 checkpoint

17 December 2026 · Private public-trace experiment

**V8 remains the overall leader under the nine-metric rule.** V9 improved three medians, tied one and missed five against the stricter of archived and paired V8. Against paired V8 alone the record was six improvements, one tie and two losses. V6 remains the fallback pending organizer clarification of generated feature reuse.

| Metric | Archived V8 | Paired V8 | V9 | Change vs archived | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Burst TTFT ms | 3316.70 | 3457.27 | 3359.43 | +1.29% | Miss |
| Burst maximum gap ms | 183.58 | 194.64 | 203.43 | +10.81% | Miss |
| Burst makespan ms | 6091.52 | 6364.59 | 6244.51 | +2.51% | Miss |
| Burst peak MiB | 3027.95 | 3027.95 | 3027.95 | 0% | Tie |
| Pressure TTFT ms | 6579.50 | 6752.93 | 6715.66 | +2.07% | Miss |
| Pressure steady gap ms | 143.68 | 170.04 | 139.24 | −3.09% | Pass |
| Pressure delayed gap ms | 422.12 | 419.77 | 263.59 | −37.56% | Pass |
| Pressure makespan ms | 8264.04 | 8422.08 | 8462.48 | +2.40% | Miss |
| Pressure peak MiB | 3083.3730 | 3083.3730 | 3083.2637 | −0.0035% | Pass |

## Verification and interpretation

The uploaded results/practice_v9.json and results/practice.json are byte-identical. SHA-256 is 6468e2a231b87e19d58e71190e8145988fbf62a9182c02f41b965df9d1a536fc. Run python -B compare.py from the measured checkout to reproduce V9_AUDIT.txt. The uploaded environment reports Tesla T4, torch 2.12.0+cu126, Transformers 5.15.1 and the pinned revision. All 30 trials passed the practice guards. All 9,120 token positions agreed with the archived reference. The fresh 608-position eager reference also matched. The run recorded 179 preflight comparisons. These are local checks. Official hidden results remain unknown.

V9 reached both public latency caps. Burst TTFT was 39.61% of FIFO and Pressure steady gap was 32.10% of FIFO. The three steady maxima were 131.63, 151.60 and 139.24 ms. None met 130 ms. The delayed gap fell 37.29% below paired FIFO, reversing the previous deficit. The 0.109375 MiB saving matches four fewer resident positions at 28 KiB each. Pressure still used 25.39 MiB more than FIFO.

Pressure recorded 23 exchanges, 14 recovery chunks, four accelerated decode turns and no feature projections in every optimized trial. The KV-only pair also improved steady gap from 146.16 to 131.68 ms and delayed gap from 427.49 to 277.40 ms. With no Pressure feature hits, timing differences between the two V9 arms cannot establish that removing features speeds up Pressure.

Burst recorded zero V9 interventions and 24 reprojected tokens per trial. All three optimized worst gaps were between b3 tokens one and two, spanning six b2 commits. This identifies an existing scheduling exposure. Timing differences with three trials cannot establish a causal V9 regression. Next test a bounded consecutive-service rule when another decoder has just emitted its first token. Preserve exactness and recheck every median, especially TTFT and makespan.

## Historical pre-run research log

# TwoClock V9 | When can streaming gaps shrink without increasing the next KV peak?

17 December 2026 · Private experimental log and derivations · Separate from the participant's report

## Research decision

Keep V8 as the measured incumbent. Test V9 on the official T4 configuration. The strongest result so far is a conditional scheduling effect in simulations. A broad improvement in GPU speed, cache efficiency or general inference serving is unproven. Results below are engineering observations and hypotheses. The prior V8 and earlier records follow unchanged.

**Question to test.** When output counts are exact and known, can the engine exchange a prompt block for bounded short-request service, recover the lost prompt progress, then bring forward a cache release without increasing worst active gaps? This question is narrower than optimal online scheduling. It is directly falsifiable by a trace with worse gaps, a missed timing guard or a higher memory peak.

## Objective order

1. Preserve the pinned greedy output and receipt contract. A single wrong request can eliminate that trace's latency points. Use FP16, SDPA, 128-token prompt boundaries, exact argmax and immediate host callbacks. Never use future requests, request identities or withheld cohort labels. Keep all state local to a replay.
2. Protect Burst p95 TTFT and Pressure p95 of per-stream maximum gaps. Both public p95s are maxima here. For a general Burst of 24, p95 is rank 23. Pressure uses all requests for its TTFT guard. Require both makespans and Pressure TTFT to stay within 125% of FIFO.
3. The local utility for an eligible trace is 20 × min(1, B / (2 × max(0.001,T))). Once T ≤ B/2, an extra millisecond saved earns zero additional points locally. Measured V8 reaches that cap on both public primaries. The eight hidden traces can behave differently.
4. Preserve the stricter internal gate on all nine medians. Include delayed and Burst gaps and both peak allocations even though the organizer only uses some of these for latency. Report the 130 ms goal separately. Never publish estimates as T4 measurements.

## Prior-art map and implementation boundaries

| Source | What it supports | V9 decision and research gap |
| --- | --- | --- |
| [Reservoir](https://arxiv.org/abs/2612.10091) | At 85% load on Qwen2.5-7B, reported TTFT attainment rises from 69.6% to 82.7%. Cumulative deadlines carry available time across iterations. | A single long gap dominates Pressure. Credit buys future prompt work only. Previous fast gaps never erase a missed maximum. No request can be abandoned. |
| [SLOWeave](https://arxiv.org/abs/2609.07883) | Uses an iteration-cost predictor and the earliest decode deadline. Reports 39% mixed-workload goodput gain at 25 ms and up to 3.3× at 10 ms. | V9 chooses a number of whole blocks under contention. Changing numerical chunk boundaries would require independent exactness checks. The call clock is a proxy, with no deadline guarantee. |
| [P-PAS](https://arxiv.org/abs/2608.15171) | Prefill and decode pressure jointly influence the useful token budget. | Adaptive budgets are prior art. The open issue is the cost of switching for heterogeneous traces. Compare unrestricted and guarded variants. |
| [FairBatching](https://arxiv.org/abs/2510.14392) and [token latency fairness](https://arxiv.org/abs/2609.18112) | Streaming service and prompt service compete. Individual stalls can survive an improvement in aggregate throughput. | Report every cohort and the frequency of large gaps. A short original budget is an imperfect urgency proxy. |
| [Cascade](https://arxiv.org/abs/2608.06557) | SLO headroom depends on remaining service, scheduling and KV movement. | V9 has known remaining token counts, a single GPU and no external memory tier. It forecasts local growth to a completion. |
| [Sorted-F](https://arxiv.org/abs/2508.06133) | With a fixed KV budget, heterogeneous sizes can make simple offline short-job rules arbitrarily poor. | The release calculation solves one local subproblem. It gives no approximation bound on online TTFT or makespan. |
| [General non-clairvoyant KV scheduling](https://arxiv.org/abs/2607.09248) | Real services often lack exact response lengths. | The exact-output-budget contract is central. An unknown EOS time makes this an estimation problem. |
| [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) | Chunked prefill and mixed batches address decode interference. Up to 5.6× capacity in a pipeline-parallel setting. | Serial forwards here cannot claim the paper's parallel speedups. |
| [vLLM](https://arxiv.org/abs/2309.06180), [current scheduling documentation](https://docs.vllm.ai/en/latest/configuration/optimization/) and [SGLang](https://arxiv.org/abs/2312.07104) | Paged KV, decode priority, chunked prefill and prefix trees are established. | V9 copies bounded aligned prefixes. It neither implements paging nor outperforms these systems on matched evidence. |
| [HCache](https://arxiv.org/abs/2410.05004) and [Apt-Serve](https://arxiv.org/abs/2504.07494) | Intermediate activation restoration and hybrid cache scheduling. Reported maxima include 5.73× TTFT speedup versus recomputation and 8.8× effective throughput respectively. | V8's final-vector replay scores a completed identical continuation. No transformer restoration occurs. V9 tests scheduling with and without that dependency. |
| [ChunkAttention](https://arxiv.org/abs/2402.15220) | 3.2–4.8× kernel speedup at 1,024–4,096 shared tokens. | Even the shortest tested shared length exceeds this track's prompt ceiling. Preserve the oracle attention path. |
| [Vosti](https://arxiv.org/abs/2609.38981) and [cache-path divergence](https://arxiv.org/abs/2609.04748) | Scheduling, kernel selection and cache trajectories can affect logits. Formal guarantees require stronger invariants than equal outputs on fixed examples. | Local full-logit canaries, isolated eager responses and randomized integer testing are distinct evidence levels. Avoid quantization, lossy eviction and altered attention kernels here. |
| [Etalon](https://arxiv.org/abs/2407.07000) | Streaming fluidity captures experienced interruptions beyond aggregate latency. | Record p95 over pooled gaps and counts above 130 ms. These are simple diagnostics, not the Etalon index. |

The studies have different objectives, models, runtime stacks and baselines. None supplies an apples-to-apples public IICPC ranking. The search used paper abstracts, full-text search, implementation documentation and the supplied participant materials. This is a targeted prior-art review. No claim of exhaustive coverage, patent novelty or peer review.

## Derivation A · A two-turn exchange

For a persistent decoder in a fixed-order round, its gap includes work after its previous commit plus work before and including its next commit. With a stable set of m regular decoders, equal decode cost d, a serialized prefill p and k short turns between those commits, G = m d + p + k d + overhead. With a choice between a block and at most two short turns, the corresponding extra cost is bounded by max(p, 2d) in that simplified round. The avoided collision is min(p, 2d) when both would otherwise occur. The bound assumes fixed order, constant costs and no other events. It is not a wall-clock guarantee.

With four regular decoders, d = 21 ms and p = 37 ms, one block plus one short turn gives 142 ms. Separate service yields 121 or 126 ms before jitter. For a 130 ms goal, a six-decode interval allows d ≤ 21.67 ms at zero overhead. A slower call, one host stall or different turn order can exhaust that margin. The final simulation missed 130 ms in all 200 trials despite a large relative improvement.

The exchange enters only if there are at least two remaining regular decoders, six queued prompts, at least two outstanding 128-token blocks per queued prompt on average, at most four requested outputs per block in aggregate, and the largest short or queued original budget is at most half the smallest regular budget. The engine uses only current state. After entry it stays active through contention. No request is removed. The oldest short age of six model calls, three queued short decoders, or an empty prefill queue triggers short service. Up to two short decodes take that turn. A withdrawn prompt opportunity earns one credit capped at 48. This is accounting in calls, not milliseconds.

Recovery waits until no active decoder exceeds the observed short-budget ceiling and skips age-priority rounds. At most four blocks of one head are processed per recovery step, spending one credit per extra block. A soft space check suppresses prefill if an active decoder can make progress. It does not cap all active cache allocations. Ongoing decodes and ordinary prefills can exceed it. With finite requests and finite output counts, withholding a prompt during productive decode cannot freeze all work indefinitely. This argument alone cannot prove the 90-second guard.

## Derivation B · Exact local growth to first completion

Consider a queue of n real KV owners in fixed round-robin order, no new work, equal per-token KV increments, no other transfers, and a nonempty remaining budget for each owner. Let h be the smallest remaining count and j the one-based index of its first occurrence. Let L be the count of live positions just after an ordinary round. The first release occurs after n(h−1)+j appends. The predicted peak immediately before it is L+n(h−1)+j. Include the final append because the cache survives through the commit.

Move q service turns of that owner ahead of the next round, preserving its original position for future rounds. For 0 ≤ q < h the peak becomes L+q+n(h−q−1)+j. Each such turn removes n−1 intervening appends. At q=h the owner completes immediately after q appends, a separate boundary case. With a soft budget C and n>1 the first useful candidate is ceil(max(0,L+n(h−1)+j−C)/(n−1)). V9 limits the advance to two turns and at most h. It recomputes the estimate on a later step. A cap can leave the peak above C. Feature-only streams consume service time but append no KV.

Example with n=5, h=4, j=2 and L=3866. Ordinary service needs 17 appends and reaches 3883. Two extra turns reduce this local prediction to 3875. Actual wall time depends on which owner is served. An extra turn can harm someone else's gap. The proof covers the next release only. The forecast is useful when the peak actually occurs there.

proof_v9.py checked 131,485 combinations of 2–6 owners, remaining counts 1–6 and legal advances 0–2. This verifies the counting identity by enumeration, independent of the simulator. It does not formally verify PyTorch, CUDA or every Engine path. The scheduler restores the owner's order after extra service if it remains active. No future arrivals are presupposed by the decision.

## Derivation C · Cache economics

The [model configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json) gives 28 layers, 2 KV heads, 12 query heads and 1,536 hidden units. Head width is 128. Per-position FP16 KV payload is 2 × 28 × 2 × 128 × 2 = 28,672 bytes. A 128-token block is 3.5 MiB. A 106 MiB working target admits floor(106 × 1024 / 28) = 3,876 positions. This is an empirically tuned soft target. Dynamic concatenation, copied prefixes, temporary tensors, graphs and allocator fragmentation can dominate the true peak.

A normalized FP16 vector consumes 3,072 bytes. A 24-token feature history needs 72 KiB. Packed int32 answers need 96 bytes, a 768-fold payload difference. A GPU projection recomputes the head, leaving transformer work reused. Given fixed greedy outputs and unrestricted response reuse, there is no storage advantage over an ID table. Response reuse is outside the adapter and timing path.

Let p be the probability that an already waiting match consumes a complete bank, C the cost of otherwise required model work after ordinary prefix reuse, H the cost of all new projections, R the recording overhead, and M the opportunity cost of extra storage in compatible time units. Expected savings are p(C−H)−R−M. If C>H, break-even requires p>(R+M)/(C−H). A duplicate fraction cannot substitute for p. The existing bank is single-use, single-pair and sensitive to overlap. Collect failed recordings and their dwell times before fitting this model on GPU. A paper-grade follow-up would compare a bank against response reuse only as a separate, explicitly permitted research control.

## Search, ablation and disconfirmation

All times below are from local simulations unless explicitly marked T4. The same random seed pairs policies by service-call index. Calls can change type and owner. The timing model charges 20+3n/768 ms for a decode at context n, 37/39 ms for silent/final prompt chunks, 2.3 ms for a prefix fork and 4 ms per projection. Default jitter is uniform ±20% on model calls. Topic IDs stand in for public token prefixes. The simulator computes a stateful integer recurrence and checks it against a separate sequential oracle. It has no GPU kernels, real allocator, thermal state, IPC or Python service overhead. Bootstrap intervals are percentiles of 1,000 resampled paired medians over seeds. They quantify simulation variability only.

| Branch | Evidence | Decision |
| --- | --- | --- |
| Tight KV cap or slow recovery | Without extra recovery, simulated TTFT rises from 6741.33 to 7387.04 ms while residency falls from 3875 to 2989 positions. | Keep bounded recovery. Avoid claiming simultaneous large memory savings. |
| Discrete search | 5 age settings × 3 decode widths × 3 queue thresholds × 5 recovery widths × 5 soft budgets = 1,125 policies. Eight service seeds each with 21 ms decode. 159 settings were nondominated on four metrics ignoring makespan, including ties. 26 passed the exploration filter allowing 0.5% span noise. 17 met all five rounded proxy ceilings. | Select age 6, two turns, threshold 3, recovery 4, 3876 positions. This is the first tied minimum of the sum of normalized TTFT, steady, delayed and position costs among screen hits. Search tolerances never enter promotion. |
| Unrestricted switching | Earlier development incurred 275 TTFT regressions among 1,000 randomized Burst traces. The light guard reduced losses, yet still exposed 99 of 500 mixed traces to >10% TTFT regressions. Different development samples prevent a causal comparison. | Backtrack and test a minimum backlog on common seeds. Preserve the logs. |
| Entry sensitivity | On 200 development traces, moving minimum backlog from 1 to 6 reduced >10% TTFT losses from 56 to 5. Steady wins fell from 200 to 137. | Use six for this conservative candidate. The threshold is an empirical tradeoff. |
| Fixed public shape | 200 new Pressure seeds. Paired median shifts were −70.39 ms TTFT, −16.97 ms steady, −177.76 ms delayed and −4 logical positions. Makespan interval spans zero. All 100 Burst pairs tied. | Attempt the matched T4 experiment. An apparent small Burst gain on hardware could be ordinary run variation. |
| Removing the extra release turns | In the same Pressure experiment, residency rises from 3875 to 3895 positions with no material median TTFT or gap difference. | The release mechanism accounts for 20 positions against its own ablation. Net gain against V8 is only four. |
| Cost perturbations | In the 1.25× prompt cost arm all 100 steady gaps improve. With 1% probability of a 45 ms stall per model call, 82 steady comparisons improve, one ties and 17 regress. | Keep a future timing-residual controller separate. No hard real-time claim. |
| Independent mixed family | 500 traces, 7–24 arrivals, four 1–280-token initial prompts, 385–768-token later prompts, variable budgets and offsets through 2 s. V9 switched in 354 traces. Steady improved 338 times and never regressed. Median paired shift −11.05 ms [−13.26, −9.32]. Delayed improved 353 times and regressed once. TTFT regressed 200 times, including six >10% versus 123 unrestricted. | The primary benefit costs TTFT in a significant fraction. Median of paired TTFT changes was zero while the marginal medians differed by 138.97 ms. Preserve both estimands. |
| Heterogeneous families | In 1,000 randomized traces per family, the policy entered once on Burst, causing a loss, and never on Pressure. | The guard makes V9 specialized. Broad dominance is unsupported. |
| Synthetic FIFO comparison | scores_v9.py assumes 34 ms decode, 39 ms prompt and single-trial synthetic ratios. Mixed utility averaged 17.488 for V8, 18.672 for guarded V9 and 19.637 unrestricted. Heterogeneous Burst averages were 16.806, 16.803 and 16.304. Unrestricted incurred one heterogeneous Pressure guard failure. | Unrestricted produced a better mean on some families. We chose the conservative arm to protect Burst and TTFT. This is a proxy, never an official prediction. |
| Dense null experiment | Four panels of 500 synthetic traces varied near-limit prompts, output budgets and arrivals. The extra-release rule never fired. The panels share seeds. The 0 label means uniform budgets within each class and 768-token delayed prompts. | The forecast alone cannot guarantee a reachable intervention. Additional negative results belong in the evidence. |
| Deterministic boundary sweep | 704 regular shapes with 7–14 delayed arrivals, 10–20 short outputs and 36–64 regular outputs in steps of four. The policy entered 688 times. The extra release fired 71 times, lowering the peak in 65 by up to 28 positions and tying six. Delayed maximum tied in all 71. | This identifies a narrow activation region. It is a local sensitivity study, not independent validation. |

## Duplicate-frequency experiment

Each condition contains 40 synthetic traces of 20 requests released together. Late list entries copy initial entries. Prompt IDs are independently sampled for the original entries. The table gives actual feature hits and median simulated makespan in milliseconds. The offline complete-answer comparison in duplicate_control_v9.py assumes every repeated item has an available complete result. This is an upper bound on matches, with no timing or legality implication.

| Duplicate fraction | Hits / repeated | V9 | V9 KV only | Recompute |
| --- | ---: | ---: | ---: | ---: |
| 0% | 0 / 0 | 16488.89 | 16488.89 | 16488.89 |
| 5% | 40 / 40 | 15781.59 | 16232.03 | 16307.19 |
| 10% | 40 / 80 | 15867.80 | 16380.44 | 16522.40 |
| 25% | 40 / 200 | 15214.34 | 15891.22 | 16034.44 |
| 50% | 21 / 400 | 15982.13 | 16239.51 | 16922.45 |

The generator changes the mix of lengths when it replaces requests. Compare arms within each row. A causal rate curve needs length-matched originals, randomized order and arrival-stratified duplicates. The simulator omits feature recording cost. At 50% the delayed or non-steady maximum is 399.45 ms with features and 391.38 ms with KV only. Even this favorable model does not make features a universal win.

## Experiments requiring hardware

1. Run the paired practice notebook first. Check all 30 receipts, 179 full-logit comparisons and isolated local eager outputs. A failure stops promotion. Inspect the three raw maxima and repeated timing outliers. Hold out entire T4 sessions for confirmation. The official oracle and IPC timestamps remain independent.
2. Outside scoring, run gpu_lab_v9.py with --full on fresh hardware. It rotates seven arms, stores input rows and raw callbacks, compares every token to a fresh eager run and records allocator and NVML energy diagnostics when supported. A missing or nonincreasing counter produces null. Use exclusive access, record power/clock state and compare active time and idle-adjusted energy separately. Peak reserved minus allocated is not a fragmentation measurement. Inspect inactive splits and capture memory timelines. Use a separate profiler pass for DRAM traffic, kernel times and launch stalls.
3. Pre-register a primary paired contrast per family, freeze the candidate, and collect independent session-level estimates. For a preliminary 80%-power paired mean design at two-sided 5%, n ≈ 7.84 × (σΔ/δ)². With hypothetical session SD 15 ms and a 10 ms effect, plan at least 18 sessions. At SD 30 ms this rises to 71. Re-estimate on pilots. For worst-gap medians, use blocked resampling by session and trace and a power simulation. Never treat individual tokens as independent samples. Publish nulls, paired losses, confidence intervals and session exclusions.
4. Hold out prompt content, length distributions, burstiness and hit rate separately. Add compatible 0.5B and 7B Qwen2.5 checkpoints with pinned revisions on higher-memory GPUs. Recalculate KV bytes and the cost model before interpreting results. Use the untouched target and pinned T4 only for competition data.
5. Compare vLLM and SGLang separately with identical input IDs, target weights, precision, no early EOS, deterministic decoding, a maximum of eight active sequences and equivalent streaming callbacks. Keep queueing and compute inside the same timing boundary. Compare prefix on/off and answer caching disabled. Report every mismatch. A runtime unable to reproduce the oracle belongs in a separate compatibility table. No matched runtime comparison has been executed.
6. Evaluate timing-adaptive recovery against the present call-count policy. Predict a conservative per-block cost from completed work only. Admit a block only when remaining gap slack exceeds block cost plus an empirical upper-tail error reserve and downstream service. Test clock-reading and synchronization overhead before adopting it. Cumulative slack alone cannot bound a maximum. Hardware profiling should precede speculative decoding, graphing the prompt path or changing KV layout. These alternatives introduce extra memory or new numerical paths and remain untested.

**Research verdict.** The potential contribution is the measurable interaction of call-level arbitration, prompt recovery and a closed-form local cache-release forecast under a strict serial exact-greedy contract. Existing work covers each surrounding idea. The counting identity is elementary. Its practical value depends on intervention frequency and measured memory behavior. A credible paper needs independent GPU replication, matched systems, a clear selection protocol and evidence that gains extend beyond a narrow shape neighborhood. The present artifact is a falsifiable prototype.

## Prior checkpoints

# TwoClock V8 | Prior art and novelty assessment

17 December 2026 · Private engineering notes. This review is separate from the participant-authored report. It covers the measured V8 build and does not change the code or the version frozen in the measured ZIP.

**Verdict.** V8 is the measured public leader among our builds. Its strongest original engineering choice is the combination of a bounded same-replay hidden-vector history for a waiting identical prompt, fresh per-turn GPU projection and queue-aware fallback. The evidence does not establish an unprecedented algorithm, a production ranking or an official score. V6 remains the conservative fallback pending interpretation of reuse rules.

## Closest work

| Source | Reported evidence | Boundary of the comparison |
| --- | --- | --- |
| [PagedAttention, SOSP 2023](https://arxiv.org/abs/2309.06180) | 2–4× throughput at comparable latency against the paper's baselines | V8 copies aligned prefixes into independent dynamic caches. It implements no paged allocator. |
| [SGLang](https://arxiv.org/abs/2312.07104) | Up to 6.4× throughput across tested applications | RadixAttention already exploits shared prefixes. The headline includes additional system features. |
| [ChunkAttention, ACL 2024](https://arxiv.org/abs/2402.15220) | 3.2–4.8× attention-kernel speedup at 1,024–4,096 shared tokens | V8's maximum input length is 768. Its copy diagnostic measures a different operation. |
| [Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) | 2.6× capacity against vLLM on Mistral-7B and one A100 | Both manage prompt interference. V8 uses serial forwards and a specific deferral after an optional decode. |
| [HCache](https://arxiv.org/abs/2410.05004) | Up to 1.93× TTFT speedup over KV offload, 5.73× over recomputation | Restores context from intermediate activations. V8 uses final normalized vectors to rescore an identical continuation. |
| [Apt-Serve](https://arxiv.org/abs/2504.07494) | Up to 8.8× effective throughput on models from 13B to 66B | Hybrid hidden-state and KV storage with adaptive scheduling is established prior art. Input-state reuse serves another purpose. |
| [SLOWeave, September 2026 preprint](https://arxiv.org/abs/2609.07883) | 39% mixed-workload goodput gain at a 25 ms time-per-output-token target | Predicts feasible chunk sizes. V8 counts intervening calls with fixed 128-token boundaries. |
| [Reservoir, December 2026 preprint](https://arxiv.org/abs/2612.10091) | 19.9% greater goodput at 85% load on Qwen2.5-7B, TTFT attainment 69.6% to 82.7% | Uses cumulative deadlines and reserves. V8 has no measured-time controller. |
| [Vosti, September 2026 preprint](https://arxiv.org/abs/2609.38981) | Reports bitwise equality across tested execution variations and formal verification under its specification | V8 has finite local regression checks. No formal guarantee follows. |
| [Etalon](https://arxiv.org/abs/2407.07000) | Proposes a fluidity index for streaming | V8's worst steady gap captures the largest pause. It omits frequency and duration of other deadline misses. |

The research sources report their own baselines. Goodput counts work meeting a service objective. Throughput, kernel time, capacity and worst gaps cannot be ranked on one scale. The search covered paper abstracts, full-text index queries, systems documentation, open-source issue discussions and the named challenge. No matching public competitor trace was found. Absence from this search is not a novelty guarantee.

## Production overlap

- [vLLM automatic prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) targets prefill. [Piecewise graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/) also leave unsupported work such as attention eager. These are established design patterns.
- [Selective logits discussion](https://github.com/vllm-project/vllm-metal/issues/525) documents upstream selection of hidden rows before projection. V8 skips the last-row projection altogether for nonfinal chunks. This is a narrower application of demand-driven projection.
- [LiteLLM response caching](https://docs.litellm.ai/docs/proxy/caching) already avoids redundant generation on identical requests. [vLLM hidden-state discussion](https://github.com/vllm-project/vllm/issues/26839) concerns pooling, not generation. These are adjacent approaches. Neither alone establishes that the complete V8 execution policy is standard.
- [Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json) gives 1,536 hidden dimensions. At FP16 the 24 saved vectors require 73,728 bytes, compared with 96 bytes for 24 int32 token IDs. These are payload sizes before allocator overhead. At fixed greedy settings V8 spends extra memory and projection work over a direct answer cache. A fresh output projection does not independently rerun the transformer.

## Reading our results

The source is the archived practice_v8.json. Three median Burst makespans were 11,392.57 ms for FIFO, 6,687.11 ms for V8 without feature reuse and 6,091.52 ms for V8. The 8.91% reduction versus ablation occurred with one eligible 512-token repeat per trial and 24 projected tokens. Every full V8 Burst run completed faster than every corresponding ablation run. The three paired reductions varied. The effect does not establish gains on novel prompts.

Pressure had zero complete repeats. The ablation already reached 151.35 ms steady gap versus 143.68 ms for V8. The ablation's delayed gap was lower at 416.78 versus 422.12 ms. No Pressure benefit can be attributed to duplicate hits. Versus FIFO the V8 delayed gap rose 20.67% and Pressure peak allocation rose 25.50 MiB. The nine-metric win applies to V6 and V7.

## Experiments that could change the verdict

1. Sweep eligible repeat rates of 0%, 5%, 10%, 25% and 50% with unseen prompt families, late arrivals, mismatched budgets and early starts. Record attempted captures, completed matches, discarded bytes and the latency cost per miss.
2. Compare recomputation, KV-only reuse, V8 features and an offline direct-ID cache as a lower-cost research control. Keep any response-cache control outside judging. Ask the organizer specifically about reprojecting generated hidden states.
3. Compare vLLM and SGLang on the same T4 with identical weights, prompts, release trigger, output lengths, token equality checks, stream timestamps and peak allocation. Label any backend or precision changes. Reject comparisons that change the task.
4. Keep the prescribed three public runs. For independent research add repeated counterbalanced sessions, paired uncertainty intervals across independent traces, and per-user gap violations. Repeated token positions within a single trace are correlated.
5. Retain V8 as the internal performance reference, and retain the measured V6 fallback. A public system claim requires matched evidence. A novelty claim requires a stronger distinction from ordinary response caching.

---

# TwoClock V8 | Selective output projection and exact duplicate reuse

**V8 leads the measured public comparison.** [V8_STATUS.md](V8_STATUS.md) records the promotion criteria. The design changes computation while holding V7 scheduling fixed. The paired V7 run previously had a 245.00 ms Burst makespan disadvantage versus V6, despite identical request commit order. The cause is unresolved.

## T4 follow-up

See [V8_STATUS.md](V8_STATUS.md) for the complete table. All nine thresholds passed. The paired savings from skipping a nonfinal projection were 2.705, 1.677 and 1.801 ms at prefix lengths 0, 128 and 512. On Burst the full V8 makespan was 6091.52 ms versus 6687.11 ms without duplicate reuse. Each run found one exact duplicate. The difference includes changes in scheduling and runtime variation, and cannot be assumed on distinct prompts. No Pressure trial used duplicate reuse. The best steady-gap median was 143.68 ms and all three worst pauses occurred on s0. Avoid attributing the Pressure differences to the inactive duplicate path. The offline projections below remain historical.

## Two isolated comparisons

1. V7 versus the V8 ablation tests omission of the vocabulary head on nonfinal prompt chunks. The transformer still updates every layer. The final prompt chunk and every decode still produce a GPU prediction. With V7 reuse counts, 14 Burst and 36 Pressure calls omit a head. Run python -B sensitivity_v8.py for historical break-even arithmetic. Recovering 245 ms with just 14 skips would take 17.5 ms each if all other costs were fixed. The notebook measures paired head costs separately at three cache lengths.
2. The V8 ablation versus full V8 tests exact duplicate reuse. At the first prediction, an already arrived, untouched request must match every prompt ID and the full output budget. Only one pair can be recording at a time. The source snapshots one normalized hidden vector per output before the next graph replay can overwrite scratch storage. The destination can use these features only when all positions are present. Otherwise it executes the ordinary path. The first prediction uses the identical prompt. Inductively, identical greedy outputs imply an identical next context for this deterministic target. Every destination position is projected anew on the assigned GPU. No text, logits or CPU token sequence is stored for replay. Feature tensors cost one FP16 hidden vector per position plus allocation overhead. They are released on completion or cancellation of the matching opportunity.

The experiment tests the interpretation that the kit permits reuse of exact causal prefixes already computed during the same replay, including identical greedy continuations. This goes beyond reuse of input-only KV. Check with the organizer before relying on the extension for submission. The ablation remains available independently. The engine never inspects fixture labels, future arrivals or historical outputs.

## Validation and uncertainty

The preflight covers 103 graph checks, 20 prefix checks, 24 selective-projection checks, 16 source and 16 duplicate full-vector comparisons. The replay audit accounts for 9,120 emitted positions, including repeated trials, plus skipped projections, completed duplicates, graph calls and prompt coverage. The control order rotates. Three observations cannot establish statistical significance.

Run python -B screen_v8.py to reproduce screen_v8.txt. The screen uses synthetic public-shaped prompts and 200 seeds per scenario. Decode and prefill cost 21 and 39 ms with ±20% jitter. Copy costs 2.3 ms. The central case assumes 4 ms per duplicate projection and 2 ms saved per skipped head. The cautious case assumes 10 ms and zero savings. These are hypothetical inputs, not measured kernel costs. The cautious case misses the historical Burst makespan and gap ceilings. Pressure has no matching full prompts in this screen. V8 therefore gets no modeled duplicate benefit there. The GPU measurement and memory audit are essential.

---

# TwoClock V7 | Separating new prefill from optional decode

17 December 2026. [V7_STATUS.md](V7_STATUS.md) records the completed T4 checks. Prior research and V6 results follow below.

## Measured follow-up

V7 recorded 156.47 ms versus the projected 152.77 ms. Its measured improvement against paired V6 was 6.72%. The old s3 stall fell below 130 ms in every trial, but the slowest intervals shifted to s0. The rule ran once per Pressure trial and never on Burst. All three paired Burst commit sequences matched while first-token timings worsened in every pair. Preserve this regression and replicate before assigning a cause. See [trace_v7.txt](trace_v7.txt) and [V7_AUDIT.txt](V7_AUDIT.txt). Earlier simulations below remain estimates.

## Prior art and comparability

- [vLLM tuning](https://docs.vllm.ai/en/stable/configuration/optimization/) describes prioritizing decodes and spending the remaining token budget on prompt chunks. [Automatic prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) already reuses complete blocks.
- [Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) uses chunked prefill and batch scheduling to manage interference. Its hardware, models and throughput objectives differ from this T4 practice comparison.
- [Tokens in the Bank, December 2026 preprint](https://arxiv.org/abs/2612.10091) studies cumulative deadlines and slack reserves. V7 uses one queue transition and an existing optional-turn flag. It makes no latency guarantee and has no adaptive wall-clock predictor.
- [IICPC](https://hackathon.iicpc.com/) describes held-out evaluation. Searching for the track title, Pressure, TTFT and published results did not surface a competing run matching the checkpoint, GPU, fixed lengths, release trigger and worst-gap definition. Average inter-token latency or throughput cannot rank this result. No novelty or leaderboard claim is supported.

## Offline evidence

The initial policy withheld optional short turns whenever prefill was already active. In 1,000 variable-budget Pressure simulations that pushed the delayed maximum gap more than 5% above V6 in 222 cases. The narrower policy leaves existing queues alone and only delays the first chunk of a newly opened queue. This reduced that count to 16 on the same seeds. This is exploratory selection on a shared sample.

Run python -B replay_v7.py to reconstruct the three V6 Pressure callback streams to within 0.001 ms and reassign chronological prefill and decode costs under V7. The split of intervals containing invisible prefill work was varied between 45%, 60% and 70%. The projected median steady gap was 152.77 ms in each split. Copy cost is already embedded in the recorded V6 intervals. Other Pressure medians were unchanged by this model. The projections assume service costs transfer between requests. They cannot capture GPU jitter, kernel timing changes or memory peaks. Burst arrival timing within silent chunks could not be reconstructed reliably from these callbacks, so the recorded replay covers Pressure only.

Run python -B screen_v7.py for 3,000 paired synthetic traces. The public-shape inputs use 500 seeds per workload, then 1,000 variable-budget cases per workload. Model calls cost 20 ms for decode and 40 ms for prefill with uniform ±30% variation and a 2.3 ms copy cost. Matching topic indices simulate shared prefixes only offline. See screen_v7.txt for all comparisons and initial_screen_v7.txt for the discarded policy. Neither source of estimates substitutes for the same-session T4 comparison.

---

# TwoClock V6 | Exact block reuse and waiting time

**Engineering log · 17 December 2026.** This page records the decision process, test evidence and open risks. V6 now has measured T4 results. The simulations below are preserved as pre-run estimates. The historical V5 and V4 notes follow below.

## Measured follow-up

See [V6_STATUS.md](V6_STATUS.md) and [V6_AUDIT.txt](V6_AUDIT.txt) for all controls. The V6 run measured 3429.00 ms Burst TTFT versus 3363.90 projected and 197.70 ms Burst worst gap versus 198.21 projected. Pressure steady gap was 163.78 ms versus 159.18 projected. The isolated KV copy medians exceeded the central 1 ms assumption at all five lengths. They still beat recomputation at each size.

The V6 scheduler without reuse already reduced Burst pauses but increased first-token latency against V5. Reuse recovered that cost on the public prompts. The Pressure steady regression remained with reuse disabled. In all three optimized trials one extra short turn coincided with a prefill during the largest steady gap. The offline reconstruction in inspect_pressure_v6.py uses topic-derived synthetic prefixes and verifies commit order against the archived callbacks. Its internal forward numbers are reconstructed, not directly timed GPU events. Test the overlap in isolation before changing the cache. Preserve V5 and V6 measurements.

## What the kit requires

The participant brief and evaluation sheet in the supplied kit govern the experiment. A single hosted Colab T4, the pinned Qwen2.5-1.5B base target in FP16 and the prescribed stack are required. The eight hidden traces vary prompt content, release times, lengths and budgets. A queue may contain 24 requests. At most eight may be active. Each request may emit at most eight synchronous integer tokens per step through its full budget. The driver withholds the steady label. Caching may use prompt information already seen within this replay. The next replay must start empty.

For Burst, optimize p95 time from scheduled arrival to first commit. For Pressure, take the maximum consecutive pause in each of four steady streams and nearest-rank p95 over those four maxima. The latter is the largest of the four. The earliest fourth steady commit triggers delayed arrivals. Median makespan must stay at or below 125% of the matching baseline on both workloads. Pressure first-token p95 has the same guard. All three runs must match the oracle for latency eligibility. Half the baseline primary latency reaches the per-trace scoring cap. Official correctness uses the worst exact-request fraction across three trials per trace.

V5 was already inside both public latency caps. Its Burst worst pause grew to 413.21 ms, against 182.80 ms for paired V4. The main opportunity was to reduce that pause while preserving the scored metrics. The T4 comparison is designed to reject a regression even when the public formula hides it.

## Research decisions

| Hypothesis and evidence | Decision for this round | How to challenge it |
| --- | --- | --- |
| [SGLang and RadixAttention](https://arxiv.org/abs/2312.07104) and [ChunkAttention](https://arxiv.org/abs/2402.15220) exploit prefix structure. [vLLM’s implementation notes](https://docs.vllm.ai/en/stable/design/prefix_caching/) describe full-block caching. | Scan at most eight active streams for exact token equality. Copy a matching prefix and leave the destination’s last prompt chunk intact. No radix tree or hash collision risk is needed at this scale. | Compare full V6 against the identical scheduler with reuse disabled. Check hit count, recomputed tokens, actual copy time and memory. |
| [Transformers 5.15.1 cache internals](https://huggingface.co/docs/transformers/v5.15.1/cache_explanation) and the [DynamicCache API](https://huggingface.co/docs/transformers/v5.15.1/internal/generation_utils) describe layer storage and append behavior. | Clone keys and values along the sequence axis into a fresh DynamicCache. Protect the donor from subsequent child writes. | Verify separate storage pointers, layer content, position advancement and full logits after unequal suffixes and three generated steps. |
| [Fairness in Serving Large Language Models](https://www.usenix.org/conference/osdi24/presentation/sheng) tracks service across clients. [Etalon](https://arxiv.org/abs/2407.07000) studies streaming experience. | Use intervening model calls as a cheap waiting-time signal. Log gaps outside the scored streams. This heuristic has no formal fairness bound and does not implement VTC or the fluidity index. | V5 policy versus V6 without reuse separates the effect of scheduling. Inspect high-percentile delays and individual stalls. |
| [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) studies chunked prefill and decode interference. [PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.12/notes/numerical_accuracy.html) explains why changing batching may alter floating-point results. | Keep one request per forward and preserve every original 128-token boundary. Use scheduling to change which request runs next. | Interleave unequal lengths. Reject any mismatch against the single-request reference. |
| [PagedAttention](https://arxiv.org/abs/2309.06180) and [vAttention](https://arxiv.org/abs/2405.04437) study memory placement and fragmentation. | Defer a custom allocator. The public V5 peaks are about 3 GiB and occupancy is bounded by eight active streams. Replacing attention adds numerical and deployment risk. | Profile memory traffic and allocator stalls on the pinned T4 before changing cache layout. |
| [KIVI](https://arxiv.org/abs/2402.02750) compresses KV data. [SpecInfer](https://arxiv.org/abs/2305.09781) explores speculative verification. | Avoid lossy cache compression, eviction of required context, and changed verification shapes in this build. Quality preservation in another evaluation cannot certify each greedy token here. | Revisit only with an exact verification path and T4 evidence that the saved work exceeds overhead. |

The thresholds below are engineering choices from this project. The cited sources supply context. No paper’s benchmark speedup is transferred to this hardware.

## Invariants and example

For source prompt length S and destination length D, the largest eligible prefix is 128 times the integer part of min(S, D−1) divided by 128. Decrease by a block until the token arrays match from position zero. A disagreement at index 127 prevents reuse. A disagreement at index 128 allows the first 128 positions. A 512-token identical prompt can reuse 384 positions. A 513-token destination can reuse 512, then its single-token tail still follows the prefill path.

Causal attention at a prefix position cannot depend on later prompt tokens. The pinned model uses full attention, and both requests use identical chunk boundaries and positions for the reused part. Every copy excludes generated positions. Every child has independent storage. The final target prefill produces token one. This gives a reason to expect equality, which the notebook tests numerically.

On completion, a source can reserve one branch for an already arrived, untouched destination. Total outstanding reservations are at most 512 positions. The destination consumes its reservation exactly once. An unreserved destination can use an active decoder. The retained pool can hold a shorter match than a later donor would offer. Hidden prompts can also be entirely distinct. In either case ordinary prefill remains correct. Logical resident positions count active and retained positions at model-call boundaries. Allocator transients during clone and concatenation are visible only in the measured memory peak.

## Scheduling experiment

When requests wait, a decoder exists, all arrived original output budgets agree and at least seven requests are unfinished, run at most six decode calls. Choose the decoder nearest completion, preferring the longer prompt on ties. Once the oldest decoder has waited at least max(6, floor(1.5 × decoder count)) intervening model calls, give it priority. Re-evaluate after every call. Admit longer waiting prompts first in these rounds. For mixed sizes, preserve V5 rotation, with a second short-stream turn when the next candidate has waited 12 calls. No clock is read to identify a workload. Calls differ in cost, so this is a soft priority rule.

A first prototype used a fixed six-call threshold. It reduced pauses but increased equal-budget Pressure median first-token time from about 3.49 s to 4.90 s in the first 2,500 cases of that class. With many decoders almost every call went to the oldest stream, which delayed releasing a slot. The scaled rule leaves some turns for early completions. A blanket extra short turn in the mixed queue also increased simulated steady gaps. The final rule restricts those extra turns to aged streams.

## Reproducible offline checks

Run `python -B replay_v6.py`. The program reconstructs V5 callback intervals from the three archived optimized trials. For an interval with unobserved prefill calls it assigns half to those calls and half to the terminating call. It preserves chronological service samples by call type. Replaying the V5 schedule must reconstruct every original callback within 0.001 ms. Alternative schedules consume samples in a different order. Matching public topic indices stand in for shared token sequences in this simulation only. The judge adapter receives actual token IDs and never reads the manifest. Copying costs 1 ms per branch in the central scenario.

| Arm | Burst TTFT | Burst max gap | Pressure TTFT | Steady gap | Delayed gap | Burst / Pressure resident positions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V5 reconstructed | 3,484.90 | 413.21 | 6,897.75 | 159.18 | 534.34 | 2,618 / 4,257 |
| V5 plus prefix reuse only | 3,426.27 | 395.58 | 6,781.90 | 157.13 | 548.66 | 2,622 / 4,263 |
| V6 without prefix reuse | 3,837.02 | 198.21 | 6,993.71 | 164.69 | 441.74 | 2,544 / 3,872 |
| V6 combined | 3,363.90 | 198.21 | 6,875.67 | 159.18 | 464.97 | 2,559 / 3,879 |

Times are estimated medians in ms. In these public shapes 512 prompt positions were reused per workload. First-token gains can evaporate if prefixes are missing. Reuse by itself worsened the delayed gap. Scheduling by itself raised the first-token estimate on both workloads. Only the real paired run can resolve the combined tradeoff.

Run `python -B sensitivity_v6.py` for 36 scenarios per workload. It varies the silent interval split, overall service rate and copy costs from 0.25 to 10 ms. Burst maximum gap fell by 185–247 ms in the sweep. Pressure steady gap moved by about 0 to +13.69 ms and first-token latency improved in 27 of 36 scenarios. These are sensitivity ranges from the same three traces. They are not confidence intervals.

Run `python -B stress_v6.py` for 10,000 fresh paired traces, seeds 134000 through 143999. Each trace uses 20 ms decode and 40 ms prefill service, uniform ±30% jitter and 1 ms per copy. Synthetic budgets, prompt sharing, near misses, lengths, arrival offsets and pressure triggers vary. The simulator checks completion, exact output counts, the callback limit, conservation of prompt positions and drained state. Toy-model token correctness is tested separately. No GPU computation occurs.

| Group of 2,500 | Median TTFT V5 → V6, ms | Median gap V5 → V6, ms | Gap >5% worse | Peak positions >5% worse |
| --- | ---: | ---: | ---: | ---: |
| Burst, equal budgets | 1,699 → 1,320 | 249 → 209 | 85 | 827 |
| Burst, variable budgets | 2,429 → 2,005 | 266 → 271 | 210 | 409 |
| Pressure, equal budgets | 3,856 → 4,131 | 333 → 275 | 113 | 1,181 |
| Pressure, variable budgets | 4,345 → 3,914 | 189 → 191 | 364 | 451 |

For Burst the diagnostic gap covers all streams. For Pressure it covers steady streams. No simulated makespan increased by more than 5% versus V5. Memory preservation and steady latency remain open risks. See replay_v6.txt, sensitivity_v6.txt and stress_v6.txt for the full offline output.

## What changes the decision

The 24-trial notebook rotates the three required modes and interleaves the V5 policy control. Compare all medians, raw gaps, guard margins and counter activity. A high reuse count with little end-to-end gain suggests the remaining delay is scheduling or decoding. A slow fork microbenchmark questions the value of short-prefix copies. Whole-vector preflight failures require inspecting the first changed layer, prefix position and suffix shape before considering latency. Keep V5 while any material regression is unresolved. The participant must independently interpret the real run in the required hand-typed report.

---

# TwoClock V5 | Releasing KV cache earlier under queue pressure

Engineering notes, 16 December 2026. The following projections are offline counterfactuals. V4 is the paired control. The measured V5 results are in V5_STATUS.md.

## Post-run review

The V5 T4 run measured 3,485 ms Burst TTFT versus the 3,383 ms simulation. Pressure TTFT was 6,898 ms versus 6,541 ms projected. Occupancy counts matched. Measured savings were 8.59 and 10.77 MiB versus paired V4. The observed Burst worst-gap median rose to 413 ms from 183 ms. The same-session V4 control and official-style FIFO are different comparators. See V5_STATUS.md for the complete table and trial-level concerns. Keep the earlier projections below separate from measurements.

## Mechanism and controls

V4 spent 8.55 MiB more peak allocated memory on both public workloads than its paired eager control. The constant difference is consistent with persistent graph storage but does not identify the cause. V5 targets overlapping live caches. It never alters allocator statistics, discards useful KV entries, swaps tensors to host, changes precision, or delays already computed outputs.

A turn is one ordinary greedy forward and immediate commit. While requests wait for admission, or blocked prefill work remains, check that all arrived unfinished requests have equal original output budgets. Select the decoder with least remaining work, breaking ties in favor of the larger prompt. Up to three longer-running peers may give up one turn each. The selected job receives those turns after its normal turn. During prefill recovery alone the transfer cap is one. Never transfer more than needed to finish. A skipped peer is protected on the next round, including across a transition to mixed budgets. A decoder can emit at most four tokens per step, within the official eight-token limit. No workload labels or request IDs determine eligibility.

The original V4 schedule applies without transfers. Both V4 and V5 run identical single-request graph decode. The experiment isolates the scheduling policy. The driver also records the maximum live count of cached token positions immediately before cache release. The first output is produced by prefill and therefore does not add a KV position until it becomes the next input.

## Public trace replay

Run python -B experiment.py. The V4 timestamps are divided into chronological decode and prefill service times. Half of a callback interval with unobserved intermediate prefill work is allocated to that silent work. Reapply costs in order within each class as scheduling changes. Preserve scheduled arrivals and Pressure trigger semantics. This method cannot predict real allocator peaks, device jitter, cache-length effects, or extra scheduler cost. Peak positions are logical occupancy. The peak need not occur during the same operation as the allocator maximum.

| Transfer cap | Burst TTFT ms | Burst positions | Burst worst gap ms | Pressure TTFT ms | Pressure positions | Steady gap ms | Delayed gap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, V4 control | 4507 | 2933 | 206 | 6586 | 4651 | 153 | 518 |
| 1 | 3948 | 2888 | 375 | 6541 | 4257 | 153 | 518 |
| 2 | 3707 | 2634 | 385 | 6541 | 4257 | 153 | 518 |
| 3, candidate | 3383 | 2618 | 384 | 6541 | 4257 | 153 | 518 |

Three transfers minimized replayed Burst first-token delay among the tested caps. It also increased Burst interruptions. With 28 KiB per live position, differences of 315 and 394 positions equal 8.61 and 10.77 MiB of logical KV payload. V4 already reached the public Pressure latency score cap under the practice formula. The delayed gap and Burst inter-token gaps remain important engineering checks outside that score.

## Generalization checks

The deterministic stress harness uses 500 equal-budget burst traces and 500 variable-budget pressure traces with 5–24 requests, varying prompts, 20 ms decode and 40 ms prefill costs with uniform ±30% jitter. Pressure budgets are drawn independently. The mechanism did not change any of the 500 mixed Pressure outcomes. The public Pressure change occurs during recovery after the larger jobs finish. This policy is deliberately narrow.

In 500 synthetic bursts, TTFT improved in 366 cases and worsened in 46. Logical peak positions improved in 208 and worsened in 235. Median peak positions rose from 3175.5 to 3251.5. The worst token gap increased in 429 cases. Do not infer universal memory savings or claim latency gains without measurements. Inspect experiment.txt for all outputs. If the trade-off is unacceptable, retain V4 and investigate smaller turn budgets or profile graph storage directly.

## Background

The scheduling and fairness foundations remain [Orca](https://www.usenix.org/conference/osdi22/presentation/yu), [Fairness in Serving Large Language Models](https://www.usenix.org/conference/osdi24/presentation/sheng) and [PagedAttention](https://arxiv.org/abs/2309.06180). The specific transfer rule is a project hypothesis. No theorem from these papers guarantees its performance. The complete V4 literature review follows.

# TwoClock V4 | Can faster single-token execution preserve V3 fairness?

Engineering research log · 16 December 2026 · Public T4 results received

**Decision.** Keep the V3 scheduling order and change how a single decode executes. Test piecewise CUDA graph replay for the fixed portions of Qwen2.5. Keep a fresh eager V3 control. This isolates the execution change from scheduling, batching, quantization, speculative proposals and prefix caching. See the measured checkpoint below for the subsequent T4 run.

## Measured V4 checkpoint · 16 December 2026

The uploaded practice_v4.json reports Tesla T4, 103 full-logit preflight checks and 18 public replays. All 5,472 token positions matched the archived V1 reference. Verified graph counts per optimized trial were 276 Burst and 308 Pressure, with zero in controls. All benchmark guards passed. The hidden oracle is independent.

| Median metric | Paired V3 | V4 |
| --- | ---: | ---: |
| Burst p95 TTFT, ms | 7942.37 | 4507.13 |
| Pressure p95 TTFT, ms | 10790.40 | 6586.33 |
| Steady worst gap, ms | 252.20 | 153.22 |
| Delayed worst gap, ms | 821.46 | 518.15 |
| Burst makespan, ms | 11685.73 | 6617.28 |
| Pressure makespan, ms | 13792.57 | 8265.11 |
| Burst peak MiB | 3043.91 | 3052.46 |
| Pressure peak MiB | 3095.93 | 3104.48 |

All four latency goals passed. The largest delayed gap across optimized runs was 519.12 ms. The strict memory goal failed by 8.55 MiB on each workload. Keep V3 for rollback and review before promotion. Paired eager versus graph median host-ready decode times in ms were 44.56 versus 19.36 at 128 tokens, 35.23 versus 21.00 at 512 and 34.87 versus 22.46 at 768. The original source-only ZIP predates these results.

Receipt SHA-256 `3bff33ce7b1c1f52af8fde5cffbe57ef659ffa55c1684d55541573e3d8388beb`

## 1. What the data actually establish

Each public workload contains 12 requests. Nearest-rank p95 is the slowest request in each. For four steady streams the scored gap is the single largest gap. Median throughput can therefore rise without improving either score. The private traces vary, so a 24-request run uses rank 23 and need not behave like the public case.

| Public workload | Prompt forwards | Decode forwards | Decode share by count | V3 median TTFT | V3 median makespan |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burst | 30 | 276 | 90.2% | 8,040 ms | 11,669 ms |
| Pressure | 52 | 308 | 85.6% | 11,275 ms | 13,786 ms |

For each request, sum ceil(prompt length / 128) and output budget minus one. The last prompt forward commits token one. Counts measure opportunity, not wall time. The trace does not identify CPU dispatch time, attention kernels, bandwidth, Python time, copies, or per-layer allocations.

In the V3 run, Pressure's delayed gap fell from 4,448 to 872 ms against paired V2. The scored steady gap fell from 350 to 325 ms, still above the earlier 256 ms. In the first optimized trial the delayed gap reached 985 ms. The pressure allocation increased 17.91 MiB. In Burst no short-stream deferrals occurred, so tuning only the rotation mechanism has little leverage there. See V3_RESULTS.md and raw JSON in results/.

## 2. Literature review and selection

This is a targeted review of single-device serving, numerical reproducibility and scheduling. The following are primary papers or preprints. Speedups published for other GPUs, models or workloads are not applied to TwoClock. The participant kit controls the benchmark.

| Evidence | Relevance and V4 decision |
| --- | --- |
| [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu) | Iteration-level scheduling lets requests enter and leave a running service. Retain V3 step boundaries. A future batch experiment must handle divergence and per-request positions. |
| [Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) | Chunked prompt work protects ongoing decodes. Preserve the 128-token forward size and recovery limits. That also removes a source of numerical change. |
| [Fairness in Serving Large Language Models, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/sheng) | Token service matters. Preserve round-robin within the paced group. Client-level guarantees from this paper cannot be claimed for a per-request heuristic. |
| [Etalon](https://arxiv.org/abs/2407.07000) and [Revisiting SLO and Goodput Metrics](https://arxiv.org/abs/2410.14257) | Aggregate statistics can hide interruptions. Retain every callback, report the delayed maximum separately and prohibit intentional buffering. |
| [PagedAttention, SOSP 2023](https://arxiv.org/abs/2309.06180) | Block allocation addresses KV fragmentation and sharing. At eight streams and 831 maximum cached positions, specialized allocation adds complexity before evidence of capacity pressure. |
| [SGLang](https://arxiv.org/abs/2312.07104) | Radix-style prefix sharing can remove common work. Hidden reuse is unknown. Cache must be trial-local, bounded, with branch-safe ownership. Defer to an isolated experiment. |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | Tiling reduces memory traffic. Algebraic exactness does not ensure matching FP16 greedy tokens under different reductions. Keep the pinned SDPA path. |
| [FlashDecoding++](https://arxiv.org/abs/2311.01282) | Flat matrix shapes and split decoding deserve profiling. Changing attention partitions could change reduction order. The context cap also limits long-sequence gains. |
| [FlashInfer](https://arxiv.org/abs/2501.01005) | Shows how dynamic request metadata and specialized attention interact. No custom attention library or new CUDA dependency is added here. |
| [DeepSpeed Inference](https://arxiv.org/abs/2207.00032) | Kernel fusion and execution overhead are distinct optimization levers. First reuse existing modules so numerical differences can be diagnosed without changing kernels deliberately. |
| [Hybrid JIT-CUDA Graph Optimization](https://arxiv.org/abs/2604.23467) | A preprint on separating static and dynamic work. We capture static pieces and keep variable attention eager. No JIT kernel or reported speedup is imported. |
| [TaxBreak](https://arxiv.org/abs/2603.12465) | Motivates decomposing inference overhead. Measure host-ready one-token time separately and log factory cost. These diagnostics cannot independently prove the fraction attributable to launch overhead. |
| [Fast Inference from Transformers via Speculative Decoding, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a) | Proposals can amortize target computation when acceptance is high. Here exact greedy verification, rollback, the eight-commit bound and extra model traffic all matter. Defer until acceptance and verifier parity are measured. |
| [LLM-42](https://arxiv.org/abs/2601.17768) | An independent determinism approach using verification. Our preflight checks sampled prefixes only. It is not a proof of global determinism. |
| [DistServe](https://arxiv.org/abs/2401.09670) | Separating prefill and decode hardware can address interference. Multiple devices are outside this challenge. The measurement distinction is still useful. |
| [FlexGen](https://arxiv.org/abs/2303.06865) | Offloading targets memory-constrained throughput. V3 used roughly 3 GiB allocated on a 16 GB GPU. Offload would add transfers to latency-sensitive work. |

## 3. Hardware and software constraints

- [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/) list 16 GB and 320+ GB/s. As an order-of-magnitude thought experiment, reading 3.0 GB once at 320 GB/s takes about 9.4 ms. Actual reads, cache residency, achieved bandwidth, compute, and launches differ. This is neither a prediction nor a hard latency bound.
- [Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json) gives 28 layers, 12 query heads, 2 KV heads and width 1536. Head size is 128. FP16 K and V together cost 28 × 2 × 2 × 128 × 2 = 28,672 bytes per token. Eight caches of 831 positions contain about 181.8 MiB of raw KV entries. Weights, workspaces, allocator peaks and transient concatenations are additional. The code uses the pinned target revision, and reads layer dimensions from the live model.
- [PyTorch 2.12 numerical accuracy](https://docs.pytorch.org/docs/2.12/notes/numerical_accuracy.html) explains how batched and sliced operations may differ. Batching remains promising, but one flipped greedy ID can invalidate latency points for a trace. A top-two logit margin alone cannot prove exactness without an error bound.
- [PyTorch 2.12 CUDA graphs](https://docs.pytorch.org/docs/2.12/notes/cuda.html#cuda-graphs) require stable addresses, a side-stream warmup and careful lifetime management. The shared capture pool requires ordered, nonconcurrent replay. [vLLM's CUDA graph design](https://docs.vllm.ai/en/stable/design/cuda_graphs/) describes the piecewise strategy. This code does not load vLLM.
- [Transformers 5.15.1 Qwen2](https://huggingface.co/docs/transformers/v5.15.1/en/model_doc/qwen2) and [KV cache](https://huggingface.co/docs/transformers/v5.15.1/cache_explanation) describe positions and dynamic state. Internal Python helpers are version sensitive. The precise installed helper signatures could not be verified in this CPU workspace. The notebook inspects the installed SDPA entry and tests actual calls before timing.

## 4. How a token moves through V4

1. The driver supplies a loaded FP16 target. Each factory builds fresh graph objects and buffers. Three dry passes through fixed segments use dummy values on a side stream. No request cache or prompt is retained. Factory time is reported separately.
2. All prompt forwards, including one-token tails, call the original target. Only streams with a previously emitted token enter the new path. Position equals that request's current KV length.
3. Segment zero embeds the last token, forms rotary embeddings and runs the first layer's normalization and Q/K/V projections. Rotary position is applied to Q and K.
4. Outside capture, append the current key and value to the corresponding dynamic layer. For a single unpadded query all prior keys and the new key are visible. Use the installed Transformers SDPA helper. The attention result goes into a stable buffer.
5. Each middle segment finishes one layer's output projection, residual, normalization, MLP and residual, then projects the next layer. The final segment finishes the last layer, normalizes and computes logits. A 28-layer target has 29 graph replays and 28 eager attention calls per decode. Kernel work remains. Reduced host dispatch is the hypothesis.
6. Argmax and the host integer transfer occur outside capture. Immediately emit. The next graph call may overwrite shared storage. One engine must run serially on one stream. No graph, output tensor, or cache is shared across trials.

Graph buffers may increase peak allocation. Pool reuse reduces duplication but is safe only in the stated order. V4 may lose if graph launch and tensor copies offset any dispatch savings. If preflight fails, stop and retain V3. Never relabel eager output as graph performance.

## 5. Reconstructed timing sensitivity

Run `python -B sensitivity_v4.py`. It rebuilds each V3 optimized commit sequence and verifies all six control traces within 0.001 ms. It partitions elapsed time that contains silent prefills using three assumed shares, 35%, 50% and 65%. Each scenario preserves service order within each operation class and rescales only decode intervals. Arrivals and triggers run through the replay driver. No neural inference occurs. See v4_sensitivity.txt for the complete sweep.

| Assumed reduction in decode time | Burst p95 TTFT, ms | Pressure p95 TTFT, ms | Scored steady gap, ms | Delayed gap, ms |
| --- | ---: | ---: | ---: | ---: |
| 0%, recorded V3 | 8,040 | 11,275 | 325 | 872 |
| 20% | 6,588–6,676 | 9,262–9,409 | 270–278 | 714–728 |
| 40% | 5,137–5,312 | 7,249–7,543 | 214–230 | 556–584 |
| 50% | 4,411–4,630 | 6,242–6,610 | 187–201 | 477–512 |
| 60% | 3,685–3,948 | 5,235–5,677 | 159–176 | 398–440 |

These ranges reflect assumptions, not confidence intervals. At 40% the 5 s Burst and 200 ms steady objectives still fail in this model. At 50% one steady scenario narrowly misses. We do not know whether graphs will save even 20%. Cold starts, GPU frequency, cache length effects and host contention are not predicted.

## 6. Experiment and decision

The three variants are FIFO baseline, V3 eager ablation and V4 optimized. Rotate order across three rounds per family. Warm up and reset peak allocation for each fresh replay. The preflight runs separately and checks 103 full logit vectors across interleaved lengths 1, 127, 128, 129, 255, 512, 767 and 768, plus a 63-step continuation. At length 768 that reaches cache length 831. An extra diagnostic follows all timed trials at prompt lengths 128, 512 and 768. It reverses mode order and logs 32 host-ready decode samples per mode per length after conditioning. It includes launch and host transfer time. It is outside benchmark scoring.

Require the correct backend and 276 or 308 graph decodes per optimized replay. Check every token against the local baseline and the archived reference. Respect the official 125% guards. Independently compare TTFT, makespan, steady gap and peak memory to both same-session V3 and historical V3. Report every increase. Require every delayed maximum below 800 ms for the project goal. Review Burst below 5,000 ms, Pressure TTFT below 9,000 ms and steady gap below 200 ms separately. These are project goals only.

| Observed result | Next action |
| --- | --- |
| Import or capture failure | Keep the traceback and version printout. Inspect the local helper contract and captured operations. Use a fresh runtime after invalid CUDA capture. |
| Logits differ | Locate the earliest differing layer, position, rotary computation, attention mask or cache update. Keep strict checks. |
| Decode improves but TTFT stalls | Inspect admission delay and per-request prefill timeline before changing policy. |
| More memory | Separate persistent graph allocations from KV growth using an untimed memory profile. Never hide persistent memory by subtracting it from official peaks. |
| No reproducible decode improvement | Retain V3 and profile attention and cache concatenation. Only then consider isolated batching or a different capture boundary. |

The organizing team retains the independent oracle and hidden traces. The participant writes the technical report in their own words. These are engineering notes and source links for evaluation.
