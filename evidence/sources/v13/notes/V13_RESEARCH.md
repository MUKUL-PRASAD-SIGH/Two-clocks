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
