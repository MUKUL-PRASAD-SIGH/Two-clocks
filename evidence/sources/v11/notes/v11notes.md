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

Qwen2.5-1.5B uses 28 transformer layers, two KV heads, 128 dimensions per head and two-byte FP16 elements. The ideal KV footprint per position is 2 × 28 × 2 × 128 × 2 = 28,672 bytes. A 128-position fork therefore copies 3.5 MiB of tensor payload. The 512-position reservation cap corresponds to 14 MiB. Transient appends, allocator rounding, graph buffers and weights are outside that expression. The simulator's 239-position median Burst reduction translates to 6.535 MiB of ideal payload. Only the measured CUDA allocation statistic can establish a peak memory change.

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

