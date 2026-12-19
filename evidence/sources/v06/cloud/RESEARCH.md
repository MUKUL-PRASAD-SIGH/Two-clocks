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
