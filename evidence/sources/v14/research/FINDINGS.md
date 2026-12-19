# TwoClock | Research after V14
18 December 2026 · Private experiment log for development

## What the judge rewards

The participant kit, evaluation.md lines 30–44, caps the latency component when the optimized primary time reaches half the reference. Pressure uses the maximum gap among four steady streams. Delayed gaps are an important user-experience diagnostic. Pressure first-token p95 and makespan each must stay within 125% of baseline. Burst primarily scores first-token p95 and guards makespan. Every scored trace requires exact output. Public saturation leaves private-trace robustness as the main numerical opportunity. The nine-row test remains a separate project criterion.

## What the T4 evidence establishes

The supplied practice_v14.json has three Pressure trials per arm. Comparing V14 to the identical admission policy with staging disabled, median GPU allocation falls 21.301 MiB. Median TTFT rises 24.053 ms and makespan rises 53.634 ms. All three paired runs show the same direction for both latencies. Differences include noise, allocation and scheduling. They cannot identify PCIe time alone.

Parking.prepare already checks the recovery phase and a 2,480-position forecast before the first eviction. The same constant appears separately in the admission forecast. The experiment varies only the parking trigger. All nine saves in each measured trial total 6,968 positions. Qwen uses 28 layers × 2 K/V tensors × 2 heads × 128 elements × 2 bytes, or 28 KiB per position. A save and restore therefore move 381.0625 MiB in total per Pressure replay, across 1,008 tensor copy operations. The pinned buffer reserves 45.5 MiB separately. The current code uses the same CUDA stream, so asynchronous host launch alone does not demonstrate overlap.

## Trigger sweep

Using the receipt to estimate service times, sweep.py changes the parking threshold in memory only. Forty public-shaped seeds per setting, 5% uniform service noise, 2/3/5 ms one-way copy scenarios scaled by positions. The 500 extra scenarios per setting use a broader generator with variable initial cohort size, so only hold.py should be used for the four-stream comparison. Across the sweep, 4,340 simulations checked 1,443,596 integer-oracle output positions. These are scheduler checks only.

| Trigger | Median round trips | Peak resident positions | Modeled makespan ms |
|---:|---:|---:|---:|
|2480|9|2438|7806.40|
|2560|9|2438|7806.40|
|2656|9|2566|7806.40|
|2752|9|2694|7806.40|
|2880|8|2825|7800.42|
|3072|8|2953|7800.42|
|Disabled|0|3119|7751.99|

These are the 3 ms scenario medians. At 2880, the estimated saving of 6 ms costs 387 extra positions or 10.58 MiB of logical KV. The modeled V14 first-token median of 6119 ms undershoots measured 6547 ms. Use directions as hypotheses only.

## Smaller transfers

For each modeled event with F live positions and N positions in the parked stream, moving L layers leaves (28F − LN) KiB of logical KV. The maximum across the trace defines the modeled peak. On one frozen Pressure trace, 25 layers is the smallest fixed count achieving the full-offload logical peak of 66.664 MiB. It moves 340.234 MiB in 900 calls. At 20 layers the values are 70.070 MiB, 272.188 MiB and 720 calls. GPU-only versus full staging differs by 18.621 MiB in this model and 21.301 MiB on T4. Temporary tensors and allocator behavior matter. No prediction of equal measured memory is justified.

A general policy could choose the smallest L that covers projected growth through the next restore, rounding upward and clamping to 0–28. Reject an infeasible admission if even 28 layers fail and existing streams can advance. Recompute after each arrival or release. Restore each original FP16 tensor before reuse, preserve layer order, and verify the exact output. The frozen trace is an offline bound, unavailable to the online policy.

## Four-stream generalization

In hold.py, 500 synthetic traces have four initial streams, a fourth-token trigger, at least one immediate delayed arrival and 5–15 delayed jobs. Half use mixed delayed budgets. Each trace is paired across V12, V13 and V14. Across 1,500 runs and 609,474 integer-oracle tokens the new limiter fired on one trace. Every steady maximum matched V12. On the one divergent trace V14 TTFT increased by 161.09 ms versus V12. The synthetic distribution is deliberately narrow, with long, non-aligned delayed prompts, no shared prefixes and common initial output budgets. These frequencies cannot estimate hidden-test probabilities.

## Earlier intervention

admission.py changes only the admission loop. When arrived jobs have different total output budgets, stop admitting at a lower active count. Existing requests continue. Uniform workloads retain eight slots. All comparisons below use V14 with eight as reference. These are controlled scheduler simulations, with no model kernels or GPU allocator.

| Ceiling | Steady gap median ms | Improved / tied / worse | Delayed gap median ms | Worst TTFT ratio vs V14 |
|---|---:|---|---:|---:|
|8|169.95|0 / 500 / 0|293.10|1.00|
|7|163.07|242 / 214 / 44|247.05|2.53|
|6|150.27|308 / 134 / 58|215.62|2.68|
|5|143.22|388 / 13 / 99|179.91|3.53|

Six preserved the two public-shaped spot checks. Five worsened the public-shaped Pressure steady gap from 125.67 to 160.40 ms. A lower median over the population can hide severe per-trace harm. Ratios against V14 do not establish a guard failure against FIFO.

## Literature and novelty

- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) establishes chunked prefill and decode continuity. Its batching benefits require separate validation in this serial engine.
- [SLOWeave](https://arxiv.org/abs/2609.07883) selects prefill work using the earliest predicted decode deadline. V14 uses a restricted integer block budget with a one-block floor, so it cannot inherit a feasibility guarantee.
- [Reservoir](https://arxiv.org/abs/2612.10091) uses cumulative deadlines with a jitter cap and a prediction-error reserve. A cumulative budget alone risks a single costly gap under the kit's maximum-gap metric.
- [LayerKV](https://arxiv.org/abs/2410.00428) combines per-layer management with SLO scheduling. [OrbitFlow](https://arxiv.org/abs/2601.10729) already adapts layer placement to changing load. Neither partial staging nor adaptive placement alone establishes novelty.
- [KV offload bottlenecks](https://arxiv.org/abs/2601.19910) motivate timing transfers independently. Hardware and context differences preclude importing its numerical results.
- [Etalon](https://arxiv.org/abs/2407.07000) motivates tracking token delivery throughout a response alongside the judge metrics.

The narrower research question is whether known remaining output lengths and a short prediction horizon can jointly bound next-token risk and the number of layers transferred without a solver. Compare to independent scheduling and placement decisions at matched model, precision, admission rules and memory limits. No novelty or superiority claim is established.

## Replication and decision

Fixing six before generating 500 new seeds, the steady gap improved on 314, tied on 129 and worsened on 57. Median steady maxima fell from 171.14 to 150.14 ms across traces, while the median paired reduction was only 2.7%. Median TTFT rose from 5679.94 to 5771.33 ms. Worst TTFT reached 2.85 times V14. Reject the fixed cap for deployment.

Next test both six and eight through one predicted service round using only arrived jobs. Defer admission when the larger group threatens a next-token deadline and waiting for a slot still fits the oldest prompt's remaining time budget. Force progress on aging prompts. Compare with V14, GPU-only and six using paired FIFO controls. Evaluate exactness and 125% guards per trace before scoring. Stratify by mixed budgets and shared prefixes. Calibrate silent and final block costs separately (17.76 versus 44.40 ms in this profile) and audit prediction residuals on fresh traces. Test partial staging separately to isolate its effect.

Keep measured builds frozen. The package contains research scripts, not a submission or participant report. No new T4 timings were collected. To reproduce from this folder using Python 3.12 on Linux, run the following commands. The scripts apply changes in memory only. Files in TwoClock_V14 are a subset for simulation.

```bash
cd TwoClock_V14
export PYTHONPATH=.
python -B ../sweep.py
python -B ../layers.py
python -B ../hold.py
python -B ../admission.py
python -B ../replication.py
```
