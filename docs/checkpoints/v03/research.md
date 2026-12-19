# TwoClock V3 experiment | Reducing long pauses after token one

Private engineering notes, 16 December 2026. V2 remains the measured reference. These simulations predate the T4 run. See V3_RESULTS.md for actual measurements. These notes are for testing and code review. The entrant writes the competition report independently.

## What went wrong

The quantity to minimize is the maximum consecutive-token gap across the delayed Pressure requests within each run. The comparison uses the median of three such maxima. The official Pressure metric covers only four designated streams. Measuring both exposes whether a change transfers delays to another user.

The V2 T4 data in results/practice_v2.json identifies the same stream each time. The engine itself has no steady label or special request IDs.

| Trial | p3 token 1, ms | p3 token 2, ms | Gap, ms |
| --- | ---: | ---: | ---: |
| 1 | 5746.34 | 10094.76 | 4348.42 |
| 2 | 5589.01 | 9945.33 | 4356.33 |
| 3 | 5395.00 | 9881.67 | 4486.68 |

The V2 scheduler removes one short job from a queue. Its advance function requeues the unfinished job immediately. Only then are the unserved jobs added. That puts the same job first again until completion. A 16-token request can therefore hold the shared decode turn for 15 consecutive rounds after its first token. The symptom is repeatable across trials. The budget limits eventual waiting, but the pause can still last seconds.

## Research and design choices

- [Sheng et al., Fairness in Serving Large Language Models, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/sheng) account for service at token granularity. Our shared slot serves a single token at a time. In a fixed group of m eligible decoders, placing unserved peers first gives each one a turn within m rounds. The paper's client-level guarantee does not transfer to this scheduler. Group changes and variable GPU costs prevent a wall-clock guarantee.
- [Agrawal et al., Sarathi-Serve, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal) use chunked prompt work to reduce interruptions to generation. Here prompt chunks remain at 128 tokens per forward. A blocked round can earn one credit toward later prefill. Recovery waits until there is no paced group and adds at most two extra chunks for a single head prompt, limiting catch-up to three forwards. This is a scheduling experiment with unbatched forwards.
- [Agrawal et al., Etalon, 2024](https://arxiv.org/abs/2407.07000) show why aggregate inference metrics can miss interruptions. We retain every per-request timestamp and calculate a second gap metric for the delayed group. This is a direct measurement of pauses, distinct from their fluidity index.
- [Revisiting SLO and Goodput Metrics in LLM Serving, 2024](https://arxiv.org/abs/2410.14257) highlights pitfalls of changing delivery timing to improve a metric. The adapter emits immediately and includes all requests through their full budgets.

V3 preserves the target model, greedy rule, individual KV caches, 128-token boundaries and nominal one shared decode slot. New requests can enter that slot only if a sufficiently large decoder was active at admission. A later large job alone cannot demote an incumbent. The V2 control is called ablation in this experiment. It disables the entire fairness change. The offline cap sweep isolates recovery. GPU comparison alone cannot assign each component a separate effect.

## Candidate selection

Run python simulate.py from the project directory. The simple model assumes 36 ms per decode and 45 ms per prompt forward, illustrative values near the observed full-run average. These costs are assumptions, not kernel measurements. Public Pressure contains 308 decode forwards and 52 prompt forwards. The constant model totals 13,428 ms versus the V2 measured median of 13,671 ms. All values below are simulated ms.

| Policy | Delayed max | Steady max | Pressure TTFT p95 | Makespan |
| --- | ---: | ---: | ---: | ---: |
| V2 | 4527 | 225 | 11360 | 13428 |
| Rotation with admission protection | 855 | 225 | 11900 | 13428 |
| Plus one recovery chunk | 855 | 225 | 11288 | 13428 |
| Plus two, selected | 855 | 225 | 10892 | 13428 |
| Plus three | 855 | 225 | 10892 | 13428 |

Rotation alone delayed slot release and worsened first-token latency. Two recovery chunks gave the best TTFT in this sweep without lengthening the simulated steady gap. A third added no benefit. Equal-budget public Burst does not qualify for pacing or earn recovery credits. A test checks identical V2 and V3 Burst commit schedules under a fixed synthetic clock. Real runtimes can differ.

## Replaying the uploaded timestamps

Run python trace_check.py. The script reconstructs the V2 callback order, checks every control timestamp to 0.001 ms, then assigns the same chronological forward costs to V3. For intervals covering unobserved intermediate prompt work, it tests allocating 35%, 50% and 65% of the interval to those forwards. The three choices gave the same displayed maxima. This analysis assumes cost follows execution order. It cannot measure different memory access, cache effects, scheduling overhead or GPU clock changes. Total makespan is fixed by construction.

| Pressure trial | Simulated delayed max, ms | Simulated steady max, ms | Simulated TTFT p95, ms |
| --- | ---: | ---: | ---: |
| 1 | 823.9 | 273.2 | 10606.1 |
| 2 | 805.8 | 229.9 | 10581.1 |
| 3 | 834.1 | 236.1 | 10816.3 |

## Stress tests and risks

See sensitivity.txt for the full counts. For 200 public-shaped runs with independent uniform cost jitter of ±30% per forward and matched random seeds across policies, delayed gaps and TTFT improved in all 200. Steady gaps increased in 28, none by over 5%. Makespan increased in 114, none by over 5%. Equal work makes the makespan comparison insensitive to real scheduler overhead.

We explored 200 randomized traces during development. A separate 1,000 traces used layout seeds 1000–1999. Each trace had 5–24 requests, 1–768 prompt tokens, 12–64 steady outputs, 1–64 other outputs and irregular arrivals. These are synthetic inputs with dummy tokens. They do not estimate hidden competition scores.

| Metric | V2 median, ms | V3 median, ms | Improved / tied / worse | Worse by over 5% |
| --- | ---: | ---: | ---: | ---: |
| Delayed maximum gap | 5382.7 | 577.8 | 862 / 73 / 65 | 46 |
| Steady maximum gap | 344.5 | 318.1 | 518 / 181 / 301 | 223 |
| Pressure p95 TTFT | 9381.6 | 9411.4 | 342 / 174 / 484 | 254 |
| Makespan | 19288.2 | 19285.4 | 416 / 139 / 445 | 0 |

The mixed workload TTFT median increased by 0.32%. Recovery can compete with still-running streams and rotation can keep all eight slots occupied longer. Neither original output budget nor admission order reliably identifies the streams the judge will measure. Do not tune using fixture identity.

## Decision rule

Use a fresh hosted T4. Run the same-session baseline, V2 control and V3 three times each on both families, rotating run order. Keep V2 if any token differs, any official practice guard fails, or the worst delayed gap reaches 1,000 ms in any trial. Check both workloads' TTFT, makespan and peak allocation, and the scored steady gap against both paired and archived V2 medians. The comparison flags even small increases for review. Repeat noisy comparisons before attributing causality. Do not automatically promote, publish, commit or push. The threshold is an engineering target, not an organizer rule.
