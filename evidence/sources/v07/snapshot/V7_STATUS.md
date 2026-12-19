# TwoClock V7 | Pressure scheduling checkpoint

17 December 2026. V6 remains the measured candidate. V7 is an experiment awaiting a hosted T4. Keep both snapshots private.

## One change

V6 can finish a request, serve an extra short decoder and start processing a newly admitted prompt in the same step. All three measured worst steady pauses included such an overlap. Checking for pending prompts before decode misses the new arrival to the active set.

V7 remembers whether prefill was already pending at the start of the step. After admission, if a bonus turn ran and the previously empty prefill queue has become nonempty, V7 waits one step before starting that queue. Existing prefill work always advances. A deferred prompt is pending at the next step, so this rule cannot defer it twice. Ready outputs are emitted immediately. No judge labels, stream names or token indices enter the policy.

## Evidence

| Comparison | V6 | V7 | Evidence |
| --- | ---: | ---: | --- |
| Pressure steady gap | 163.78 ms | 152.77 ms | Measured V6 callbacks and modeled V7 order |
| Pressure steady gap | 168.57 ms | 162.48 ms | 500 paired synthetic public-shape traces |
| Pressure delayed gap | 443.46 ms | 439.78 ms | Same synthetic sample |
| Pressure first token | 6613.46 ms | 6610.81 ms | Same synthetic sample |
| Burst maximum gap | 195.23 ms | 195.23 ms | 500 synthetic public-shape traces |

The 130 ms goal remains unmet. Across the 500 synthetic Pressure traces, 343 improved, 121 tied and 36 worsened on steady gap. Variable-budget Pressure showed 27 improvements, 965 ties and 8 regressions across 1,000 cases. Delayed gaps worsened by more than 5% in 16 of those cases. A transfer of delay to new requests remains possible. Peak GPU allocation is unmeasured for V7.

V6 already reaches both latency caps on the two public practice workloads. The official judge has eight held-out traces. No comparable public leaderboard was located. The engineering contribution here is a specific admission decision in this scheduler. Decode priority, prefix caching and chunked prefill have prior implementations.

## Run and compare

Open TwoClock_v7_T4.ipynb in a fresh hosted Google Colab T4 session and run all cells. The notebook contains 29 CPU tests, the organizer canary, 123 GPU logit checks, and 24 scheduled trials. It downloads practice_v7.json. The ZIP includes 33 CPU tests and historical raw results through V6. No V7 measurement is included.

The ablation is V6 with KV reuse enabled. The separate V5 policy control disables reuse and age scheduling. Check that postponed_prefill is positive on the optimized public Pressure runs and zero on all controls. Require all 7,296 local token positions to match. Check each gap, both makespans, first-token times and peak allocation. Treat a small three-trial improvement cautiously. Retain V6 if the paired steady gap fails to improve or a material regression is unresolved.
