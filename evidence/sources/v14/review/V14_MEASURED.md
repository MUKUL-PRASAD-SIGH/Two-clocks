# TwoClock V14 measured on T4
18 December 2026 · Private engineering record

Keep V12 as the development reference under the no-regression rule. Retain V14 for continuity and V13 for Pressure first-token time. All three versions remain separate. This update supersedes the simulation-only status in the original research notes.

Three replays per arm and workload in one session. Lower medians are better. All times are milliseconds and memory is peak GPU allocation in MiB. Delayed gap uses the median of per-replay maxima.

| Workload and metric | V12 | V13 | V14 | V14 GPU only |
|---|---:|---:|---:|---:|
| Burst makespan |5583.026|5590.641|5587.060|5523.746|
| Burst first token p95 |2912.682|2921.213|2917.306|2882.331|
| Burst memory |3011.887|3011.887|3011.887|3011.887|
| Burst maximum gap |138.338|136.929|137.067|137.737|
| Pressure makespan |8078.152|8134.355|8137.098|8083.464|
| Pressure first token p95 |6747.236|6500.311|6546.652|6522.599|
| Pressure steady worst gap p95 |117.244|116.375|116.343|116.098|
| Pressure memory |3058.158|3051.131|3051.076|3072.377|
| Pressure delayed gap |202.513|228.264|180.980|180.188|

## What changed

V14 retained 81.2% of V13's median first-token gain over V12. The delayed maximum fell 20.71% versus V13 and 10.63% versus V12. In each Pressure replay the limiter shortened two prefill runs and deferred three blocks. The p5 token 2 to 3 gap fell from 228.26, 228.40 and 227.92 to 171.03, 166.48 and 167.93 ms. The largest V14 gaps shifted to p3, p3 and p2. Counts above 185 ms across delayed streams were 10 for V12, 15 for V13 and zero for both V14 variants. This threshold is a soft engineering target. The limiter never fired on Burst.

Nine KV round trips per Pressure replay saved 21.301 MiB of GPU allocation relative to GPU only, with 24.053 ms higher median first-token time and 53.634 ms longer makespan. Pinned host memory is separate. The GPU-only arm also improved the delayed gap over V13. These data support the limiter as the main explanation. Trial order, device noise and the small sample limit causal inference.

## Decision and verification

V14 won five rows, tied one and lost three against each live predecessor V12 and V13. It won all nine against each live V8 through V11 variant tested. Only delayed gap beat the entire prior archive plus live version controls. The historical Pressure first-token target was missed by 156.363 ms. V14 cleared the original 3057.870 MiB Pressure target but missed the stricter archived 3048.373 MiB. Tiny Burst differences still count under the strict rule.

The adapter hash matched submission.py. All 72 timed trials passed guards. The local reference matched 21,888 token positions plus 199 separate isolated checks. This is public practice evidence only. Confirm host staging and generated-state reuse eligibility before submission.

Next test the same limiter with transfers triggered only when projected GPU allocation would exceed a fixed budget. Compare always, never and conditional staging with identical arrival traces and rotated run order across fresh T4 sessions. Track host bytes and transfer time, gaps above 185 ms, and all nine rows. Keep the frozen controls and avoid workload-specific switches.
