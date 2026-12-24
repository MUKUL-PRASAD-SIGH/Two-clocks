# V1–V17 experiment history

[Project overview](../README.md) · [Raw runs](../results/) · [Archived CPU logs](../evidence/test-logs/) · [Original study](study/TwoClock_Blue_Paper.html)

The project tracks two delays. Prompt processing determines when a new request gets its first token. Each extra prompt block can also delay the next token for a running request. The versions below change how the engine shares one T4 between those two jobs.

The owner selected [V17](checkpoints/v17/status.md) for the final submission. The root adapter and judge JSON match its measured public panel.

## How to read the runs

Each row below uses the optimized arm of its own JSON file through V14. Later rows identify their arm and panel explicitly. B is Burst p95 time to first token. P is Pressure p95 of the largest consecutive gap per steady stream. Values are medians in milliseconds across three replays. Compare arms within a session before attributing a difference to code. The suffix `_repeat` identifies a separate download originally named `(1)`. It makes no claim about run order.

| Version and notebook | Run or arm | B (ms) | P (ms) |
|---|---|---:|---:|
| [V1](../Notebooks/v01/TwoClock_T4.ipynb) | [practice_v1](../results/v01/practice_v1.json) | 7,359.86 | 392.24 |
| [V2](../Notebooks/v02/TwoClock_v2_T4.ipynb) | [practice_v2](../results/v02/practice_v2.json) | 7,358.29 | 255.69 |
| [V3](../Notebooks/v03/TwoClock_v3_T4.ipynb) | [practice_v3](../results/v03/practice_v3.json) | 8,040.07 | 325.30 |
| [V4](../Notebooks/v04/TwoClock_v4_T4.ipynb) | [practice_v4](../results/v04/practice_v4.json) | 4,507.13 | 153.22 |
| [V5](../Notebooks/v05/TwoClock_v5_T4.ipynb) | [practice_v5](../results/v05/practice_v5.json) | 3,484.90 | 159.18 |
| [V6](../Notebooks/v06/TwoClock_v6_T4.ipynb) | [practice_v6](../results/v06/practice_v6.json) | 3,429.00 | 163.78 |
| [V7](../Notebooks/v07/TwoClock_v7_T4.ipynb) | [practice_v7](../results/v07/practice_v7.json) | 3,492.96 | 156.47 |
| [V8](../Notebooks/v08/TwoClock_v8_T4.ipynb) | [practice_v8](../results/v08/practice_v8.json) | 3,316.70 | 143.68 |
| [V9](../Notebooks/v09/TwoClock_v9_T4.ipynb) | [practice_v9](../results/v09/practice_v9.json) | 3,359.43 | 139.24 |
| [V10](../Notebooks/v10/TwoClock_V10A_T4.ipynb) | [practice_v10a](../results/v10/practice_v10a.json) | 3,209.21 | 156.02 |
| [V10](../Notebooks/v10/TwoClock_V10B_T4.ipynb) | [practice_v10b](../results/v10/practice_v10b.json) | 3,106.60 | 146.93 |
| [V10](../Notebooks/v10/TwoClock_V10C_T4.ipynb) | [practice_v10c](../results/v10/practice_v10c.json) | 3,314.87 | 149.52 |
| [V10](../Notebooks/v10/TwoClock_V10C_T4.ipynb) | [practice_v10c_repeat](../results/v10/practice_v10c_repeat.json) | 3,248.13 | 138.98 |
| [V11](../Notebooks/v11/TwoClock_V11_T4.ipynb) | [practice_v11](../results/v11/practice_v11.json) | 3,112.67 | 134.43 |
| [V11](../Notebooks/v11/TwoClock_V11_T4.ipynb) | [practice_v11_repeat](../results/v11/practice_v11_repeat.json) | 3,104.40 | 133.67 |
| [V12](../Notebooks/v12/TwoClock_V12_T4.ipynb) | [practice_v12](../results/v12/practice_v12.json) | 2,853.81 | 114.98 |
| [V12](../Notebooks/v12/TwoClock_V12_T4.ipynb) | [practice_v12_repeat](../results/v12/practice_v12_repeat.json) | 2,825.70 | 113.23 |
| [V13](../Notebooks/v13/TwoClock_V13_T4.ipynb) | [practice_v13](../results/v13/practice_v13.json) | 2,884.65 | 118.42 |
| [V14](../Notebooks/v14/TwoClock_V14_T4.ipynb) | [practice_v14](../results/v14/practice_v14.json) | 2,917.31 | 116.34 |
| [V14](../Notebooks/v14/TwoClock_V14_T4.ipynb) | [practice_v14_repeat](../results/v14/practice_v14_repeat.json) | 2,843.99 | 117.71 |
| [V15](../Notebooks/v15/TwoClock_V15_A_T4.ipynb) | [A / 61608b9](../results/v15/public/V15_A_primary_130013_0_0_61608b9.zip) | 2,728.50 | 111.01 |
| [V15](../Notebooks/v15/TwoClock_V15_A_T4.ipynb) | [A / d78b20b](../results/v15/public/V15_A_primary_130013_0_0_d78b20b.zip) | 2,762.25 | 111.68 |
| [V15](../Notebooks/v15/TwoClock_V15_All_T4.ipynb) | [A / 3a396de](../results/v15/public/V15_ABC_primary_130013_0_0_3a396de.zip) | 2,815.77 | 116.29 |
| [V15](../Notebooks/v15/TwoClock_V15_All_T4.ipynb) | [B / 3a396de](../results/v15/public/V15_ABC_primary_130013_0_0_3a396de.zip) | 2,834.33 | 115.98 |
| [V15](../Notebooks/v15/TwoClock_V15_All_T4.ipynb) | [ABfixed / 3a396de](../results/v15/public/V15_ABC_primary_130013_0_0_3a396de.zip) | 2,883.63 | 115.75 |
| [V15](../Notebooks/v15/TwoClock_V15_All_T4.ipynb) | [C / 3a396de](../results/v15/public/V15_ABC_primary_130013_0_0_3a396de.zip) | 2,842.64 | 118.44 |
| [V16](../Notebooks/v16/TwoClock_V16_T4.ipynb) | [V16 / core fd6657a](../results/v16/public/V16_primary_core_416001_0_0_fd6657a.zip) | 2,880.50 | 114.50 |
| [V16](../Notebooks/v16/TwoClock_V16_T4.ipynb) | [V16 / full 80fa185](../results/v16/public/V16_primary_full_416001_0_0_80fa185.zip) | 2,792.56 | 113.96 |
| [V17](../Notebooks/v17/TwoClock_V17_T4.ipynb) | [V17 / eowu4xc](../results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip) | 2,749.96 | 113.54 |

## V1–V3 · Who gets the next turn?

1. **V1 · Adaptive prompt quotas.** Hold the target forward shape fixed and keep one cache per request. Vary the prompt allowance with the queue and active decoders. Emit immediately on the last prompt chunk. This run supplies the local token reference for later checks.
2. **V2 · Decode pacing.** Defer service to newer streams while established ones need tokens. Pressure steady gaps fell across sessions, but a delayed stream waited about 4.36 seconds between its first two tokens. The next scheduler needed a way to repay missed service.
3. **V3 · Rotation and repayment.** Rotate ready decoders and bound how many missed prompt chunks can run together. The paired V2 delayed maximum fell from 4,448.20 to 871.70 ms. V3 beat the live control on steady gaps while trailing archived V2, a reason to retain same-session controls. [Design](checkpoints/v03/research.md) · [Results](checkpoints/v03/results.md)

## V4–V6 · Reduce launch cost and reuse exact work

4. **V4 · Piecewise CUDA graphs.** Capture fixed computations for single-token decode. Keep variable-length attention and cache updates dynamic. Inspect the 103 logit checks and graph call counts before comparing latency. [Checkpoint](checkpoints/v04/status.md) · [Lite notebook](../Notebooks/v04/V4_Lite.ipynb)
5. **V5 · Move decode turns.** Give nearly finished owners an extra turn so their KV storage can be freed earlier. The paired comparison shows fewer live KV positions. A donor can wait longer, which prompted an age limit. [Checkpoint](checkpoints/v05/status.md)
6. **V6 · Exact prefix reuse and age limits.** Match arrived prompts from position zero, copy aligned 128-token KV blocks into independent storage, then recompute the final chunk. Compare with cache reuse disabled and with both changes disabled. Burst maximum gap improved, but Pressure steady p95 rose to 163.78 ms against 153.74 ms for the live V5 control. Keep V4 and V5 available. [Audit](checkpoints/v06/status.md)

## V7–V10 · Find where stalls move

7. **V7 · Protect older streams.** Skip one prefill opportunity to rescue a short stream. The long interval on s3 shortened, but the worst stall moved to s0. Check the whole stream distribution and the Burst runs where the rescue never fired. [Status](../evidence/sources/v07/snapshot/V7_STATUS.md)
8. **V8 · Skip unused vocabulary projections.** Intermediate blocks do not emit a token. Skip their head computation and try a fresh projection from retained features for eligible repeated prompts. Public duplicate coverage is narrow. [Status](../evidence/sources/v08/snapshot/V8_STATUS.md)
9. **V9 · Exchange and recover.** Allow short-stream service to displace prompt work when later repayment looks feasible. Recover as long streams drain and accelerate cache release under pressure. Each optimized Pressure trial recorded 23 exchanges and 14 recovery chunks. [Status](../evidence/sources/v09/latest/V9_STATUS.md)
10. **V10 · Split the changes.** [A](../Notebooks/v10/TwoClock_V10A_T4.ipynb) tested early release. [B](../Notebooks/v10/TwoClock_V10B_T4.ipynb) bounded priority service and changed prompt order. [C](../Notebooks/v10/TwoClock_V10C_T4.ipynb) combined fairness, guarded exchange, repayment and release. B's delayed Pressure maximum reached 407.46 ms. Keep both C sessions to expose variability. [Status](../evidence/sources/v10/measured/V10_STATUS.md)

## V11–V14 · Shared execution, prompt graphs and placement

11. **V11 · Coalesce live duplicates.** Combine compatible arrived work while preserving a separate callback for each owner. Compared with live V10C, Burst TTFT improved in both sessions while Pressure TTFT and completion worsened. [First comparison](../evidence/sources/v11/measured/V11_STATUS.md) · [Repeat](../evidence/sources/v11/repeat/V11_STATUS.md) · [Seed 110001](../results/v11/seed_110001.json)
12. **V12 · Graph full prompt blocks.** Capture complete 128-token blocks with position-aware causal attention. Keep persistent KV separate from scratch buffers and run partial blocks eagerly. Bound exchanges to one short decode and vary recovery width. [Measurements](../evidence/sources/v12/notes/V12_MEASURED.md)
13. **V13 · Test host transfers.** Move KV off device to admit waiting work sooner, then restore it for decode. Transfer and synchronization compete with queue savings. The delayed maximum reached roughly 231 ms. Check the paired V12 arm because service order changed too. [Measurements](../evidence/sources/v13/review/V13_MEASURED.md)
14. **V14 · Deadline-aware recovery.** Limit consecutive prefill work using estimated time left before decoders need service. Combine staged recovery with V12 fairness. The original session's delayed gap was about 181 ms. Keep the repeat and both synthetic panels separate. [Measurements](../evidence/sources/v14/review/V14_MEASURED.md) · [Seed](../results/v14/v14_seed_110001.json) · [Challenge](../results/v14/v14_challenge_130013.json)

## V15–V17 · Isolate scheduling effects and revisit residency

15. **V15 · Factorial scheduling study.** [A](../Notebooks/v15/TwoClock_V15_A_T4.ipynb) used a soft 145 ms target, cooldown and bounded holds. [B](../Notebooks/v15/TwoClock_V15_B_T4.ipynb) could lower admission to six. ABfixed combined them using fixed costs. [C](../Notebooks/v15/TwoClock_V15_C_T4.ipynb) added observed timing and a reserve. Compare the [joint panel](../Notebooks/v15/TwoClock_V15_All_T4.ipynb) first, then the [mass study](../Notebooks/v15/TwoClock_V15_Mass_T4.ipynb). The two A runs have different measurements.
16. **V16 · Estimate remaining service.** Combine remaining budgets and recent costs to decide whether to hold a block. Compare the core and full panels separately. The [fresh bundle](../results/v16/synthetic/V16_fresh_full_416001_0_0_4cd0984.zip) has medians for seven traces. The eighth stopped during graph capture with GPU memory exhaustion. Keep [partial data](../evidence/tables/partial16.csv) and the [runtime log](../evidence/notes/runtime-log.md). The failure alone cannot isolate the cause.
17. **V17 · Keep KV resident.** Remove host staging, gate early holds on backlog and estimate silent versus final blocks separately. Reserve time for each decoder before expanding recovery. The ablation disables expanded recovery on the same GPU backend. Inspect phase decisions alongside the observed gaps. Burst had zero phase checks, so its improvement cannot establish a recovery benefit. [Lab notes](../evidence/sources/v17/snapshot/README.md) · [Adapter snapshot](../evidence/sources/v17/snapshot/submission.py)

## What remains open

The V17 bundle covers the two public traces in one session. Repeat on independent hardware sessions, examine delayed streams and memory, and retain negative or partial runs. Keep any synthetic recovery probe separate from public measurements. The selection is an owner decision. Hidden-suite performance remains unknown.
