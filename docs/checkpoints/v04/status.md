# TwoClock | Current checkpoint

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

## Context maintenance

At each new result or material code change, reconcile AGENTS.md, README.md, RESEARCH.md and this checkpoint with the measured JSON. Preserve prior version notes and source snapshots. Record the run date, runtime, exact source if available, what was checked and what remains unknown. Keep files in the same project. Changes made outside this conversation are not automatically synced to ChatGPT or GitHub.

## Colab loading update

Use V4_Lite.ipynb if the original notebook fails to load. It runs the same V4 submission, preflight and driver, embeds only required historical validation fields and includes 13 startup smoke tests. The full V4 bundle retains all 17 CPU tests. Both test sets passed locally. V4_Recovery.zip contains the new notebook and the original complete project ZIP. The exact cause of the reported loading problem remains unverified.
