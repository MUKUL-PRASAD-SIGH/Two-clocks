# TwoClock V5 | Candidate awaiting T4 evidence

16 December 2026. The latest measured build remains V4. No V5 GPU measurements have been supplied. The original V4 notebook and JSON remain unchanged.

V5 reassigns decode turns to release a live KV cache sooner when comparable requests compete for slots. It keeps the V4 CUDA graph, FP16 target, attention, chunk size and token selection. The paired ablation is now V4 with the graph enabled.

## Offline evidence

20 CPU tests passed. The simulation uses V4 callback timings and an assumed split for intervals with silent prefill work. See RESEARCH.md for limitations. Estimated peak KV savings on the public traces are 8.61 MiB for Burst and 10.77 MiB for Pressure. The scheduler cannot remove the graph workspace. Only measured peak GPU allocation can tell us whether earlier cache release offsets the 8.55 MiB increase.

## Next run

1. Run TwoClock_v5_T4.ipynb in a fresh hosted T4 session. Keep the first traceback if it fails.
2. Preserve the downloaded practice_v5.json. Run python compare.py on the raw result at results/practice.json. Confirm 103 preflight vectors, 18 trials and 5,472 matching public positions.
3. Check 276 Burst and 308 Pressure graph decodes in each V4 and V5 trial. Baseline must have zero. Read transferred_turns, peak_kv_positions and actual peak_allocated_mib.
4. Review Burst stream gaps alongside TTFT. The offline replay predicts longer waits between tokens. Do not promote the candidate automatically. Check the paired and archived controls, guard conditions and all regressions.
5. Update the saved project notes after measurement. No Git actions without separate approval.
