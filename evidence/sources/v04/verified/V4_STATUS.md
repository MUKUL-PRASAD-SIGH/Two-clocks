# TwoClock | Current checkpoint

16 December 2026 · V4 research build · GPU evidence pending

**Current decision.** V3 is the last measured candidate. V4 preserves its scheduling policy while changing single-token execution. Do not claim a speedup or replace V3 until the same-session comparison passes review. The V2 historical steady-gap record of 255.69 ms is a useful secondary reference.

| State | Evidence |
| --- | --- |
| Verified locally | 17 CPU tests. Includes 40 interleaved synthetic schedules with 24 requests each, scalar segment arithmetic, prompt-tail routing and timestamp reconstruction. |
| Archived | V1, V2, V3 public trial receipts. Original V3 Pressure delayed maximum median 871.70 ms and steady gap 325.30 ms. |
| Hypothesis | Lowering single-token dispatch overhead could reduce both TTFT and stream pauses. The GPU bottleneck is unconfirmed. |
| Unverified | CUDA capture and replay, pinned library internals, real Qwen output parity, memory, performance, official score. |
| Next input | Original practice_v4.json from the standalone T4 notebook, or the first failing cell output. No credentials. |

## Acceptance checklist

- [ ] Confirm Tesla T4, CUDA 12.6, pinned FP16 target, PyTorch and Transformers. Confirm the canary and 103 full-logit preflight comparisons.
- [ ] Verify 18 complete timed records and all 5,472 public token positions. Stop on the first discrepancy.
- [ ] Verify 276 optimized Burst and 308 optimized Pressure decode calls per trial, zero graph calls in controls.
- [ ] Check 90-second limit, official 125% guards, delayed maximum below 800 ms every trial and peak allocation no higher than both V3 controls.
- [ ] Compare all medians against paired and archived V3. Review even minor increases before promotion. Report the diagnostic at 128, 512 and 768 prompt tokens.
- [ ] Evaluate stretch goals independently. Burst TTFT under 5,000 ms, Pressure TTFT under 9,000 ms and steady gap under 200 ms.
- [ ] Update the saved current notes, archive the raw result and record any failure. Never substitute simulated data. Keep review and release approvals separate.

## Context maintenance

At each new result or material code change, reconcile AGENTS.md, README.md, RESEARCH.md and this checkpoint with the measured JSON. Preserve prior version notes and source snapshots. Record the run date, runtime, exact source if available, what was checked and what remains unknown. Keep files in the same project. Changes made outside this conversation are not automatically synced to ChatGPT or GitHub.
