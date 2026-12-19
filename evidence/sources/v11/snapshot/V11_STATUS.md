# TwoClock V11 | Release review

18 December 2026 · Frozen for T4 validation

**Decision** — Test V11 next. Keep V8 as the measured fallback. No V11 T4 timings, hidden results, paper acceptance or contest outcome have been established.

| Evidence | State |
| --- | --- |
| Adapter SHA-256 | 8250c34685a664f8c01e441b4ab84d0c2bacbbaeff88647d12861576db6bc6cd |
| Local suite | 60 CPU tests passed, including mocked end-to-end audit and invalid evidence handling |
| Four-policy study | 1,800 synthetic scenarios and 3,047,272 matched integer positions |
| Additional randomized checks | 2,000 synthetic scenarios and 2,818,476 matched integer positions |
| Notebook | Self-contained source verified against the project |
| Official numerical score | Unknown. The organizer uses eight hidden traces |
| Required remaining files | A measured results/practice.json and your own report.pdf |

## Decision procedure

1. Run the V11 notebook on a fresh hosted T4. Preserve practice_v11.json even on a hold. Check the printed tables for both primary ratios, three eligibility guards, exactness and nine metric comparisons. Confirm the source hash.
2. Run again in a separate fresh T4 session. Preserve every completed receipt. Distinct timestamps alone cannot establish independence. Check both files together with evidence.py. Never combine best metrics from different runs.
3. Keep the existing private gate against V8 and V9. The additional paired V10-C veto protects gains from the development base. Report rounding never changes pass/fail. The optional 130 ms steady target is tracked separately. A missed internal target is different from official ineligibility.
4. Check trial-level memory, host and CUDA intervals and all-stream stalls. Inspect one advantage and one regression. The mini-traces are local rehearsals. The technical narrative and interpretation are yours to write.
5. Before publishing, confirm accepted reuse, timing and repository visibility. The public rules say private through the deadline. The kit asks for public visibility before it. The rules page currently lists dates as to be announced. Use direct organizer instructions to resolve both issues.

## Interview rehearsal

Follow one new request from Engine.step through admission and a 128-token prefill. Locate the immediate callback in _commit. Show why a follower consumes a slot and receives exactly one callback for each owner token. Trace one Pressure exchange with finish_barriers, extra_service and reserves. Use the raw callback times to recompute the chosen interval. Explain how silent prefills differ from a final prefill, and why no token is visible before its target result is ready.

## Evidence limits

The two V10-C records passed all nine same-session V8 comparisons, but only 5/9 and 8/9 stricter comparisons. The last delayed gap was 262.846 ms against V9 at 247.073 ms. Keep V10_STATUS.md as history. The V11 simulation suggests a shorter delayed gap. The steady-gap interval includes zero and Burst has more gaps over 130 ms in the simulator. No speedup claim should precede hardware measurements.
