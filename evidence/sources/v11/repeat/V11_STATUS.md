# V11 replication | Two public T4 records

**Decision — retain V8 under the predeclared rule.** Freeze V11 for the wider research study. Both runs cleared the public correctness and timing requirements. The original V8/V9 comparison passed 7/9 then 6/9. Against paired V10-C, V11 improved three metrics in the first run and six in the second. Pressure memory tied both times.

| Median | V11 first | V11 repeat | Repeat V8 | Repeat V10-C | Repeat limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burst TTFT ms | 3112.671 | 3104.398 | 3371.753 | 3346.644 | 3316.703 |
| Burst gap ms | 183.367 | 167.455 | 190.479 | 167.871 | 183.580 |
| Burst makespan ms | 6181.851 | 6117.044 | 6243.180 | 6189.437 | 6091.518 |
| Burst peak MiB | 3020.775 | 3020.775 | 3027.948 | 3027.538 | 3027.948 |
| Pressure TTFT ms | 6566.367 | 6720.931 | 6695.418 | 6608.581 | 6579.504 |
| Pressure steady gap ms | 134.429 | 133.669 | 158.500 | 135.561 | 139.236 |
| Pressure delayed gap ms | 237.919 | 246.279 | 435.109 | 259.646 | 263.590 |
| Pressure makespan ms | 8309.226 | 8431.514 | 8332.797 | 8318.056 | 8264.043 |
| Pressure peak MiB | 3083.264 | 3083.264 | 3083.373 | 3083.264 | 3083.373 |

Burst TTFT improved 6.66% and 7.24% versus paired V10-C. Delayed gaps improved 7.51% and 5.15%. Pressure TTFT and makespan regressed both times. The steady comparison changed direction, from 2.29% slower to 1.40% faster. One of three trials in each run broke 130 ms. Neither median did.

Both receipts match the adapter and have distinct timing fingerprints. Across 84 timed replays, 25,536 output positions matched the archived local reference. All 398 additional positions matched isolated execution. These repeated inputs cannot establish independent hardware sessions or hidden performance. No joining happened on Pressure, so the lower 126.387 ms steady median of the repeat unpaired control cannot be attributed to disabling joins.

Reproduce with `python -B evidence.py results/practice.json results/practice_repeat.json`. See repeat.txt and evidence/paired.csv for the combined audit. V11_AUDIT.txt and longest_gaps.csv describe the first run. The participant-authored report remains outstanding. Next run the optional study with fresh seeds, preserve all results and keep the public evaluation separate.

---


# V11 | First measured T4 run

18 December 2026 · Public practice · One uploaded run, three trials per arm and workload

**Keep V8 as the incumbent under the existing internal rule.** V11 passed all local correctness and timing checks. It improved eight of nine medians against the V8 control in this run. Against the stricter V8/V9 limits it passed seven of nine. It improved three metrics, tied one and lost five against paired V10-C. The extra veto therefore also applies.

The device record reports Tesla T4, torch 2.12.0+cu126, Transformers 5.15.1 and the specified checkpoint. The recorded adapter hash matches submission.py. All 42 timed trials agreed with the archived V1 output and the fresh isolated reference at 12,768 output positions across arms and repetitions. The 199 extra positions agreed with their isolated outputs. Those counts include repeated inputs. This audit used the uploaded record and performed no new hardware run.

| Median, lower is better | Live V8 | Live V10-C | V11 | V11 vs V10-C | Project limit | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Burst TTFT p95, ms | 3243.317 | 3334.853 | 3112.671 | −6.662% | 3243.317 | Pass |
| Burst worst gap, ms | 203.597 | 167.361 | 183.367 | +9.563% | 183.580 | Pass |
| Burst makespan, ms | 6233.869 | 6151.110 | 6181.851 | +0.500% | 6091.518 | Miss |
| Burst peak, MiB | 3027.975 | 3027.538 | 3020.775 | −0.223% | 3027.948 | Pass |
| Pressure TTFT p95, ms | 6656.033 | 6537.189 | 6566.367 | +0.446% | 6579.504 | Pass |
| Pressure steady gap, ms | 146.562 | 131.417 | 134.429 | +2.292% | 139.236 | Pass |
| Pressure delayed gap, ms | 421.662 | 257.233 | 237.919 | −7.509% | 263.590 | Pass |
| Pressure makespan, ms | 8300.965 | 8255.414 | 8309.226 | +0.652% | 8264.043 | Miss |
| Pressure peak, MiB | 3083.373 | 3083.264 | 3083.264 | Equal | 3083.373 | Pass |

Unrounded comparisons determine results. The two makespan limits come from archived V8. Burst exceeded that limit by 90.33 ms despite beating live V8 by 52.02 ms. Pressure exceeded its limit by 45.18 ms and trailed live V8 by 8.26 ms. The steady trials were 126.163, 134.429 and 143.770 ms. Only the first cleared the optional 130 ms goal.

## Public scoring context

The 3112.671 ms Burst TTFT was 36.62% of FIFO. The 134.429 ms steady gap was 32.03% of FIFO. Both are below half of baseline and would saturate the latency formula on these public inputs. Live V8 and V10-C also reached both caps. The official numerical result depends on the eight private traces and independent oracle.

## Evidence to retain

Keep results/practice.json unchanged. SHA-256 is 559d29780e169aaaa9b55a259a4e022d36fe99e727db846ab116bdab23436873. V11_AUDIT.txt contains the full reconstruction. evidence/trials.csv and evidence/paired.csv contain all arms. Run `python -B inspect_v11.py` to reconstruct evidence/longest_gaps.csv. Gaps use one-based token numbers. Historical comparisons across sessions have different runtime conditions.

For replication run the unchanged notebook in a fresh T4 session and store the second file as results/practice_repeat.json. Run `python -B evidence.py results/practice.json results/practice_repeat.json`. A repeat tests reproducibility. It cannot erase this run's misses under the existing rule. The required participant-authored report.pdf is still outstanding. Check organizer eligibility and repository visibility instructions before any release.

## Verification background

| Evidence | State |
| --- | --- |
| Adapter SHA-256 | 8250c34685a664f8c01e441b4ab84d0c2bacbbaeff88647d12861576db6bc6cd |
| Local suite | 60 CPU tests passed, including mocked end-to-end audit and invalid evidence handling |
| Four-policy study | 1,800 synthetic scenarios and 3,047,272 matched integer positions |
| Additional randomized checks | 2,000 synthetic scenarios and 2,818,476 matched integer positions |
| Notebook | Self-contained source verified against the project |
| Official numerical score | Unknown. The organizer uses eight hidden traces |

## Interview rehearsal

Follow one new request from Engine.step through admission and a 128-token prefill. Locate the immediate callback in _commit. Show why a follower consumes a slot and receives exactly one callback for each owner token. Trace one Pressure exchange with finish_barriers, extra_service and reserves. Use the raw callback times to recompute the chosen interval. Explain how silent prefills differ from a final prefill, and why no token is visible before its target result is ready.

