# TwoClock V12 replication · 18 December 2026

Both T4 receipts have distinct timestamps and the same audited adapter. Separate runtime allocation cannot be established from the files. All 36,480 timed token positions and 398 additional probe positions passed the local checks.

| Comparison | First | Repeat |
|---|---:|---:|
| Live V8 | 9/9 | 9/9 |
| Archived V8 | 8/9 | 9/9 |
| Live V11 | 8/9 | 9/9 |
| Live V9 and each V10 variant | 8/9 | 8/9 |
| Strongest historical and live references per row | 7/9 | 7/9 |

Retain V12 as the development base. The all-runs promotion rule keeps V8 as the fallback. The repeat cleared the legacy V8/V9 comparison, while the first run missed archived V8 on Pressure first-token time. Both missed the strict Pressure first-token and memory targets. Both hit the maximum public latency formula on both traces. No private judge score is available.

Pressure first-token time fell from 6652.077 to 6552.393 ms. The paired V8 margin was only 5.545 and 10.336 ms. Peak allocation held at 3058.158 MiB versus 3057.870 MiB. Each V12 Pressure trial recorded 12 prefill holds, 2600 peak resident positions and the same slowest request, p6. Test cache headroom and admission timing separately. The observations do not establish causality. Keep the scheduler independent of request IDs.

Open either run's scorecard.html for its strict comparison. audit.txt includes every head-to-head count. trials.csv and paired.csv contain the two-run data. The first and second run directories contain the original JSON bytes. Use the V12 repository to rerun evidence.py on both files.
