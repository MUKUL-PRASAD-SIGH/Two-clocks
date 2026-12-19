# V13 first T4 measurement · 18 December 2026

Keep V12 as the development base. V13 won four medians, tied one and lost four against live V12. It beat each live V8 through V11 variant on all nine. Against the earlier comparison it won seven, against the expanded optimized references it won one, and against the expanded all-arm records it won none. The scorecard uses the last definition.

The notebook's embedded adapter hash matched the receipt. All embedded Python sources matched the V13 snapshot. All 20,064 timed output positions and 199 additional probes passed the local audit. Both public latency formulas reached 20. No official hidden score is available.

## Pressure tradeoff

V13 improved first-token p95 over live V12 by 292.19 ms, but remained 179.46 ms above the original record. Peak allocation was 3,051.131 MiB, 6.739 MiB below the original limit. The GPU-only variant reached 6,589.841 ms and 3,072.350 MiB. Thus the new schedule without staging recovered 272.10 ms of the 292.19 ms difference. The staged version reserved 45.5 MiB of pinned host memory. Each Pressure trial moved 6,964 positions each way over nine round trips, about 381 MiB total transfer volume under the FP16 layout.

Every V13 Pressure trial's largest delayed gap was between tokens two and three of p5. The first intervening callback took 179–181 ms. Two other requests emitted before p5 resumed. The last prompt received its first token about 33–34 ms later. The GPU-only control still had a 227.329 ms median maximum gap, versus 231.102 ms with staging and 182.383 ms for V12. This points to scheduling as the first issue to isolate. It does not prove which operation caused the silence. Request labels belong only in offline analysis.

Test a bound on consecutive prefill work based on the oldest active stream's remaining gap budget. Compare with the unchanged V12 and V13 controls and monitor first-token latency, makespan and both gaps. No promotion on these results. Preserve all raw trials.
