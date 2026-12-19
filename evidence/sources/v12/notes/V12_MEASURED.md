# TwoClock V12 · First measured T4 session
18 December 2026

**V12 won 9/9 against live V8, 8/9 against archived V8 and 7/9 against the strict historical and live limits.** V8 retains formal incumbent status under the existing rule. V12 is the strongest candidate to develop. The V8 live first-token margin on Pressure is just 5.545 ms and V12 lost two of the three individual trial comparisons there. Each other live version won Pressure first-token latency against V12.

| Metric | V12 median | Strict limit | Change |
|---|---:|---:|---:|
| Burst first token p95, ms | 2853.813 | 3037.703 | −6.05% |
| Burst makespan, ms | 5491.763 | 5991.829 | −8.35% |
| Burst maximum gap, ms | 135.211 | 160.723 | −15.87% |
| Burst peak, MiB | 3011.887 | 3020.775 | −0.29% |
| Pressure first token p95, ms | 6652.077 | 6390.289 | +4.10% |
| Pressure makespan, ms | 7990.396 | 8084.955 | −1.17% |
| Pressure steady gap p95, ms | 114.979 | 126.387 | −9.03% |
| Pressure delayed maximum gap, ms | 200.199 | 237.919 | −15.85% |
| Pressure peak, MiB | 3058.158 | 3057.870 | +0.009% |

The local audit verified 18,240 timed output positions and 199 additional probe positions. Both primary latency ratios reached the public formula cap. The private judge remains unobserved.

Against the same scheduler with eager prompt execution, V12 saved 241.18 ms of Pressure first-token time and 292.92 ms of makespan while adding 9.785 MiB. In the separate profile, the summed host intervals for silent blocks fell from 1205.03 to 664.20 ms. Timing intervals in that profile cannot be substituted for the measured trials. Burst shared 48 callbacks per trial. Pressure had no joins.

Prioritize reducing the graph buffer footprint, then use the recovered memory to test earlier admission of queued prompts. Keep the existing single-turn exchange as control. Test each change independently and preserve the seven current wins. Replicate the frozen V12 build on a fresh T4 before drawing general conclusions. This receipt covers public workloads only.
