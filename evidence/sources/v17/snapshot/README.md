# TwoClock V17 | Drafts on Two Clocks

Experimental candidate for a single hosted Colab T4. V12, V14 and V16 remain independent controls. No V17 GPU results are bundled.

## Reproduce

From this directory on a fresh T4 run `python benchmark/setup_t4.py` then `python check_adapter.py`. The supplied setup changes packages, including removing torchaudio. It targets PyTorch 2.12.0+cu126, Transformers 5.15.1 and FP16 Qwen/Qwen2.5-1.5B at revision 8faed761d45a263340a0528343f099c05c9a4323. Internet access is needed for packages and weights.

The public practice command is

```bash
python benchmark17.py
```

This writes results/practice.json. It moves an old results directory aside. Use --resume only to continue an interrupted attempt in the same environment. Keep assertions enabled. Per trace, a fresh process loads weights and computes an isolated 128-token greedy reference. Each replay gets warmup and a new engine. Order is shuffled, reversed and rotated. Public outputs are cross-checked against v1ref.json in the harness only. The adapter never reads it. Public runs include 36 timed replays. Research uses 192. A failure halts comparison. Preserve the failed logs and partial JSON. Never discard unfavorable runs.

## Read the evidence

- Require complete.json, exact sequences and all eligibility guards. A makespan above 125% of FIFO fails either family. Pressure also caps TTFT at 125% of FIFO.
- scoring.csv and ranking.csv show local latency proxies. The cap is reached at half the baseline median. Hidden traces and judge IPC determine official scores. Local callback timestamps omit judge IPC.
- medians.csv and trials.csv include first-token, completion, gap and allocated memory measures. Pressure uses the maximum consecutive gap per steady stream then nearest-rank p95 across four streams. delayed_max_ms excludes those streams. gap_p95 pools all consecutive gaps. over185 counts nonsteady gaps above the internal design threshold.
- paired.csv compares V17 with each control. Negative percent means faster or lower. nine_metrics.csv tracks four Burst and five Pressure checks. The strict column includes the best live controls and a historical per-metric envelope in limits17.json. Those historical minima span sessions and cannot be treated as one engine.
- family_effects.csv uses trace medians as observations. Its optional 95% percentile ranges resample four synthetic traces 5,000 times. They describe sensitivity to trace mix only. One public trace per family has no such range. New independent sessions are needed for hardware variance.
- Prefer exactness and all guards, then both family scores. If capped, compare raw margins to half FIFO, the worst fresh-trace regressions and consistency across sessions. Do not promote V17 on a tie alone. A different winning adapter requires a new final run with its own corresponding ablation and source.

## Experiments

Run `python benchmark17.py --mode research --seed 170001` after saving public evidence. To replicate, use independent sessions with seeds 170002 and 170003 and retain all three. Boundary lengths, staggered releases, 0% and 25% duplicates, mixed budgets, sparse releases, shared prefixes and a shared-prefix recovery probe are synthetic tests. The last probe deliberately creates favorable conditions for recovery. Report separately if the mechanism is inactive elsewhere.

Use `python live_check.py` to rehearse timestamp inspection on two locally generated mini-traces. The organizer supplies the actual live inputs. Run `python -B -m unittest -q` for CPU tests and `python screen.py` to regenerate simulation.csv. The lab archive keeps exploratory.csv from earlier tuning for provenance. Only simulation.csv represents the current scheduler.

## Code map

- submission.py exports make_engine. Engine.step handles admissions and token callbacks. _save_prefix, _restore and _join manage within-replay reuse. PiecewiseDecode captures graph segments. The factory creates fresh state.
- _protect limits early deferral. _worth_staging forecasts whether to expand late recovery. _limit_prefill reserves estimated time to reach every decoder in order. It takes the minimum of last emission plus 185 ms minus current time and predicted decode time through that position, then subtracts a reserve. Silent blocks omit the unused output projection. A final block gets its own cost estimate. One block can still run when the estimate is infeasible to allow progress. This is a soft target.
- V17 leaves KV on GPU. Compare peak memory against V14 and V16. A smaller transfer count can cost memory. The ablation disables expanded recovery via allow_tail while keeping the same GPU backend. phase_checks, phase_more and phase_less describe exposure and decisions relative to a uniform cost estimate. A change in these counters alone does not establish a timing benefit.
- practice.py implements the public driver. worker.py measures fresh replays. preflight.py checks GPU cache and logits. benchmark17.py validates and exports. compare.py summarizes. legacy_v12.py, v14.py and v16.py are prior controls. Other legacy modules support CPU experiments.

## Prior evidence and research question

The archived core and full T4 sessions put V12 first for Pressure steady gap in both. V14 led Pressure TTFT and delayed gaps. V16 did not dominate. The experiment asks whether keeping KV resident and reserving per-stream time during late recovery preserves the V12 steady gap while approaching V14 first-token latency. The controls differ on multiple axes. Attribute causal effects only to the isolated ablation.

The final CPU event model covered 1,755 schedules and 718,385 synthetic token emissions. Against V16, V17 won 17, tied 159 and lost 24 of 200 synthetic Pressure gap comparisons. The recovery ablation tied on the 300 broad synthetic cases. For 24 public-shaped Pressure schedules, median modeled TTFT was about 6,112 ms versus 6,318 with recovery disabled. These are hypotheses under modeled costs. They cannot validate GPU numerics, memory or latency.

## Reading and credits

- [Sarathi-Serve](https://arxiv.org/abs/2403.02310) motivates bounding interference from prefill chunks.
- [Deadline-aware adaptive prefill](https://arxiv.org/abs/2609.07883) motivates fitting work into remaining decode time.
- [Tokens in the Bank](https://arxiv.org/abs/2612.10091) studies cumulative reserves. Here one long gap remains visible even after many early tokens.
- [OrbitFlow](https://arxiv.org/abs/2601.10729) motivates testing KV movement against residency. Its long-context setting differs from this benchmark.

Credits include the IICPC participant kit for fixtures and setup, Qwen for the model, PyTorch and Hugging Face Transformers for inference, and earlier TwoClock implementations. AI assisted coding, testing and documentation. Review all code and disclose assistance. The participant must personally write the required 3–5 page report.pdf, including interpretation, contributions and raw evidence links. No report or official score is supplied. Resolve conflicting repository visibility instructions with IICPC before publishing.
