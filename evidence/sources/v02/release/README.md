# TwoClock | Public practice

Private development build for IICPC Drafts on Two Clocks. The V1 T4 run is archived in `results/practice_v1.json`. The V2 T4 results are included. The notebooks contain version-specific source snapshots.

## V2 public T4 measurements

Run `python audit_results.py` from the root to verify the archived reference, scheduled releases, token counts, timestamp metrics and eligibility guards offline. The check compares results/practice.json against the archived local V1 baseline. It cannot establish independent judge correctness. The V2 download is preserved unchanged in results/practice_v2.json and initially copied to results/practice.json.

Medians of three trials per variant. All 18 trials passed local checks. All 5,472 token positions matched the V1 local reference.

| Metric | FIFO baseline | V2 optimized | V2 ablation |
| --- | ---: | ---: | ---: |
| Burst p95 TTFT, ms | 8241.95 | 7358.29 | 7759.93 |
| Burst makespan, ms | 11781.46 | 11746.99 | 11599.30 |
| Burst peak allocated MiB | 3043.64 | 3043.91 | 3043.91 |
| Pressure p95 TTFT, ms | 12186.14 | 11169.69 | 12123.37 |
| Pressure p95 worst gap, ms | 328.67 | 255.69 | 433.62 |
| Pressure makespan, ms | 13646.91 | 13670.96 | 13618.60 |
| Pressure peak allocated MiB | 3057.87 | 3078.02 | 3057.95 |
| Pressure delayed requests, median of trial maximum gaps, ms | 332.74 | 4356.33 | 390.64 |

Pacing deferred 70 decode turns per optimized Pressure trial and zero on Burst. Burst differences between optimized and ablation cannot be credited to pacing. In each optimized Pressure trial the largest delayed-request gap was between p3’s first two tokens (4348.42, 4356.33 and 4486.68 ms). The current FIFO slot repeatedly serves its head until completion. The scored steady-stream metric excludes these delayed requests. The hidden suite can have different output budgets.

**Next experiment.** Preserve V2. In a separate candidate, rotate the served short request to the back of its group after each token, keeping one shared turn per step. Add a deterministic fairness test with competing short streams. Compare all-stream gaps, first-token latency, makespan and exactness on fresh T4 replays. Rotating can delay slot release for queued requests. Do not promote this idea without measurements.

## Reproduce

On a fresh Google Colab hosted runtime select one T4 before uploading. Work from this directory in a terminal or prefix shell commands with ! in Colab. The organizer installer replaces Torch packages and removes torchaudio. Use a disposable runtime. Model and package downloads require network access before timing.

1. Run `python benchmark/setup_t4.py` to install and check the pinned stack.
2. Run `python -m unittest -v` and `python check_adapter.py` for CPU simulation and a CUDA tensor canary.
3. Reproduce the raw evidence with one command from this directory.

```sh
python practice.py
```

Save results/practice.json before disconnecting. A partial file indicates an unfinished run. The optional companion notebook contains this source snapshot. After editing the source, run the commands from your edited checkout instead.

## What to inspect

- submission.py owns FIFO admission, per-request KV state, and greedy decoding. Each round schedules decode work before prefill. The last prompt chunk immediately emits token one. Each later forward consumes the previous token. EOS counts toward the budget like any other token.
- Baseline advances every decoder once and uses one oldest-first chunk of at most 128 tokens per round. Both ablation (V1) and optimized (V2) allow one extra chunk with at least two pending prompts and at most two decoders, rechecking decode pressure after the first chunk. The extra work can reduce queue delay or lengthen gaps. Measure both. No batching or speculative model is used.
- Only V2 paces decoding. If a request has an original output budget at most half the largest among current decoders, it shares one FIFO decode slot with other such requests per step. Remaining decoders receive one turn each. This keeps work bounded between longer streams but can increase shorter streams’ gaps. A short request can wait behind earlier ones, which have bounded budgets. Long outputs do not always identify latency-sensitive users. No cohort labels or fixture IDs enter the decision. deferred_decodes counts skipped request-turns, not distinct requests. Compare V2 with ablation to isolate this effect. Equal-budget requests never activate pacing.
- practice.py constructs the fixture, removes steady labels before delivery, and timestamps commits with a host monotonic clock. Each of 18 trials uses a fresh warmup and engine. Inspect extra_chunks, commit_ms and median metrics. A zero counter means the mechanism did not activate. Compare the largest gap of each steady stream and the slowest first tokens across variants.
- Exactness here compares against the first local baseline trial. This shares the model wrapper and cannot detect all systematic errors. The hidden judge has an independent oracle. Inspect the first differing position if any exact_fraction is below one. Check baseline repeatability before interpreting performance. The local 90 s check detects overruns after a step returns.
- CPU tests use a synthetic model and byte stand-in for tokenization. They exercise control flow only. check_adapter.py uses synthetic GPU logits. Only practice.py runs Qwen.

## Provenance and submission

The benchmark setup, input preparation, dependency pins, canary and workload fixture come from the supplied IICPC participant kit. Confirm redistribution rights before publishing kit materials. Target is Qwen/Qwen2.5-1.5B at revision 8faed761d45a263340a0528343f099c05c9a4323 using PyTorch FP16 SDPA and Hugging Face Transformers. See https://huggingface.co/Qwen/Qwen2.5-1.5B and the respective project licenses. No model weights are bundled. OpenAI ChatGPT assisted with the scheduler, driver, tests and documentation. Review all code and disclose assistance in the contributions section.

Keep private until the organizer resolves the conflicting visibility instructions. Before submission verify results/practice.json matches the chosen implementation and add your own hand-typed 3–5 page report.pdf. Cover hypothesis, design, measured metrics and raw data link, one observed mechanism and limitation, and contributions. Verify a fresh checkout and record the submitted commit SHA.
