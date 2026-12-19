# TwoClock | Public practice

Private development build for IICPC Drafts on Two Clocks. The V1 T4 run is archived in `results/practice_v1.json`. V2 measurements are pending. The notebooks contain version-specific source snapshots.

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

Keep private until the organizer resolves the conflicting visibility instructions. Before submission include the actual results/practice.json and your own hand-typed 3–5 page report.pdf. Cover hypothesis, design, measured metrics and raw data link, one observed mechanism and limitation, and contributions. Verify a fresh checkout and record the submitted commit SHA.
