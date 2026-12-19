# TwoClock | V5 decode scheduling experiment

Private IICPC Winter AI Hackathon development repository. V3 has measured T4 results. V4 has verified public T4 results in V4_STATUS.md. Review peak memory before promotion. The challenge serves Qwen2.5-1.5B base in FP16 on a single hosted Colab T4.

V5 measured 3,485 ms Burst p95 first token and 159 ms Pressure steady gap on the public T4 run. Review the 413 ms Burst streaming regression before promotion. Read [V5_STATUS.md](V5_STATUS.md), [V4_STATUS.md](V4_STATUS.md), [RESEARCH.md](RESEARCH.md), [V3_RESULTS.md](V3_RESULTS.md) and [AGENTS.md](AGENTS.md). Historical reasoning is preserved in [V3_RESEARCH.md](V3_RESEARCH.md). This is a private test bundle. The participant-written report is still outstanding.

## Reproduce

Use a clean copy of the code. Python 3.10+ is required for the offline checks. They use only the standard library.

```sh
python -B -m unittest -v
python -B experiment.py
```

Run the following in a fresh Google Colab hosted T4 runtime from the repository root. The organizer installer removes torchaudio and adjusts PyTorch dependencies. Use a disposable runtime with network access for packages and the initial model download. The optional standalone TwoClock_v5_T4.ipynb includes its own snapshot. Do not use a notebook snapshot to benchmark subsequent edits.

```sh
python benchmark/setup_t4.py
python check_adapter.py
```

The one reproduction command for results/practice.json after setup is

```sh
python practice.py
```

Then run `python compare.py`. Retain the original JSON and console output even when a metric regresses. Archive results before any rerun. The notebook downloads practice_v5.json. A partial file alone is not a valid run. The benchmark JSON is saved before the extra diagnostic and updated when that completes. The comparison requires all diagnostics.

## Execution

| Driver name | Scheduling | Forward implementation |
| --- | --- | --- |
| baseline | FIFO and one 128-token chunk | Stock Qwen2 |
| ablation | V4 rotation, admission protection and recovery | V4 graph decode |
| optimized | V4 with bounded turn transfers | Stock prefill and V4 piecewise decode |

Use submission.make_engine for all three. Engine alone is a scheduler used by historical CPU tests. Its internal ablation label still denotes V2 for those simulations. The factory maps the V5 ablation to the V4 policy. The judge needs only optimized and ablation. Never call the practice driver from submission.py.

Every production forward is one request wide. KV cache state belongs to its request. Fresh graph buffers are local to a single engine. The factory captures fixed computation before timing and records its setup duration separately in the driver. Both optimized and ablation use graph replay. Only the baseline runs eager decode. No candidate may silently fall back to eager on the pinned model. The adapter canary deliberately uses a synthetic callable.

## Verification

- preflight.py checks raw next-token logits on independent caches, then a separate postrun diagnostic compares short decode sequences.
- practice.py records 18 timed trials across both workloads, rotating mode order. It logs every token and callback time, memory peaks, graph call counts, setup time and scheduling counters.
- audit_results.py checks the public raw outputs against V1. compare.py also compares same-session V4 and the archived V4 metrics. Only the official judge has the independent hidden oracle.
- sensitivity_v4.py analyzes the V3 traces offline. Its output contains no measured V4 latency. simulate.py, trace_check.py and sensitivity.txt concern earlier scheduling work.
- Results from V1 through V5 remain under results/ with versioned filenames. Older notebooks under notebooks/ contain earlier code. None should be mistaken for a V5 run.

## Credits and restrictions

IICPC supplied the interface, public fixtures, installation scripts and input preparation. Confirm redistribution permission before publishing them or embedded copies. Model [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) revision 8faed761d45a263340a0528343f099c05c9a4323 uses FP16 and SDPA. The runtime uses [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) 2.12.0+cu126 and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE) 5.15.1. No model weights are bundled. Papers and runtime references are in RESEARCH.md. OpenAI ChatGPT assisted with the scheduler, graph implementation, tests, analysis and documentation. Review all code and disclose assistance. The participant must write the actual report. Keep private until visibility instructions are resolved.
