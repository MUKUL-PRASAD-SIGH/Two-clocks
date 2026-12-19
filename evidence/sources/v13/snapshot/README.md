# TwoClock V13

Private IICPC Drafts on Two Clocks research candidate · 18 December 2026

**Experimental only.** V12 remains the measured development reference. V8 remains the formal fallback. Consult [RESEARCH.md](RESEARCH.md) for the two measured V12 runs, transfer assumptions and the observed risks. There are no V13 GPU results. Confirm eligibility of local pinned host cache storage and duplicate joining before submitting. The optimized engine reserves 45.5 MiB of pinned host storage.

## Run on a fresh hosted T4

Upload [TwoClock_V13_T4.ipynb](notebooks/TwoClock_V13_T4.ipynb) in Google Colab. Select one T4 and choose Run all. No archive or Drive mount is needed. The organizer installer modifies this disposable runtime, including removing TorchAudio. Internet is needed for packages and the pinned model. A separate process runs the experiment. The notebook downloads practice_v13.json and provides V13_evidence.zip containing the raw receipt, scorecard, trial and paired data, limits, audit log, mini-trace results and adapter.

For a clean checkout, use this directory as the project root. In a disposable Colab T4 environment, set up once and run the canary.

```sh
python benchmark/setup_t4.py
python -B check_adapter.py
```

Reproduce the public measurement and audit with one command.

```sh
python -B practice.py && python -B evidence.py
```

Save results/practice.json unchanged. For another session, keep a distinct file and run `python -B evidence.py results/practice.json results/repeat.json`. The audit rejects duplicated timestamp arrays. Verify independence manually. A valid run that misses targets produces a HOLD and keeps all evidence. A failed integrity check raises an error. The evidence directory contains the HTML scorecard for single runs and trial and paired CSVs. For a Colab result copied back into a checkout, the same offline audit accepts its path as an argument.

## What the driver measures

The judge entry point is `submission.make_engine(context, variant)`. The adapter uses the supplied Qwen2.5-1.5B target in FP16 SDPA. Scheduling decisions use arrived inputs, remaining service, observed timing and cache ownership. One forward handles one request. Full prompt blocks retain the 128-token boundary. Each eligible live pair uses two slots. Outputs are host-ready greedy IDs emitted synchronously, including EOS through the requested length. There is no generated-feature bank in V13. Legacy controls use their historical paths privately.

| Arm | Change |
|---|---|
| baseline | FIFO, eager model, one decode per owner followed by one prefill chunk |
| optimized | Recovery forecast, one idle cache staged in host memory, V12 graph paths |
| ablation | Same V13 scheduling rules with GPU-only cache storage |
| unpaired | V13 with joining disabled |
| v8, v9, v10a, v10b, v10c | Earlier policies instantiated in legacy_v10.py |
| v11, v12 | Frozen measured adapters in legacy_v11.py and legacy_v12.py |

Eleven arms × two workloads × three trials give 66 timed replays and 20,064 output positions. Every trial has the supplied warmup and fresh state. Each version is compared to the same FIFO and references. The offline gate checks full-precision medians. The first count compares optimized releases and seven live historical versions. The strict count also includes all 68 historical controls. Keep both counts. All nine strict wins, exact outputs, valid guards, half-FIFO primary ratios and independent replication are the private promotion criteria. The organizer uses separate hidden traces and scoring.

## Independent checks and development evidence

```sh
python -B -m unittest -q
python -B review_archive.py
python -B screen13.py
python -B factors13.py
python -B generalize13.py
python -B generalize13.py --holdout
python -B build_notebook.py --test
```

CPU checks require standard Python 3.10 or newer. The driver test uses in-memory fakes. The archive audit reconstructs 756 medians from history/raw and verifies history/seed_110001.json. The sensitivity model writes screen13.csv. It has no CUDA measurements. The builder tests the unpacked notebook in a clean directory.

On the pinned T4, optionally run `python -B study_gpu.py --seed 110001 --repeats 4` for a direct V13 versus V12 synthetic comparison. This creates research_runs/v13_seed_110001.json separately. Use seeds 110002 through 110010 to vary input layouts. Preserve failures and keep synthetic results separate from public scoring. Previous records under history and results are historical inputs. Never rename an older receipt as V13.

Run `python -B study_gpu.py --challenge --seed 130013 --repeats 4` to measure the seven previously active simulation layouts and one inactive comparison case. Both optional studies are disabled by default. The historical V12 experiment files are retained for context.

## Release and attribution

Confirm organizer acceptance of simultaneous duplicate execution before using it in a submission. The organizer asks for a personally written, hand-typed 3–5 page report.pdf. Write the narrative yourself and link the real results/practice.json. Keep this working archive private pending clarification of conflicting visibility instructions. Check redistribution rights before releasing fixtures, notebooks or historical data. Require separate explicit approvals for each commit and each push. No publication or submission has been performed.

IICPC supplied the challenge, fixtures, canary, installer and input converter. The target is [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) in FP16, using [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) 2.12.0+cu126 SDPA and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE) 5.15.1. The installer also uses [TorchVision](https://github.com/pytorch/vision/blob/main/LICENSE) 0.27.0+cu126. No weights are bundled. OpenAI ChatGPT assisted with implementation, debugging, experiment design, analysis and documentation. Review every line and disclose assistance accurately.
