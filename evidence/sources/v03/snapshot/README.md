# TwoClock V3 candidate

This directory is a separate experiment. Keep V2 as the measured reference. Read [RESEARCH.md](RESEARCH.md) for the diagnosis, research, simulations and limits. The archived notebooks reproduce V1 and V2 only. The V3 companion notebook embeds a fresh independent source snapshot.

## CPU checks

Run from this directory with Python 3.10 or newer.

```sh
python -B -m unittest -v
python -B simulate.py
python -B trace_check.py
```

## Hosted Colab T4 experiment

Use a fresh disposable T4 session. The organizer installer removes torchaudio and pins packages. Use the companion V3 notebook or run the commands below from this source tree.

```sh
python benchmark/setup_t4.py
python check_adapter.py
python practice.py
python compare.py
```

The single reproduction command after setup is `python practice.py`. It produces results/practice.json. The V3 notebook downloads a copy as practice_v3.json. No V3 GPU numbers are bundled. The offline audit compares token IDs with V1 and checks medians, scheduled releases and local guards. A shared reference cannot prove independent oracle correctness.

The baseline uses FIFO decode and one prefill chunk. In this experiment ablation runs the V2 scheduling policy and optimized runs V3. The three variants rotate order each round. The comparison is one controlled test of the fairness policy as a whole. See submission.py for the implementation, practice.py for timing, and compare.py for the preservation checks.

## Provenance and submission

The benchmark setup, input preparation, dependency pins, canary and workload fixture come from the supplied IICPC participant kit. Confirm redistribution rights before publishing kit materials. Target is Qwen/Qwen2.5-1.5B at revision 8faed761d45a263340a0528343f099c05c9a4323 using PyTorch FP16 SDPA and Hugging Face Transformers. See https://huggingface.co/Qwen/Qwen2.5-1.5B and the respective project licenses. No model weights are bundled. OpenAI ChatGPT assisted with the scheduler, driver, tests and documentation. Review all code and disclose assistance in the contributions section.

Keep private until the organizer resolves the conflicting visibility instructions. Before submission verify results/practice.json matches the chosen implementation and add your own hand-typed 3–5 page report.pdf. Cover hypothesis, design, measured metrics and raw data link, one observed mechanism and limitation, and contributions. Verify a fresh checkout and record the submitted commit SHA.
