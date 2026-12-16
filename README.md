# Two Clocks

A participant kit for building and measuring a local, streaming inference engine on one NVIDIA T4.

The benchmark studies the trade-off between **time to first token** for newly arrived requests and **inter-token latency** for already-streaming requests. The target is a pinned Qwen2.5-1.5B model, and a submitted engine must preserve the target's exact greedy token sequence.

> **Current project status:** the adapter in [`submission.py`](submission.py) is an implementation stub. The repository currently contains notebooks and raw practice results for V2-V5 experiments. V5 remains a candidate because it has no promoted production evidence; see [`V5_STATUS.md`](V5_STATUS.md).

## Contents

- [Challenge at a glance](#challenge-at-a-glance)
- [Repository map](#repository-map)
- [Run preparation](#run-preparation)
- [Prepare the public inputs](#prepare-the-public-inputs)
- [Implement the adapter](#implement-the-adapter)
- [Run and record experiments](#run-and-record-experiments)
- [Project evidence](#project-evidence)
- [Submit](#submit)
- [Reference documents](#reference-documents)

## Challenge at a glance

The benchmark runner releases tokenized requests in real replay time and repeatedly calls:

```python
engine.step(arrivals, emit)
```

The engine owns request state and KV cache state. It may admit at most eight requests, but must continue making progress when no new requests arrive.

| Benchmark family | Requests | Scored metric |
| --- | --- | --- |
| **Burst** | 12 public requests | p95 time to first token |
| **Streaming Pressure** | 4 steady streams plus 8 long prompts | p95 of each steady stream's worst inter-token gap |

The public workloads are practice fixtures; official scoring uses separate hidden traces. A submission must remain correct across prompt lengths of 1-768 tokens, output budgets of 1-64 tokens, irregular arrivals, and more than eight queued requests.

Read [`problem-statement.md`](problem-statement.md) for the complete contract and [`evaluation.md`](evaluation.md) for scoring and guard conditions.

## Repository map

| Path | Purpose |
| --- | --- |
| [`submission.py`](submission.py) | Required benchmark adapter. Exports `make_engine(context, variant)`. |
| [`public-workloads.json`](public-workloads.json) | Public Burst and Streaming Pressure manifests. |
| [`adapter-canary.json`](adapter-canary.json) | Synthetic logits and expected tokens for a small correctness check. |
| [`benchmark/prepare_inputs.py`](benchmark/prepare_inputs.py) | Converts workload manifests into target-tokenizer inputs. |
| [`benchmark/setup_t4.py`](benchmark/setup_t4.py) | Configures and verifies the pinned Colab T4 environment. |
| [`benchmark/requirements-t4.txt`](benchmark/requirements-t4.txt) | T4 runtime dependencies. |
| [`colab.ipynb`](colab.ipynb) | Notebook for setup and public-input preparation. |
| [`Notebooks/`](Notebooks/) | Experiment notebooks, including V5. |
| [`Results/`](Results/) | Raw practice traces from V2-V5 experiments. |
| [`V5_STATUS.md`](V5_STATUS.md) | V5 evidence and promotion status. |
| [`problem-statement.pdf`](problem-statement.pdf) | Human-readable participant brief. |
| [`evaluation.pdf`](evaluation.pdf) | Human-readable scoring rules. |

## Run preparation

### CPU-only preparation

Use Python to install the tokenizer dependency and convert the public workload:

```bash
python -m pip install -r benchmark/requirements.txt
python benchmark/prepare_inputs.py --out public-inputs.json
```

The preparation command does not run inference and does not require a GPU. It produces a `public-inputs.json` file containing:

- `burst`: 12 tokenized requests
- `pressure`: 4 steady streams and 8 delayed prompts

### Hosted T4 setup

1. Open [`colab.ipynb`](colab.ipynb) or create a fresh Colab runtime.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Confirm the hardware and install pinned dependencies:

```bash
python benchmark/setup_t4.py
```

The setup script checks:

- Colab is running on a NVIDIA T4
- The pinned target checkpoint can be imported
- CUDA tensors can be allocated
- PyTorch and Transformers versions match the benchmark environment

Do not begin timed measurements if the setup check fails. Stop, preserve the traceback, and rerun setup after changing the runtime.

## Prepare the public inputs

The converter uses the pinned target revision:

- Target: `Qwen/Qwen2.5-1.5B`
- Revision: `8faed761d45a263340a0528343f099c05c9a4323`
- Precision: FP16

It repeats and truncates the tokenized record text to each manifest prompt length. No special tokens are added.

```bash
python benchmark/prepare_inputs.py --out public-inputs.json
```

For a quick format check, inspect the generated structure:

```bash
python -m json.tool public-inputs.json
```

## Implement the adapter

Complete [`submission.py`](submission.py) by creating an engine that supports both required variants:

```python
def make_engine(context, variant):
    ...
```

The context exposes:

| Attribute | Type/value |
| --- | --- |
| `context.target` | Transformers `Qwen2ForCausalLM`, FP16 on CUDA |
| `context.device` | `"cuda"` |
| `context.eos_id` | Target EOS token ID |
| `context.max_active` | `8` |

An engine implementation should:

- Keep queued and admitted requests in instance state.
- Make progress from `step(arrivals, emit)` calls even when `arrivals` is empty.
- Emit exactly the requested number of tokens.
- Emit host-ready integer token IDs synchronously.
- Commit EOS as an ordinary token; EOS must not stop the replay early.
- Preserve target argmax behavior, including lowest-ID tie breaking.
- Disable or replace the optimization in the `ablation` variant.
- Start every warmup and timed replay with fresh engine state.

Do not inspect future arrivals, identify fixtures from request IDs or arrival patterns, reuse cache state across timed trials, or reproduce target-only outputs for a workload outside the inference path.

## Run and record experiments

Each experiment should include a controlled baseline, the optimized implementation, and an ablation. Warm the engine and target before timing, reset CUDA peak-memory accounting, and run three trials per variant and workload.

The raw JSON should use the required structure:

```text
environment
  gpu
  torch
  transformers
  target_revision
workloads
  burst
    baseline
      trials
    optimized
      trials
    ablation
      trials
  pressure
    baseline
      trials
    optimized
      trials
    ablation
      trials
```

Every trial should record `peak_allocated_mib`, `token_ids`, `scheduled_arrival_ms`, and `commit_ms`.

Before interpreting timings:

1. Verify every optimized and ablation token sequence against the target oracle.
2. Keep only exact runs for numerical comparisons.
3. Report Burst TTFT p95 and Pressure worst-stream-gap p95.
4. Check Burst and Pressure makespan guards.
5. Inspect one timestamped trace or internal counter that explains the measured mechanism.

The pinned runtime is:

- PyTorch `2.12.0+cu126`
- Transformers `5.15.1`
- NVIDIA T4

## Project evidence

The repository includes practice results at several experiment stages:

- [`Results/practice.json`](Results/practice.json): public baseline result
- [`Results/practice_v2.json`](Results/practice_v2.json): V2 experiment
- [`Results/practice_v3.json`](Results/practice_v3.json): V3 experiment
- [`Results/practice_v4.json`](Results/practice_v4.json): V4 experiment
- [`Results/practice_v5.json`](Results/practice_v5.json): V5 candidate

Raw result files are evidence, not promotion claims. V5 should be promoted only after a fresh T4 run demonstrates exact target output and acceptable latency and memory guards. Its current offline evidence is summarized in [`V5_STATUS.md`](V5_STATUS.md).

## Submit

Before the deadline:

1. Implement `make_engine(context, variant)` in [`submission.py`](submission.py).
2. Make the repository public.
3. Add a hand-typed report named `report.pdf`.
4. Preserve a raw public replay named `results/practice.json`.
5. Keep `requirements.txt` valid, even if it is empty.
6. Commit all judged source and evidence to the submitted SHA.

The judged repository paths are:

```text
README.md
submission.py
requirements.txt
report.pdf
results/practice.json
```

Submit the GitHub repository URL and full commit SHA as directed by the event announcement.

## Reference documents

- [`problem-statement.md`](problem-statement.md) - challenge contract
- [`evaluation.md`](evaluation.md) - exact scoring and guard rules
- [`problem-statement.pdf`](problem-statement.pdf) - PDF brief
- [`evaluation.pdf`](evaluation.pdf) - PDF scoring document
- [Pinned target checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)
- [Optional draft checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)
