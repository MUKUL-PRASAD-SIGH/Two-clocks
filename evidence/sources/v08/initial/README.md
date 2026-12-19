# TwoClock V7 | Exact greedy inference on one T4

Private IICPC Winter AI Hackathon project for **Drafts on Two Clocks**. Run Qwen2.5-1.5B base with a bounded exact-prefix cache and a scheduler that gives older streams priority. **V7 is measured on T4.** All 7,296 positions matched the local reference. Pressure steady gap improved from 167.74 to 156.47 ms against paired V6. Burst first-token latency increased from 3348.64 to 3492.96 ms despite identical paired commit order. Both public caps held. Retain V6 for replication. Preserve results/practice.json before rerunning.

See [V7_STATUS.md](V7_STATUS.md) for the measured V7 experiment and [V6_STATUS.md](V6_STATUS.md) for the measured checkpoint, [RESEARCH.md](RESEARCH.md) for experiments and references, [V5_STATUS.md](V5_STATUS.md) for the measured comparison and [AGENTS.md](AGENTS.md) for the private handoff.

## Run V7

Open [TwoClock_v7_T4.ipynb](notebooks/TwoClock_v7_T4.ipynb) in a fresh hosted Google Colab session. Select **Runtime → Change runtime type → T4 GPU** and then **Runtime → Run all**. The notebook includes its own source snapshot, checks the GPU and downloads practice_v7.json. It needs network access for packages and model weights. Keep the original file. A partial run cannot establish an improvement.

To run from a clean checkout instead, start at the project root in a disposable hosted Colab T4 environment. The organizer installer removes torchaudio and installs the pinned stack. Baseline and candidate use PyTorch 2.12.0+cu126 with CUDA 12.6, Transformers 5.15.1, FP16 and SDPA.

```sh
python benchmark/setup_t4.py
python check_adapter.py
```

After setup, the single reproduction command for results/practice.json is

```sh
python practice.py
```

Run `python compare.py` after completion. Archive prior results before rerunning. For the standalone notebook download, copy the **unchanged** practice_v7.json into results/practice.json for comparison in the matching checkout. Archive a second copy as results/practice_v7.json. The measured snapshot contains both raw copies. Run python -B inspect_v7.py for V7 trace details. Keep the archived V6 files unchanged. Run python -B inspect_pressure_v6.py to reconstruct the largest steady gaps from the archived V6 run.

## Implementation

| Arm | Scheduler | Model and cache |
| --- | --- | --- |
| baseline | FIFO, each active decoder once, then one oldest 128-token prefill chunk | Eager target only |
| v5_control | Previous V5 transfers and rotation | Graph decode, private per-request KV |
| ablation | V6 age-aware policy | Graph decode with exact prefix copies |
| optimized | V7 defers newly opened prefill after an extra short turn | Graph decode with exact prefix copies |

The judge calls `submission.make_engine(context, variant)` for optimized and ablation. Only the local driver also builds the baseline and the extra V5 control. The V5 control reuses the instrumented V6 code with both changes disabled. Its timing can differ from the archived V5 run. The lower-level Engine constructors support historical simulations. Use the factory for actual runs.

Each production forward contains one request. The engine queues overflow, admits up to eight requests and emits each Python integer immediately. It decodes through EOS. The last prompt chunk provides the first token. All future decode calls use the previous committed token. No request labels or future inputs enter scheduling.

The adapter compares actual token IDs from position zero. It copies complete 128-token blocks into independent per-layer storage and recomputes at least the last chunk. Each engine starts empty. Prefix reuse never changes the checkpoint, attention mask policy or numerical precision. The CUDA graph records fixed-shape work. Dynamic attention and cache updates remain outside capture.

## Checks and evidence

Offline checks use Python 3.10+ and the standard library. Run from the project root.

```sh
python -B -m unittest -q
python -B replay_v7.py
python -B screen_v7.py
```

- The first command runs 33 tests. The notebook runs 29, omitting four historical V4 tests that import the V3 timing archive. The scheduling simulations use synthetic token prefixes and service costs. Their outputs are included as text files.
- preflight.py checks 103 graph and 20 prefix-branch logit vectors on the pinned target. It also measures the cost of copying versus recomputing five prefix sizes and compares graph and eager decode after timing.
- practice.py writes three trials per required variant per workload, plus six V5 control trials. Warmup uses separate engines. Factory time is recorded separately. Peak allocation resets before every timed replay.
- audit_results.py checks 7,296 local output positions, arrivals, commit times, nearest-rank p95, three-trial medians, guard calculations, graph counts and cache accounting. compare.py flags increases against both V6 references. The notebook embeds only the historical fields these checks need.
- results/practice_v1.json through results/practice_v7.json are archived originals. Older notebooks and experiment scripts preserve their version-specific behavior. The organizer independently measures eight hidden traces. Public measurements cannot establish an official score.

## Credits and release

IICPC supplied the adapter contract, fixtures, installation scripts and input preparation. Verify redistribution permission before public release. The target is [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) at revision 8faed761d45a263340a0528343f099c05c9a4323. The project uses [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE). No weights or extra dependencies are bundled. OpenAI ChatGPT assisted with code, experiments, analysis, research and documentation. The participant must understand the implementation and personally write the required report. Keep the repository private until the visibility question is resolved.
