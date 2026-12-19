# TwoClock V8 | Exact greedy inference on one T4

Private IICPC Drafts on Two Clocks experiment. **V8 leads the measured public comparison with eight improvements and one tie. V6 remains the fallback.** See [V8_STATUS.md](V8_STATUS.md), [RESEARCH.md](RESEARCH.md), [AGENTS.md](AGENTS.md) and the archived [V7 results](V7_STATUS.md). All 9,120 local token positions matched. The steady gap was 143.68 ms. Run python -B inspect_v8.py for the independent comparison. Archive the measured output before rerunning.

## Run V8

Open [TwoClock_v8_T4.ipynb](notebooks/TwoClock_v8_T4.ipynb) in a fresh hosted Google Colab session. Select **Runtime → Change runtime type → T4 GPU** and then **Runtime → Run all**. The notebook includes its own source snapshot, checks the GPU and downloads practice_v8.json. It needs network access for packages and model weights. Keep the original file. A partial run cannot establish an improvement.

To run from a clean checkout instead, start at the project root in a disposable hosted Colab T4 environment. The organizer installer removes torchaudio and installs the pinned stack. Baseline and candidate use PyTorch 2.12.0+cu126 with CUDA 12.6, Transformers 5.15.1, FP16 and SDPA.

```sh
python benchmark/setup_t4.py
python check_adapter.py
```

After setup, the single reproduction command for results/practice.json is

```sh
python practice.py
```

Run `python compare.py` after completion. Archive prior results before rerunning. For the standalone notebook download, copy the **unchanged** practice_v8.json into results/practice.json for comparison in the matching checkout. Archive a second copy as results/practice_v8.json. Keep V6 and V7 unchanged. An incomplete audit cannot promote V8.

## Implementation

| Arm | Scheduler | Model and cache |
| --- | --- | --- |
| baseline | FIFO, each active decoder once, then one oldest 128-token prefill chunk | Eager target only |
| v6_control | V6 age-aware policy | Graph decode and KV prefix reuse |
| v7_control | V7 admission policy | Same target and KV mechanism |
| ablation | V7 | Skip unused intermediate projections |
| optimized | V7 | Also reuse complete matching hidden-vector sequences |

The judge calls submission.make_engine for optimized and ablation. The standalone driver supplies the additional historical controls. The duplicate path requires an already waiting exact match and a complete recording. It runs the target output head for each destination token. See RESEARCH.md for scope and the outstanding organizer interpretation.

Each production forward contains one request. The engine queues overflow, admits up to eight requests and emits each Python integer immediately. It decodes through EOS. The last prompt chunk provides the first token. All future decode calls use the previous committed token. No request labels or future inputs enter scheduling.

The adapter compares actual token IDs from position zero. It copies complete 128-token blocks into independent per-layer storage and recomputes at least the last chunk. Each engine starts empty. Prefix reuse never changes the checkpoint, attention mask policy or numerical precision. The CUDA graph records fixed-shape work. Dynamic attention and cache updates remain outside capture.

## Checks and evidence

Offline checks use Python 3.10+ and the standard library. Run from the project root.

```sh
python -B -m unittest -q
python -B sensitivity_v8.py
python -B screen_v8.py
```

- The first command runs 41 tests. The notebook runs 37, omitting four historical V4 tests that import the V3 timing archive. The scheduling simulations use synthetic token prefixes and service costs. Their outputs are included as text files.
- preflight.py checks 179 full-vector comparisons on the pinned target. It also measures the cost of copying versus recomputing five prefix sizes and compares graph and eager decode after timing.
- practice.py writes three trials per required variant per workload, plus twelve V6 and V7 control trials. Warmup uses separate engines. Factory time is recorded separately. Peak allocation resets before every timed replay.
- audit_results.py checks 9,120 local output positions, arrivals, commit times, nearest-rank p95, three-trial medians, guard calculations, graph counts and cache accounting. compare.py checks all nine metrics against V6, V7 and historical limits. The notebook embeds only the historical fields these checks need.
- results/practice_v1.json through results/practice_v8.json are archived originals. Older notebooks and experiment scripts preserve their version-specific behavior. The organizer independently measures eight hidden traces. Public measurements cannot establish an official score.

## Credits and release

IICPC supplied the adapter contract, fixtures, installation scripts and input preparation. Verify redistribution permission before public release. The target is [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) at revision 8faed761d45a263340a0528343f099c05c9a4323. The project uses [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE). No weights or extra dependencies are bundled. OpenAI ChatGPT assisted with code, experiments, analysis, research and documentation. The participant must understand the implementation and personally write the required report. Keep the repository private until the visibility question is resolved.
