# TwoClock V9 | Exact greedy inference on one T4

17 December 2026 · Private IICPC Drafts on Two Clocks experiment

**V8 remains the measured leader. V9 is measured with five misses against the strict thresholds.** V9 changes scheduling when small output budgets compete with longer ongoing decodes and many expensive prompts. The measured V9 receipt is in results/practice_v9.json. Its steady and delayed gaps reached 139.24 and 263.59 ms. See [V9 results and limitations](V9_STATUS.md), [research log](RESEARCH.md), [V8 measurements](V8_STATUS.md) and [handoff](AGENTS.md). Keep V6 for rollback.

## Reproduce on a hosted Colab T4

Open [TwoClock_v9_T4.ipynb](notebooks/TwoClock_v9_T4.ipynb) in a fresh hosted runtime. Select **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. It embeds source and public inputs, verifies the snapshot, installs the pinned stack, downloads the model and returns practice_v9.json. Preserve the download unchanged. No ZIP upload is required. The optional final research cell defaults to off.

For a clean checkout in a disposable hosted T4 runtime, run these setup commands from the repository root. The organizer installer changes packages, including removing torchaudio. Use the pinned PyTorch 2.12.0+cu126, Transformers 5.15.1, SDPA and FP16.

```sh
python benchmark/setup_t4.py
python check_adapter.py
```

The single practice command writes results/practice.json.

```sh
python practice.py
```

Run `python compare.py` to audit the file. A printed MISS or failed audit leaves V8 in front. A successful Python process by itself only indicates that the comparison finished. For notebook intake, put an unchanged copy of practice_v9.json at results/practice.json and archive another at results/practice_v9.json. Never overwrite the V1–V9 originals. Preserve interrupted runs separately.

## Five matched arms

| Output key | Scheduling | Reuse |
| --- | --- | --- |
| baseline | Organizer-style FIFO | Eager target, independent per-request KV |
| ablation | Full V8 policy | Prompt KV and V8 feature reuse |
| optimized | V9 | Same as ablation |
| kv_control | V8 | Prompt KV only |
| safe_control | V9 | Prompt KV only |

Only optimized and ablation are judged adapter variants. Both preserve 128-token prompt boundaries, piecewise graph decode, bounded prefix copying and skipping unused output heads. The KV controls retain matching graph structure and disable feature recording and replay. In the full pair only a completed, exactly matched source can provide normalized features, and the target scores each destination token on GPU. Get an organizer ruling before using this path. If it is disallowed, disable capture and project for both judged variants, rerun practice, and change the intervention check that currently requires a Burst feature hit. The two existing diagnostic arms alone are insufficient as a replacement submission.

In submission.py start at make_engine, Engine.step, _repayable, _advance and _commit. No fixture identity, label or future work enters a decision. V9 may exchange one prompt block for up to two short decodes. It restores prompt work after contention and may advance a near-finished cache owner. See the research log for the exact rules and limits.

## Evidence and tests

- Run `python -B -m unittest -q` for 48 CPU tests. The notebook includes 44, excluding four historical V4 tests. The mock driver exercises the writer, audit and corruption checks.
- The GPU workflow schedules 179 preflight comparisons, 30 timed replays, a fresh isolated eager reference for 608 tokens and an offline audit of 9,120 positions. Factory time and follow-up diagnostics stay outside measured replays. The independent official oracle remains with the organizer.
- The candidate must pass all accuracy and timing guards, exercise the new policy and duplicate path, achieve both public latency caps and match or improve every one of nine unrounded medians against both same-session and archived V8. At least one strict improvement versus each is required. This is an internal selection rule.
- The last measured V8 T4 values were 3,316.70 ms Burst TTFT, 143.68 ms Pressure steady gap and 422.12 ms maximum delayed gap. See [archived V8](results/practice_v8.json). An earlier script or notebook reflects its own version. Use the V8 bundle to reproduce V8.
- For offline reproduction run search_v9.py, guard_v9.py, study_v9.py, scores_v9.py, duplicate_control_v9.py, dense_v9.py, boundary_v9.py and proof_v9.py in that order with Python. The study and search scripts regenerate CSV files. Development logs unrestricted_v9.txt and lightguard_v9.txt preserve earlier tests with weaker entry checks. All simulator results are synthetic.
- For additional GPU research run `python gpu_lab_v9.py --full --trials 5 --seed 400001` separately in the prepared environment. Output goes to research_gpu_v9.jsonl. Use a unique --output for each experiment. It may require substantial runtime. Restrict alternate models to compatible Qwen2 checkpoints and pin --revision. An alternate stack or accelerator is research only.

## Credits and release

IICPC supplied the adapter contract, fixtures, installation scripts and input preparation. Verify redistribution permission before public release. The target is [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) at revision 8faed761d45a263340a0528343f099c05c9a4323. The project uses [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE). No weights or extra dependencies are bundled. OpenAI ChatGPT assisted with code, experiments, analysis, research and documentation. The participant must understand the implementation and personally write the required report. Keep the repository private until the visibility question is resolved.
