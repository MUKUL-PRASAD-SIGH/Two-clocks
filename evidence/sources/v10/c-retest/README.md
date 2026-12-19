# TwoClock V10 | Three scheduling experiments

18 December 2026 · Private IICPC practice. Use [V10-C](notebooks/TwoClock_V10C_T4.ipynb) for V11 development. V8 retains release priority. Both C runs improved nine of nine paired V8 medians. The repeat missed the stricter V9 delayed-gap limit. See [V10_STATUS.md](V10_STATUS.md) and [V10_REPEAT_AUDIT.txt](V10_REPEAT_AUDIT.txt) for the decision and all four V10 records.

## Test A, B and C independently

| Notebook | Change from V8 | Download |
| --- | --- | --- |
| [V10A](notebooks/TwoClock_V10A_T4.ipynb) | Forecast KV growth after a prompt finishes. Accelerate a near-complete owner by at most two turns if the next release would cross the soft budget. | practice_v10a.json |
| [V10B](notebooks/TwoClock_V10B_T4.ipynb) | Bound consecutive service during contested priority rounds and recover prompt progress when contention eases. | practice_v10b.json |
| [V10C](notebooks/TwoClock_V10C_T4.ipynb) | Combine B with V9’s guarded prompt exchange, recovery and release forecast. | practice_v10c.json |

1. Open each notebook separately in Google Colab. Select one hosted T4 GPU and Run all. Each embeds its own source, checks and inputs. No ZIP upload or Drive mount is required. Use fresh sessions and save each JSON unchanged before disconnecting.
2. Open [the comparison notebook](notebooks/TwoClock_V10_Compare.ipynb) on CPU. Run all and select all three JSON downloads at once. Include any independent reruns. Each notebook can be rerun from the top in a new working directory.
3. Repeat the provisional leader in another fresh T4 session. Keep all trials. A timestamp fingerprint rejects duplicate uploads but cannot prove session independence. Leave V8 ahead if any required check fails for a contender.

## Reproduction from the source bundle

The default submission.py selects V10C. To reproduce A or B change the single CANDIDATE constant in a separate copy to V10A or V10B. The notebooks already do this. Archive any previous results/practice.json before rerunning.

For a clean checkout in a disposable hosted T4 runtime, run these setup commands from the repository root. The organizer installer changes packages, including removing torchaudio. Use the pinned PyTorch 2.12.0+cu126, Transformers 5.15.1, SDPA and FP16.

```sh
python benchmark/setup_t4.py
python check_adapter.py
```

The single practice command writes results/practice.json.

```sh
python practice.py
```

Run `python -B compare.py` for a single local run or `python -B rank_v10.py practice_v10a.json practice_v10b.json practice_v10c.json` for downloaded files in the root. Repeated runs can use additional filenames. A successful process exit only confirms completion. Read the decision and the table.

## Controls and evidence

Each run includes FIFO, ablation (V8), V9, optimized (selected V10), and safe (same V10 with generated feature reuse off). The V9 and safe diagnostic arms have separate top-level keys. All approaches keep the pinned target, immediate callbacks and exact budgets. The V8-derived full arms may use complete same-replay features and a fresh output projection. Confirm with the organizer before using that path for submission.

The audit checks 30 trials, 9,120 local positions, a fresh 608-token isolated reference, 179 preflight comparisons, timing guards and the two public half-FIFO caps. Every unrounded median must meet both paired and archived V8, with a strict win against each. Steady and delayed Pressure gaps must also meet the better of paired and archived V9. Separate checks flag an inactive intervention or six b2 commits during the first b3 gap. These IDs appear only in post-run diagnostics. A and B are isolation experiments and can miss the combined requirements by design. The 130 ms goal remains optional.

The comparison uses the median across sessions of the worse of the two primary latency ratios to each session’s FIFO, lower preferred among passing candidates. This tie-breaker is an internal choice. The official score saturates at half FIFO and uses hidden workloads. CPU simulations cannot establish a winning candidate.

Run `python -B -m unittest -q` for 49 tests and `python -B screen_v10.py` for synthetic results. This bundle includes archived V1, V8 and V9 JSON. Older experiments referenced in the research history are in their respective archived bundles.

## Credits and release

IICPC supplied the adapter contract, fixtures, installation scripts and input preparation. Verify redistribution permission before public release. The target is [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) at revision 8faed761d45a263340a0528343f099c05c9a4323. The project uses [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE). No weights or extra dependencies are bundled. OpenAI ChatGPT assisted with code, experiments, analysis, research and documentation. The participant must understand the implementation and personally write the required report. Keep the repository private until the visibility question is resolved.
