# TwoClock V11

**Replication complete.** Read V11_STATUS.md and repeat.txt first. Preserve both receipts. V8 retains priority. Run the separate research study next. First-run notes follow.

Private release candidate for IICPC Drafts on Two Clocks, 18 December 2026. The first V11 run passed all local accuracy and timing checks but missed two archived makespan limits and regressed on five medians against live V10-C. Read [V11_STATUS.md](V11_STATUS.md), [V11_AUDIT.txt](V11_AUDIT.txt) and [the measured record](RESEARCH.md). V8 remains the measured incumbent under the project’s strict rule. No hidden score is available.

## Audit the included result offline

The measured receipt is in [results/practice.json](results/practice.json). The original notebook and adapter are unchanged. Run `python -B evidence.py` to reproduce the audit and `python -B inspect_v11.py` to extract the longest gaps and their intervening callbacks. Start fresh hardware runs in separate copies to preserve the evidence. A repeat cannot reverse the original hold under the all-runs rule.

## Run in Google Colab

Upload [TwoClock_V11_T4.ipynb](notebooks/TwoClock_V11_T4.ipynb) to a fresh hosted T4 runtime and choose **Run all**. Leave the independent research sweep off for the standard run. The notebook includes the adapter, driver, CPU tests, organizer setup and public inputs. It downloads the original result as practice_v11.json. The printed workspace also contains V11_evidence.zip with a raw result, summary CSV files, audit log, diagnostic mini-traces and the measured adapter. Keep every receipt, including failures.

## Run from a clean checkout

Use this directory as the repository root. Start in a disposable hosted Colab T4 runtime. The installer changes PyTorch and removes TorchAudio. The pinned model download needs internet. No inference calls leave the runtime. The adapter has no extra dependencies.

```sh
python -B -m unittest -q
python benchmark/setup_t4.py
python check_adapter.py
```

One command reproduces the complete public practice file, including the extra research controls.

```sh
python practice.py
```

The driver writes results/practice.json only after completing all checks and diagnostics. While running, it saves results/practice.partial. An existing complete receipt is preserved under its hash before replacement. For a notebook run, put the original download at results/practice.json without reformatting it. Keep the repeat under another name.

```sh
python -B evidence.py results/practice.json
python -B evidence.py results/practice.json results/practice_repeat.json
python -B live_check.py
python -B release_check.py results/practice_repeat.json
```

The first audit runs offline. Use the second command once a second receipt exists. It rejects duplicate timestamps. Check the printed verdict even when a command completes successfully. The live rehearsal loads the pinned model, runs two synthetic workloads and writes mini_local.json. Its inputs differ from the official live check. Judges supply their own inputs.

## Design map

| File | Inspect |
| --- | --- |
| submission.py | Standalone make_engine, Engine.step, _join, _commit, _repayable, _release, PiecewiseDecode and fork_prefix |
| practice.py | FIFO reference, clock, fourth-token trigger, warmup, three trials and counters |
| validation.py and preflight.py | Separate operation profiles, independent eager comparisons, prefix and graph tests |
| legacy_v10.py | Unchanged V10-C source used solely for the private historical controls |
| audit_results.py and compare.py | Raw timestamp reconstruction, token equality, resource accounting, eligibility and regression report |
| evidence.py | Per-trial metrics and session-level paired comparisons |
| study_v11.py and extended_cpu.py | Reproducible simulated experiments and additional contract checks |
| study_gpu.py | Independent T4 research sweep. Run with `python -B study_gpu.py --seed 110001 --repeats 4` |
| build_notebook.py | Regenerate and test with `python -B build_notebook.py --test` |
| RESEARCH.md | Design assumptions, numerical evidence, limitations, literature and archival history |

## Measurements and controls

The core arms are the exact FIFO baseline, optimized V11 and V11 with the mixed-service policy replaced by the V10-C exchange and recovery rules. All three keep the same checkpoint, shape boundaries and output budgets. The unpaired arm disables only live joining. Additional controls measure V8, V9 and V10-C in the same runtime. Their legacy generated-feature path is confined to research. The judged V11 adapter uses no hidden-vector bank or response store. Joining relies on identical already-arrived prompts with identical budgets sharing a live target calculation. Verify acceptability of this interpretation with the organizer before submission.

Each arm receives two warmup requests and fresh state per trial. Seven arms × two workloads × three trials give 42 timed records and 12,768 output positions. The audit checks the newly generated isolated reference and an archived local V1 receipt. Neither is the official oracle. Profiles run after the timed trials. Stream-event intervals overlap host measurements.

Use evidence/trials.csv for raw trial summaries and evidence/paired.csv for paired deltas. Report all three trial values and medians for every core arm. The internal hold rule includes all nine archived and live V8 limits, both V9 Pressure gap limits, both half-FIFO targets, activation checks and an additional veto for any regression against paired V10-C. A single pass requires replication. These are private targets beyond the organizer requirements. See V11_STATUS.md for the decision procedure.

## Release and attribution

The owner must write and type the 3–5 page technical PDF personally, link the raw receipt and put report.pdf in the root. Keep the repository private pending clarification of conflicting visibility instructions in the brief and [general rules](https://hackathon.iicpc.com/rules). Verify redistribution rights for fixtures and notebooks, confirm event instructions and obtain separate approvals for each commit and push. No public submission has been made.

IICPC supplied the challenge, fixtures, canary, installer and input converter. The target is [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) in FP16, using [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) 2.12.0+cu126 SDPA and [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE) 5.15.1. The installer also uses [TorchVision](https://github.com/pytorch/vision/blob/main/LICENSE) 0.27.0+cu126. No weights are bundled. OpenAI ChatGPT assisted with implementation, debugging, experiment design, analysis and documentation. Review every line and disclose assistance accurately.
