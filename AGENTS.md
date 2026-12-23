# TwoClock | Codex handoff and repository instructions

Use this file at the Git repository root, beside README.md. If the repository already has an AGENTS.md, preserve its instructions and merge the relevant sections. Apply these instructions to the entire project.

## Archive layout · 19 December 2026

The root adapter remains V6. Read docs/checkpoints/v06/status.md first, then docs/history.md and evidence/README.md. Later measurements extend through V17 and live separately in results/. Reproduce V17 using its standalone notebook or labs/v17/TwoClock_V17_Lab.zip in an isolated directory. Never replace the root adapter as part of archive maintenance. Keep all versioned receipts and independent repeats unchanged.

Run python -B -m research.verify_evidence and python -B -m benchmark.compare results/v06/practice_v6.json alongside the CPU checks below. The 23 December submission preparation uses a byte-identical copy of results/v06/practice_v6.json at results/practice.json. The ignore rule protects untracked runs. Include the reviewed copy explicitly in the judged commit. Once tracked, reruns modify that path. Keep Studies 01-09 on the research branch. Keep results/ lowercase for the track contract. Active tests are in tests/, historical tests in tests/archive/, simulations in evidence/simulations/, and older utilities in research/. Historical checkpoint documents are in docs/checkpoints/. GitHub reported public visibility during the layout review. Recheck before release and require explicit owner approval for any visibility change.

## 1. Start here

Build and maintain the private IICPC Winter AI Hackathon 2026 project **Drafts on Two Clocks**. The task is to serve Qwen2.5-1.5B with exact greedy output while reducing first-token delay for arrivals and token gaps for ongoing streams. The participant is working individually and must understand every submitted line.

**V6 measured candidate, 17 December 2026.** Read docs/checkpoints/v06/status.md first. The hosted T4 run completed: the local audit passed, all 7,296 emitted token positions matched archived local V1, and all public practice guards passed. Pressure steady-gap p95 regressed to 163.78 ms from archived V5's 159.18 ms, so retain V5 and V4 as rollback options. This is not an official hidden-suite score. Never invent a measured result.

On opening a new workspace:

1. Run the read-only checks below. Verify the intended owner, repository, branch, visibility and existing work. Do not paste credentials or URLs containing credentials into chat.
2. If the checkout already contains files, compare them with the incoming snapshot. Keep unrelated files and user edits. Do not flatten a second project directory over the first.
3. For an empty checkout, copy the contents of the supplied source bundle directly to the repository root, including .gitignore. Preserve the checkout’s .git directory. Do not initialize a nested repository. If only this document is available, request the V6 bundle and archived results before claiming a working implementation.
4. Run the CPU checks below, review changes and stop at the approval gate. No automatic commits or pushes.

```sh
git status --short --branch
git branch --show-current
git remote
git log -3 --oneline
```

An empty repository has no commit log yet. Earlier local snapshots d460931 (V1) and ee2869d (V2) belong to the previous workspace. The source bundle contains files only. Do not assume these commits exist in the new repository.

## 2. Mandatory review before each commit and push

The owner requires a fresh approval for every commit and a separate approval for every push. This is an instruction to Codex, not a PIN or an enforced GitHub security control. Never ask for a password, PIN, token, or recovery code. Do not bypass approval through another tool, API, hook, or background job.

Before a commit, present this checklist in chat and wait:

- [ ] Confirm repository, private visibility, current branch and base commit or empty branch.
- [ ] List every added, modified, renamed and deleted path, including untracked files intended for this commit.
- [ ] Explain the change, risks, and any effects on inference or timings.
- [ ] Show test results, skipped checks and unresolved failures.
- [ ] Review the exact diff, including notebook cells, embedded archives and output files, for secrets, personal data, weights and unrelated content.
- [ ] Show the proposed commit message and ask for **APPROVE COMMIT**.

Stage only the reviewed paths. Recheck the staged diff before committing. A change in scope or file contents cancels the approval. One approval covers one commit. Do not amend or rewrite history without separate authorization.

Before pushing, show the destination owner/repository, branch, exact commit SHA(s), remote status and visibility. Wait for **APPROVE PUSH** for that specific push. Never force-push. Do not merge, delete branches, change visibility, publish a release or change permissions without separate explicit approval. If the remote has diverged, stop and explain.

## 3. Current file placement and next steps

The V6 source is merged into this repository's existing layout. Keep the standalone V6 notebook in Notebooks/v06/ and its audited raw run in results/v06/practice_v6.json. The notebook contains its own source snapshot; do not edit the V1–V5 notebooks to represent V6.

| File or directory | Role |
| --- | --- |
| submission.py | Judge factory, scheduler, graph segments and eager control. Self-contained apart from the provided stack. |
| benchmark/practice.py | Public inputs, 24 timed replays, raw callbacks, controlled trial order and postrun diagnostic. |
| benchmark/preflight.py | Untimed exact-logit checks and decode diagnostic on the assigned T4. |
| benchmark/ and root requirements.txt | Organizer installation, dependencies, and tokenizer code. Empty root file indicates no extra dependencies. |
| benchmark/fixtures/public-oracle.json, benchmark/check_oracle.py | Official PS1 Qwen canary. Run separately on the pinned T4. Never expose reference tokens to the adapter. |
| benchmark/fixtures/public-workloads.json, benchmark/fixtures/adapter-canary.json, benchmark/check_adapter.py | Unmodified fixtures and synthetic CUDA adapter check. |
| tests/test_engine.py, test_practice.py, test_v4.py, test_segments.py, test_v5.py, test_v6.py, test_driver_v6.py | CPU coverage. No claim of CUDA verification. |
| results/v01/practice_v1.json through results/v06/practice_v6.json | Versioned raw data. Never overwrite archived V1–V6 results. |
| results/practice.json | Working output generated by python -m benchmark.practice. Preserve archived V1 at results/v01/practice_v1.json and keep original V5 and V6 measurements unchanged. |
| benchmark/audit_results.py and benchmark/compare.py | Validate the latest V6 run and paired controls. research/compare_v3.py is historical. |
| research/replay_v6.py, research/sensitivity_v6.py, research/stress_v6.py and matching text files | Offline projection and assumptions. Earlier scheduling simulations are historical only. |
| README.md, docs/checkpoints/v06/research.md, docs/checkpoints/v06/status.md | Current runbook, evidence and checkpoint. Update all three and this handoff on material changes. |
| report.pdf | Participant-authored 3–5 page final report. Never create a placeholder or ghostwrite the participant's analysis. |

## 4. Contract and controls

The judge supplies context.target, device, eos_id and max_active. Use fresh factory state for every trial. Admit at most eight requests. Accept arrivals once, queue overflow and continue on empty arrivals. Emit Python integers immediately inside step, including EOS through the full budget. Use the lowest ID on ties. The cap is eight commits per request per step, and this candidate uses at most six. Never inspect hidden labels, future arrivals, workload identity, historical outputs or oracle data from the adapter. No cross-trial prompt cache or outbound inference. Test 1–768 input tokens and 1–64 generated tokens, repeated prefixes and irregular arrivals.

The judge factory exposes optimized and ablation. Both use single-request graph decode and V6 scheduling. Only optimized may copy aligned prefix KV. Never copy generated state or the final destination prompt chunk. The reserved pool holds at most 512 positions for already arrived requests. Each replay owns a new engine and caches. Use the factory for production, as bare Engine labels support historical simulations.

Practice retains FIFO baseline and adds a separate V5 control with both V6 changes disabled. The three required modes occupy workloads, with the extra comparator under v5_control. Validate the original 18 records plus six controls. The postrun microbenchmarks are separate from measured replay. The notebook contains a checksummed source snapshot. Editing the root adapter alone cannot change the notebook.

## 5. Result intake and validation

1. Follow README.md. Offline checks are python -B -m unittest -q, python -B -m research.replay_v6, python -B -m research.sensitivity_v6 and python -B -m research.stress_v6. The full suite has 33 tests and the notebook has 26. Do not install Colab packages in the offline workspace.
2. The current V6 artifact at results/v06/practice_v6.json passed audit_results.py and compare.py. Preserve its bytes and keep the original V5 file. For any future run, save the download separately and validate it in a temporary copy of the matching project before replacing the working results/practice.json.
3. The current artifact checks all 7,296 output positions against local V1, scheduled arrivals, Pressure trigger, memory peaks, cache accounting, graph decode counts, setup time and control flags. A local match is not an independent oracle. Inspect the first differing request and index if a future validation fails.
4. Compute nearest-rank p95 inside each run and the median of three runs. Require exactness and check the 125% makespan guards and Pressure TTFT guard. Compare V6 to the paired V5, the archived V5, and the scheduling-only ablation. Review every flag including delayed gaps and peak allocated MiB. Keep internal stretch goals separate from eligibility.
5. docs/checkpoints/v06/status.md, README.md, docs/checkpoints/v06/research.md and this handoff record the actual V6 measurements. Keep the historical V5 checkpoint unchanged. Keep the last measured alternative until regressions are understood.

## 6. Release criteria

- The README must contain setup, one reproduction command, design entry points, variant definitions, results provenance, limitations, third-party credits and AI assistance disclosure. Keep future work distinct from completed measurements.
- The participant must write and type the technical narrative and interpretation. Codex may check calculations and file placement. The report must cover hypothesis, design, measurements, analysis of a real change and limitation, contributions and AI assistance. Link raw JSON and include exact fractions, latency metrics, makespan and peak memory.
- Verify a clean checkout on the pinned runtime. Confirm required paths README.md, submission.py, requirements.txt, report.pdf and results/practice.json. Do not create empty placeholders for missing evidence.
- Registration is individual. General rules require privacy through the deadline, while the track brief requests a public repository before it. Keep private pending organizer clarification and explicit owner approval. Submission window in the supplied rules is 23 December 2026 at 00:00 through 29 December 2026 at 23:59 IST. Check organizer updates before release.
- After the approved final push, verify the remote SHA and give the participant the repository URL and full commit SHA. Do not submit externally on their behalf without authorization.
