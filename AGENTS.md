# TwoClock | Codex handoff and repository instructions

Use this file at the Git repository root, beside README.md. If the repository already has an AGENTS.md, preserve its instructions and merge the relevant sections. Apply these instructions to the entire project.

## Final selection · 24 December 2026

V17 is the owner-selected final implementation of Drafts on Two Clocks for IICPC Winter AI Hackathon 2026. Start with docs/checkpoints/v17/status.md, then docs/history.md and evidence/README.md. Preserve the root submission.py and results/practice.json byte-for-byte against the measured V17 ZIP. Keep results/ lowercase. Preserve every historical receipt, repeat, notebook and lab. V6 is a rollback under research/v06/. Keep Studies 01-09 on the research branch.

## 1. Start here

Serve Qwen2.5-1.5B with exact greedy output while reducing first-token delay and ongoing stream gaps. The participant works individually and must understand every submitted line.

On opening a new workspace:

1. Run the read-only checks below. Verify the intended owner, repository, branch, visibility and existing work. Do not paste credentials or URLs containing credentials into chat.
2. If the checkout already contains files, compare them with the incoming snapshot. Keep unrelated files and user edits. Do not flatten a second project directory over the first.
3. For an empty checkout, copy the contents of the supplied source bundle directly to the repository root, including .gitignore. Preserve the checkout’s .git directory. Do not initialize a nested repository. If only this document is available, request the V17 bundle and archived results before claiming a working implementation.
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

- submission.py is the self-contained measured V17 adapter. The internal V14 policy name denotes inherited configuration. Preserve its measured bytes.
- results/practice.json contains the three required modes from results/v17/public/TwoClock_V17_primary_170001_eowu4xc.zip. The ZIP preserves V12, V14 and V16 controls too.
- benchmark/ contains organizer setup, fixtures, checks, replay, isolated launcher and audit. Keep requirements.txt at the root. Never install Colab dependencies in the offline workspace.
- Use python -m benchmark.practice on a pinned T4. It checks the V17 lab and root adapter, runs in a fresh reruns/ directory and audits the new receipt before replacing results/practice.json. Use a disposable checkout and keep the byte-identical original in the judged commit. Preserve complete and partial runs separately. Never run the standalone driver directly over the archive.
- Notebooks/v17/ and labs/v17/ contain standalone snapshots. Editing the root cannot update them. A changed engine requires new evidence and owner review before promotion.
- Active tests live in tests/, historical sources in tests/archive/, projections in evidence/simulations/ and utilities in research/. Keep README.md, docs/checkpoints/v17/status.md and this handoff current. Preserve historical measurements.
- report.pdf must be participant-authored. Never create a placeholder or ghostwrite the analysis.

## 4. Contract and controls

The judge supplies context.target, device, eos_id and max_active. Use fresh factory state for every trial. Admit at most eight requests. Accept arrivals once, queue overflow and continue on empty arrivals. Emit Python integers immediately inside step, including EOS through the full budget. Use the lowest ID on ties. The cap is eight commits per request per step. Never inspect hidden labels, future arrivals, workload identity, historical outputs or oracle data from the adapter. No cross-trial prompt cache or outbound inference. Test 1–768 input tokens and 1–64 generated tokens, repeated prefixes and irregular arrivals.

Use make_engine for every trial. Both optimized and ablation use V17 graph execution and GPU-resident KV. Only optimized enables expanded late recovery. Keep the FIFO practice baseline separate. Never carry prompt state across trials.

Organizer clarification of 21 December 2026 sets separate untimed limits of 300 s for setup, 120 s for initialization and 90 s for warmup. Only T4 capacity limits GPU memory. Private traces use fresh workers with repetition resets. Baseline and candidate run sequentially. Reference generation uses pinned FP16. T4 repeat d60v8sto passed the canary and local phase checks. Preserve this repeat separately. Recheck from the clean judged checkout before release.

## 5. Result intake and validation

Run python -B -m unittest -q, python -B -m research.verify_evidence and python -B -m benchmark.compare. For historical regression checks also run python -B -m benchmark.compare results/v06/practice_v6.json, python -B -m research.replay_v6, python -B -m research.sensitivity_v6 and python -B -m research.stress_v6. Keep the V6 regression warning visible.

Check all 18 judge-facing records and the 36-trial panel. Use nearest-rank p95 within each trial and the median of three. Require exactness and the 125% makespan guards and Pressure TTFT guard. Review delayed gaps and peak allocated memory. Local V1 agreement does not establish official oracle correctness. Keep historical and synthetic results distinct. Never invent a measurement.

## 6. Release criteria

- The README must contain setup, one reproduction command, design entry points, variant definitions, results provenance, limitations, third-party credits and AI assistance disclosure. Keep future work distinct from completed measurements.
- The participant must write and type the technical narrative and interpretation. Codex may check calculations and file placement. The report must cover hypothesis, design, measurements, analysis of a real change and limitation, contributions and AI assistance. Link raw JSON and include exact fractions, latency metrics, makespan and peak memory.
- Verify a clean checkout on the pinned runtime. Confirm required paths README.md, submission.py, requirements.txt, report.pdf and results/practice.json. Do not create empty placeholders for missing evidence.
- Registration is individual. General rules require privacy through the deadline, while the track brief requests a public repository before it. GitHub reported public visibility on 24 December. Recheck before release, clarify the conflict with organizers and require explicit owner approval for any visibility change. Submission window in the supplied rules is 23 December 2026 at 00:00 through 29 December 2026 at 23:59 IST. Check organizer updates before release.
- After the approved final push, verify the remote SHA and give the participant the repository URL and full commit SHA. Do not submit externally on their behalf without authorization.
