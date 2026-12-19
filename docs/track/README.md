# IICPC Winter AI Hackathon 2026

**Algorithmic Inference & LLM Theory** · **Drafts on Two Clocks** · Individual project by Mukul Prasad

Read the [problem statement](problem-statement.md) first, then the [evaluation rules](evaluation.md). The original PDFs are available for [the brief](problem-statement.pdf) and [scoring](evaluation.pdf).

## Why this problem

A user who submits a long document wants an answer to start quickly. Someone already reading a streamed answer wants it to keep moving. On a shared GPU, processing more of the document can pause the stream. This problem makes both costs observable at the token boundary while holding answer quality fixed through exact greedy decoding.

The single-T4 constraint makes the experiment useful for teams with a fixed serving budget. It allows a direct test of whether changing the order of work, reducing repeated computation or moving cached state improves responsiveness without adding hardware. Potential applications include shared coding assistants, document question answering and multi-user chat. Production traffic, network delay and user satisfaction need separate evaluation.

## Targets and acceptance criteria

| Criterion | Points | Target |
|---|---:|---|
| Greedy equivalence | 30 | Match every target token in every replay, including the remaining budget after EOS. Resolve ties with the lowest token ID. |
| Burst | 20 | Minimize p95 time from scheduled release to first commit. Keep median makespan at or below 125% of FIFO. |
| Pressure | 20 | Minimize p95 across the four steady streams' maximum token gaps. Keep median makespan and median p95 first-token time at or below 125% of FIFO. |
| Reproducible evidence | 20 | Supply code, raw trial records, a controlled ablation and a participant-written report explaining measured changes and limitations. |
| Live check | 10 | Reproduce the mini-trace, inspect timestamps and explain a scheduling decision in code. |

The project target is 100 available points. The latency formula reaches its ceiling when the candidate's primary metric is at most half the corresponding FIFO median. This is a stretch target for each eligible trace. The private judge averages four traces per family. Public practice cannot establish an official score.

## Operating envelope

- Run the pinned Qwen2.5-1.5B base model in FP16 on one T4. Use a fresh engine for every trial.
- Handle prompts of 1–768 tokens, output budgets of 1–64 tokens, up to eight active requests and a queue for overflow. Accept irregular arrivals and repeated prefixes.
- Commit host-ready integer tokens immediately, with at most eight per request per step. Use only arrived requests and current engine state.
- Run each workload and arm three times. Compute nearest-rank p95 inside each replay, then take the median across replays. Keep delayed-stream gaps, peak allocated memory and total completion time visible even when a primary target is met.
