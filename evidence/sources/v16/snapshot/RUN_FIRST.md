# TwoClock V15 | Run card
Private research · 18 December 2026 · No V15 GPU measurements yet

Start with TwoClock_V15_All_T4.ipynb in a fresh hosted Colab T4. Choose Run all. The notebooks embed source, tests and workload generators, so no participant ZIP or previous notebook is needed. Setup replaces pinned packages and uninstalls TorchAudio in the disposable runtime. Keep runtime files private. Use the final execution cell again to change studies without reinstalling. The A, B and C files are standalone alternatives for one candidate at a time. Avoid pooling them blindly with the joint experiment.

## Run sequence

| Order | Study | Default inputs | Timed replays with ABC | Purpose |
|---|---|---|---:|---|
|1|primary|Public Burst and Pressure, 3 repeats|54|Verify exact outputs, eligibility and nine rows against frozen versions and archive|
|2|pilot|215001, 4 traces, 4 repeats|112|Check that mixed-service interventions actually fire|
|3|fresh|247101, 8 traces, 4 repeats|224|Independent mixed, sparse, shared-prefix and uniform delayed-budget tests|
|4|seed|110001, 8 traces, 4 repeats|224|Repeat Random Burst, Random Pressure, unequal budgets and five duplicate rates|
|5|challenge|130013 order seed, 13 fixed stress traces, 4 repeats|416|Test for delayed-gap regressions versus V13 and V14|
|6|primary|New runtime, change ORDER_SEED to 130014|54|Check whether any advantage survives another session|

Mass notebook opens at fresh. Select mass for studies 3–5 in sequence, 864 timed replays plus warmups and isolated references. Run separately to reduce disconnect risk. This can take hours. Choose two repeats for screening only. Slice any research study into smaller sessions with START inclusive and STOP exclusive. For challenge use 0–4, 4–8, 8–13. Reset both to zero for a full run. Keep the same seed when slicing. Local files disappear after Colab disconnects. Each study downloads one ZIP on completion, so save it before resetting. The runtime writes each trial and finalizes each trace. If interrupted, download partial files while connected, then rerun the interrupted trace and remaining indices. Incomplete studies are excluded by the collector. There is no automatic durable resume.

## How to decide

Check manifest.json finished, then exactness and guard columns in medians.csv. Inspect nine_metrics.csv for all four Burst and five Pressure rows. A record must strictly beat the prior archive and the live V12/V13/V14 value. Ties are visible. The archive includes old ablations and the V14 session, so it is intentionally stringent. The table is an internal gate. Official scoring uses separate hidden trials. Keep V12 as the development reference and preserve V14. No automatic promotion.

Use paired.csv to see change against each control and how many same-index repeats improved. Percent changes below zero favor the candidate. For the local formula, Burst uses p95 first token, Pressure uses the worst gap across four steady streams. Both require exact output and makespan within 125% of FIFO. Pressure also requires p95 first token within 125%. Other gaps, peak GPU allocation and host staging are diagnostic. Preserve misses and individual trials.

- A adds early protection before mixed-budget prefill, with a 145 ms soft budget, at most three holds per replay and a cooldown. Compare A to V14.
- B estimates pressure before admitting more requests. It can temporarily reduce capacity to six, with at most two constrained decisions for a waiting head and four across a replay. Compare B to V14.
- ABfixed enables both A and B with fixed costs. Compare against each separately to detect interactions.
- C adds online host timing estimates and a bounded residual reserve to ABfixed. Compare C to ABfixed for the additional effect. Silent GPU work can finish after the host returns.
- GPU is the V14 GPU-only control. V13 is included for primary and challenge. The V14 late limiter and existing full-layer FP16 transfers remain in A/B/C. Partial-layer movement is deferred to isolate scheduling effects. No test uses future arrivals or passes steady labels to the engine.

Select combine_results in the last cell to merge downloaded research ZIPs. Alternatively run python collect15.py input_folder new_output_folder. Keep filenames starting V15_. The collector checks token equality against the saved reference, skips incomplete studies and de-duplicates byte-identical ZIPs. It counts repeated trace sessions separately. Use unique workloads as the unit for generalization. No comparative claim should rely on a single session.

## What to investigate

1. Do actual early_holds coincide with better steady gaps without slower first tokens? Inspect worst_stream and after_token in trials.csv.
2. Does B reduce delayed gaps on sparse arrivals? Check maximum per-trace TTFT regression, including eligibility against FIFO.
3. Does C improve over ABfixed on independent seeds? If no interventions fire, treat small changes as timing variation.
4. Does Random Burst again lose all four pairs versus V12? Do duplicate rates change the outcome? Repeat with new seeds before attributing causes.
5. Did V14's late benefit persist? The earlier challenge had 403 gaps above 185 ms on V13 and 25 on V14. Challenge traces vary the number of steady requests and cannot estimate the private score. Use fresh as the more representative study.
6. Repeat on new seeds with no parameter changes. Report failures, not just the strongest median. The research runs do not produce the organizer's final submission layout or a participant-authored report. Confirm staging eligibility before selecting a submission.

## CPU evidence

The final held-out simulation covers 200 Pressure and 50 Burst cases with four arms, 399,100 integer-oracle positions. Steady improvements/ties/regressions against V14 were A 78/46/76, B 18/173/9 and C 81/46/73. TTFT worst regressions across the 250 cases were 23.09%, 9.92% and 29.68%. All median paired steady changes were zero. Public-shaped CPU spot checks tied. These are hypotheses requiring T4 validation. B has lower modeled downside and often does nothing. C is experimental.

See exploratory.txt for the rejected first screen, screen15.txt for development and holdout15.txt for independent seeds. The earlier V14 notes and original research receipts are in context. The original submission.py here is frozen V14. Each v15X.py implements its own make_engine. Do not submit the entire bundle. No commits or uploads to GitHub were made.
