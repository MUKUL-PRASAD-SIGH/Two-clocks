# Evidence guide

Start with the [session index](../docs/history.md). The original [inventory](tables/inventory.csv) describes the incoming study. The [migration manifest](paths.csv) maps 432 incoming paths to 384 distinct files by SHA-256. It covers the migrated artifacts and shared source files, excluding generated Python caches and the redundant outer transport ZIP. All 331 entries of that ZIP matched the extracted tree before consolidation.

## Trace a claim

1. Find the original filename in [medians](tables/medians.csv) or [individual replays](tables/replays.csv). The tables preserve their historical names and coverage.
2. Look up that filename under `original` in [paths.csv](paths.csv). For a path from the inventory, prepend `TwoClock_Evidence/sources/`. The `canonical` column is relative to the repository root. Several paths can share a hash. The original `practice.json` maps to [V1](../results/v01/practice_v1.json).
3. Open the JSON or ZIP in [Results](../results/). Compare trial rows with the same session's control. The historical tables omit the [V14 repeat](../results/v14/practice_v14_repeat.json) and [V16 fresh download](../results/v16/synthetic/V16_fresh_full_416001_0_0_4cd0984.zip). Keep the latter separate from the [partial V16 table](tables/partial16.csv). Seven traces have summaries.
4. Run `python -B -m research.verify_evidence` from the repository root. The checker reads archives without executing bundled code. It verifies stored V17 trial fractions and guards and recomputes summary medians from reported trial metrics. It does not rerun the model or independently validate the organizer oracle.

## Boundaries

- [Source excerpts](sources/) use numbered version folders, with incoming labels retained in the manifest. These are partial historical snapshots. Use the manifest to locate shared content. Historical agent instructions have the suffix `.md.txt` to keep them inert. Old links and commands describe the original layout.
- [Archived test sources](../tests/archive/) belong to their original implementations. [Test logs](test-logs/) record earlier runs. The root suite discovers only current tests.
- [Simulations](simulations/) contain offline projections. [Notes](notes/) include the original plan, challenge text and runtime log. A proposal or simulated estimate is separate from a timed replay.
- [Labs](../labs/) and run ZIPs remain intact, including any repeated source files needed for standalone reproduction. The V15 seed download had two byte-identical names. Both V15 A primary runs and the V10C, V11, V12 and V14 JSON repeats have distinct bytes.
- Keep new runs separate and preserve the matching source, environment and any failure log. The manifest pins the migration baseline, including the V6 adapter, the shared segment test, the organizer fixtures and the dependency lists. The V6 adapter now lives at research/v06/submission.py. Both original manifest entries retain their hashes. The checker also compares the root V17 adapter and judge JSON with the run ZIP. Before changing shared files, preserve their original bytes in the archive and update their canonical paths.
