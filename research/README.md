# Offline experiments

The original [V6 adapter](v06/submission.py) and driver now live together. Use `python -B -m benchmark.compare results/v06/practice_v6.json` for the historical audit.

Run modules from the repository root with Python 3.10 or newer. The scheduling studies use modeled costs. The only recorded GPU measurements live in the [run archive](../results/).

| Command | Purpose |
|---|---|
| `python -B -m research.compare_v3` | Compare V3 with the paired and historical V2 controls |
| `python -B -m research.sensitivity_v4` | Reconstruct earlier callback timing and vary service costs |
| `python -B -m research.experiment` | Analyze scheduling with archived V4 timings |
| `python -B -m research.replay_v6` | Estimate changes using the archived V5 traces |
| `python -B -m research.sensitivity_v6` | Vary assumed prefill and decode costs |
| `python -B -m research.stress_v6` | Run 10,000 paired synthetic scheduling checks |
| `python -B -m research.verify_evidence` | Verify the archive and V17 panel |
| `python -B -m research.plot_public` | Regenerate the README chart from the V17 run |

See the [saved outputs](../evidence/simulations/) and [V6 engineering notes](../docs/checkpoints/v06/research.md) for assumptions.
