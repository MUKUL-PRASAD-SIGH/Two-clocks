# Standalone experiment packages

These source bundles preserve the original environments for the later studies. Extract each package into its own empty directory. Do not mix its modules with the repository root.

| Version | Source | Public evidence | Additional evidence |
|---|---|---|---|
| V16 | [Lab](v16/TwoClock_V16_Lab.zip) · [Notebook](../Notebooks/v16/TwoClock_V16_T4.ipynb) | [Core and full panels](../results/v16/public/) | [Partial fresh study](../results/v16/synthetic/) |
| V17 | [Lab](v17/TwoClock_V17_Lab.zip) · [Notebook](../Notebooks/v17/TwoClock_V17_T4.ipynb) | [Seed 170001](../results/v17/public/) | [Source notes](../evidence/sources/v17/snapshot/README.md) |

For V16, begin with the bundled notebook. For V17, follow the [reproduction guide](../README.md#reproduce-on-a-hosted-t4). The V17 run ZIP also contains its measured source and trial records. Run `python -B -m research.verify_evidence` from the repository root to check source identity across the root, lab and measured run.
