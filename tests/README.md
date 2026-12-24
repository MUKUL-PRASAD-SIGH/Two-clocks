# Test coverage

Run `python -B -m unittest -q` from the repository root. The suite uses CPU stand-ins and a fake clock. Run the separate [archive checks](../evidence/README.md) before comparing stored results.

| Module | Coverage |
|---|---|
| [Engine](test_engine.py) | Admission, greedy token emission and request budgets |
| [Practice](test_practice.py) | Workload conversion, replay and metrics |
| [V4](test_v4.py) · [Graph segments](test_segments.py) | Scheduling equivalence, graph operations and causal ordering |
| [V5](test_v5.py) · [V6](test_v6.py) | Decode turn transfers, age-aware scheduling and exact reuse |
| [Driver](test_driver_v6.py) | Temporary result writing, validation and detection of altered receipts |

[Archive](archive/) preserves historical test files by version. Some require their original lab, matching adapter or notebook. They are excluded from normal discovery. Earlier [test logs](../evidence/test-logs/) describe the environment in which those runs were collected.

[V17 packaging tests](test_v17.py) check receipt corruption, launch isolation and run all 16 lab tests in a temporary directory. Engine, practice and V4–V6 regression tests import the preserved V6 modules. The oracle and graph segment tests use root V17.

To run the lab alone, extract the [source package](../labs/v17/TwoClock_V17_Lab.zip) into an empty directory. Run the same unittest command inside that directory to execute its 16 CPU tests.
