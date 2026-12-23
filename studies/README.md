# After V17 · Scheduling studies

[Inventory and SHA-256 hashes](inventory.csv) · [All recorded medians](medians.csv) · [V17 context](../docs/history.md)

The V17 public Burst run recorded zero phase checks. These studies vary the conditions under which recovery or prefill decisions can matter. Study numbers refer to research questions and are independent of adapter versions.

| Study | Question | Included material | Trace/arm rows |
|---|---|---|---:|
| [01](01/) | When does late recovery help? | Prefix pilot and notebook | 14 |
| [02](02/) | Can additional KV reuse increase waiting time? | Three CPU downloads, pilot, confirmation and discovery notebook | 30 |
| [03](03/) | Does request order activate recovery? | Four traces with five arms each | 20 |
| [04](04/) | Can shorter decode turns protect streams? | Ten scheduling arms | 30 |
| [05](05/) | When should prefill resume after a first token? | E/F validation and selective prefill study | 72 |
| [06](06/) | Can admission recover without losing continuity? | G validation, expanded controls and audit notebook | 90 |
| [07](07/) | How should spare decode time be spent? | Source lab, primary and both mass downloads | 240 |
| [08](08/) | Which change in F protects streams? | Primary and mass panels with paired 127/128 inputs | 144 |
| [09](09/) | Can selective prefill preserve single rotation? | Primary and mass panels with sham and no-fork controls | 176 |

## Read a comparison

Filter the combined CSV by `bundle` and `trace` before comparing arms. Each row preserves a source median. Empty fields represent columns missing from that source. In the Study 08 mass bundle, `gpu/summary.csv` records a mean delayed maximum gap interaction of −23.10 ms for F across six pairs. The primary panel reports −24.07 ms across three pairs. These are paired interaction estimates on synthetic inputs. Keep them separate from public steady-stream p95.

All 816 rows across 16 GPU bundles record `exact=True` and `guard=True`. The 14 notebooks, three CPU bundles and one source lab contribute no extra median rows. Original run logs, audits where available, and code remain inside the ZIPs.

## Check the archive offline

Run `python -B studies/verify.py` from the repository root. It checks notebook structure, ZIP integrity, file hashes and the combined CSV against the originals without executing notebook cells or bundled code. It does not recompute GPU measurements or independently establish correctness. Use an isolated runtime for any rerun and keep the original downloads unchanged.
