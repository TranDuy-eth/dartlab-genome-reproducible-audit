# DartLab Genome — V2 Round 19–27 & Genome-Engine-Alpha Audit Addendum

This directory (`v2-round27-audit/`) contains the reproducible V2 cross-generation audit and multi-engine laboratory pipeline evaluating **`ivxxbeats/DartLab-Genome`** across:
- **Frozen Competition Baseline (`v0.1.0-preview`):** `78a6f732eda6d52d86aaa8a5120b6523e04975b1`
- **Latest `main` (Round 19–27 & `genome-engine-alpha`):** `a548f9678b13e669c885eb9cca4d0e007c498296`

> **V1 Provenance Preserved:** All original V1 submission files at the repository root remain untouched and locked under immutable git tag [`v1-initial`](https://github.com/TranDuy-eth/dartlab-genome-reproducible-audit/tree/v1-initial) (`043a04f`).

## Contents

| Track | Target Bounty | Script | Output Artifact |
|---|---|---|---|
| **Track A** | POIDH `#1617` ([Discussion #12](https://github.com/ivxxbeats/DartLab-Genome/discussions/12)) | `track_a_consensus_numerical.py` | `track_a_results.json` |
| **Track B** | POIDH `#1617` ([Discussion #12](https://github.com/ivxxbeats/DartLab-Genome/discussions/12)) | `track_b_alpha_math_audit.py` | `track_b_results.json` |
| **Track C** | POIDH `#1618` ([Discussion #8](https://github.com/ivxxbeats/DartLab-Genome/discussions/8)) | `track_c_bounty1618_pipeline.py` | `track_c_results.json` |

## Reproduction (Zero External Dependencies — Pure Python Stdlib)

```bash
git clone https://github.com/ivxxbeats/DartLab-Genome.git upstream
git -C upstream checkout a548f9678b13e669c885eb9cca4d0e007c498296
export DARTLAB_UPSTREAM="$PWD/upstream"   # PowerShell: $env:DARTLAB_UPSTREAM = "$PWD\upstream"

python3 v2-round27-audit/track_a_consensus_numerical.py
python3 v2-round27-audit/track_b_alpha_math_audit.py
python3 v2-round27-audit/track_c_bounty1618_pipeline.py
```

Verified on Windows 11 x64 across **Python 3.12.9** and **Python 3.14.3** (`seed = 20261219`, exit code `0` on all 3 scripts).
