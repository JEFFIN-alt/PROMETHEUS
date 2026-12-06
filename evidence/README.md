# PROMETHEUS Public Experimental Evidence

Sanitized public evidence from single-GPU Tesla T4 (`kaggle-t4`) executions. Official Fashion-MNIST test data remained unopened (`official_test_used: false`) in the retained runs. Failure counts describe the retained campaigns.

## Contents

- [experiment_a_replication.json](experiment_a_replication.json): 51-run Experiment A calibration replication (`5a4551de7a98bd4d99503fdb6b25d07db047acd8`), 195 committed epoch checkpoints, `accepted_proxy = ["quarter", 1]`, `speedup = 3.3234x`, 0 failures.
- [experiment_b0.json](experiment_b0.json): 36-evaluation Experiment B0 accuracy calibration gate (`5cdc32272a2cf0c9b1f87546c0d4f8358a533f77`), `decision = ACCEPT`, proxy/reference rank correlations `[0.9333, 0.9000, 0.8833, 0.9167]`, reference stability `0.9333`, `speedup = 2.7939x`, 0 failures.
- [experiment_b1.json](experiment_b1.json): 72-evaluation Experiment B1 three-block paired pilot (`f71f9570fe25e46fe92031da9247ca0f12ed9a83`), 9 rotated arms, full per-evaluation records and proposal traces, `19.4372` cumulative arm-minutes, 0 failures.
- [checksums.json](checksums.json) records SHA-256 checksums for the three public datasets and the byte-verified B0 and B1 tarballs. Experiment A replication was checked against the retained extracted evidence. Its recorded archive SHA-256 is `e497fc8311a9306a1ba997b22d82c6d6a6646bd9d31bb023afd0b5565dd1e1b6`. The original compressed bytes were unavailable for independent hashing.

## Scientific Interpretation and Limitations

- **Pilot findings vs. established conclusions:** Experiment B1 (`N = 3` paired seed blocks over 9 Fashion-MNIST architectures) is a bounded pilot execution, **not** a statistically powered proof of strategy superiority or scientific novelty.
- **Per-block heterogeneity:** Mean confirmation accuracies were Random `85.2944%`, TPE `88.0889%`, Evolution `86.3778%`, but Block 1 favored Evolution (`88.95%` vs TPE `88.15%`, Random `81.25%`) and Block 2 tied TPE and Random (`87.47%`).
- **TPE fallback behavior:** Across 15 TPE proposals, 6 were startup trials, 1 was an accepted adaptive sample, and 8 fell back to seeded uniform sampling after `max_draws = 16` duplicate collisions on the small 9-candidate space.
- **No retrospective preregistration claim:** Parameters for B0 and B1 were calibrated sequentially following A and B0; a formal preregistered comparison requires a larger search space and more independent blocks.

## CPU-Only Regeneration

```bash
python -B -m scripts.reproduce_evidence
```
