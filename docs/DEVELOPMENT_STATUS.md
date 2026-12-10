# Development status

## LCBench historical transfer (Reviews 069–071-G)

Frozen-tariff development replay and minimal interruption-recoverable grid execution are implemented in `prometheus/lcbench_transfer.py`, `prometheus/lcbench_scoring.py`, `prometheus/lcbench_grid.py`, and `scripts/lcbench_replay.py` under protocol `docs/LCBENCH_069.md` (`f902a8f90e49f16ce4410e6db6b2c143244b6dfb22a960ada23448526656b655`) and manifest `configs/lcbench_transfer_v1.json` (`4451623b0136b5b8e3ff09c64c949dec3490ee1b6f0c639515158e35b2d8ad5d`). `CONFIRMATORY_RELEASED` remains `False`; held-out learning curves remain unopened and confirmatory execution and endpoint scoring remain disabled.

- **Review 071-D (defects hardened):** Fixed relative-path journal directory creation before validation in `prometheus/lcbench_grid.py`, aligned strict metadata validation in `score_completed()` with `execute()`, rejected boolean values in numeric ledger accounting in `prometheus/lcbench_scoring.py`, and added defensive regression coverage in `tests/test_lcbench_grid.py` and `tests/test_lcbench_transfer.py`.
- **Review 071-E (CPU & replay qualification):** Verified the full non-CUDA CPU suite (`495` collected, `488` passed, `0` failed, `7` CUDA-marked cases deselected), `pip check`, historical evidence reproduction (`scripts/reproduce_evidence.py`), held-out isolation, and a fresh 25-run development replay (`7,498` ledger events matching Review 071-B with bitwise idempotency; sealed journals `8cc52aceb5ecb321c6e7cb00b674b898fd5e0bf89711db8037bb50ab1466537a` and `fa1d0a68b4089c84ff8f4ab03a8d2d64cd0c9da9a08652d82149c8f9ee51f2e9`).
- **Review 071-F (scientific authorization):** Verified adherence to the Review 069 protocol, statistical gates, budget accounting, negative-transfer criteria, placebo attribution, and held-out isolation, issuing a scientific `GO` verdict for separately authorized 1,250-run confirmatory execution.
- **Review 071-G (publication baseline preparation):** Published exact, unchanged receipts in `evidence/lcbench-dev-069/tariffs.json` (`866492eaea21cb33da882d5e2832edfb0db53337e85008eb1724a56015e8c336`) and `evidence/lcbench-dev-069/pilot.json` (`e71abe0eae32a9b7c2257cd7dd668b9c41df285e6a71cde37832972206421e95`), enabled external-checkout receipt validation without private `experiments/` directories, and added the minimal post-seal-only confirmatory scoring wrapper.

Limitations: the original 101 individual tariff timing samples per operation from `scripts/lcbench_dev.py` were not retained on disk; only the frozen median receipt is preserved without remeasurement. Private development trace JSONs remain outside the public checkout; full 25-trace byte-level checks run only when `experiments/lcbench-dev-069/` is present.

## R2 CPU search

R2-A was accepted after operator verification of all 29 targeted cases in 40.82 seconds.
R2-B with optional Optuna 5.1.0 passed all 9 targeted CPU cases in 34.18 seconds.
The broader CPU run passed 348 cases in 292.24 seconds, with 7 CUDA-marked cases
deselected and 16 multiprocessing fork warnings from the preregistration tests.
The interrupted and fresh fixtures recorded identical candidate and Optuna draw
traces across four proposals. Controller death and replay mismatch each left one
proposal intent on HOLD with zero evaluation dispatches. R2-B is accepted
within this CPU scope. Formal strategy comparison awaits calibration.

Native portability passed the 364-case CPU regression before the startup safety corrections. The subsequent targeted CPU run passed all 27 cases in 1.19 seconds. The startup corrections are accepted within that CPU scope. Kaggle CPU qualification, supervised T4 qualification, evidence export and cross-session restore remain pending.
