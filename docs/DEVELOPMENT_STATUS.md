# Development status

## R2 CPU search

R2-A was accepted after operator verification of all 29 targeted cases in 40.82 seconds.
R2-B with optional Optuna 5.1.0 passed all 9 targeted CPU cases in 34.18 seconds.
The broader CPU run passed 348 cases in 292.24 seconds, with 7 CUDA-marked cases
deselected and 16 multiprocessing fork warnings from the preregistration tests.
The interrupted and fresh fixtures recorded identical candidate and Optuna draw
traces across four proposals. Controller death and replay mismatch each left one
proposal intent on HOLD with zero evaluation dispatches. R2-B is accepted
within this CPU scope. Formal strategy comparison awaits calibration.

Native portability passed the 364-case CPU regression before the startup safety corrections. The subsequent targeted CPU run passed all 27 cases in 1.19 seconds. The startup corrections are accepted within that CPU scope. Kaggle CPU qualification, supervised T4 qualification, evidence export and cross-session restoration remain pending.
