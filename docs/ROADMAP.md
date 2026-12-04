# Roadmap

## Current engineering sequence

The accepted M0–M2-B baseline remains the foundation. Engineering now prioritizes the first measurable automated search. The original master specification and earlier milestone sequence below remain historical references.

| Order | Smallest deliverable | Evidence required to advance |
|---|---|---|
| R1 | Reuse M2-B publication and ownership paths; add local recovery and graceful pause, bounded accounting and isolated integrity failure handling. | Crash-injection gates, orphan exclusion or fail-closed HOLD, and bitwise CPU restoration in a fresh process. See [R1 specification and source gap analysis](R1_RECOVERY_SPEC.md). |
| Experiment A | Measure real candidate cost and compare cheaper fidelities against a fixed reference on the Victus. | Measured resource envelope, seed stability, rank retention and a defensible choice of proxy or full fidelity. See [calibration protocol](EXPERIMENT_A_PROTOCOL.md). |
| R2 | Wire the existing evaluator to one sequential proposal/result interface. Implement seeded random search first, then pinned TPE and evolutionary proposals over the same validated space. | First scientific output is a reproducible, budgeted random-search trace with validation scores, failures, committed evidence and a fresh-seed incumbent check. Add the two guided strategies before B. |
| Experiment B | Run the preregistered comparison under the constraints below. | Fresh-seed incumbent validation summaries, uncertainty across independent repetitions, and charged cost per arm. |
| R3 | Consider history-informed proposals or additional research intelligence. | Proceed only if A/B reveal a reproducible limitation, adequate historical data and a measurable benefit worth testing prospectively. |

CHRONOS, ORACLE, distributed execution and advanced dashboards are deferred. Broader M2-C supervision and more general M2-D resumption studies can be revisited when evidence warrants them. Implement the R1 fencing and accounting gates first, then restore the verified CPU state and pass the bounded proof. Run A before choosing a candidate deadline, fidelity or B sample size. R2's first random trace exercises the common evaluator early.

### Experiment B registration requirements

- Use the same candidate encoding, conditional space, constraints, objective, failure policy and A-selected fidelity across seeded random, TPE and evolutionary arms. Give each arm the same charged compute allowance, device and concurrency. Count startup samples and population initialization. Reserve equal fresh-seed validation resources. Disable cross-arm evaluation caching in the primary study and register within-arm duplicate handling and charging in advance.
- Choose trials and independent repetitions from A's observed throughput, variance, eligible hardware hours and the precision needed for a useful comparison. Forty candidates and six repetitions per strategy are provisional. Freeze TPE startup size and evolutionary population size and count actual guided proposals after each initialization. Pre-register a minimum guided phase (proposed floor: ten completed guided evaluations in each guided arm), verify feasibility on slow-cost estimates, and postpone a formal comparison if it cannot fit.
- Audit found local Optuna 5.1.0 distribution metadata; pyproject.toml does not pin it. Before B, pin and record the approved build, sampler arguments and storage mode. Exercise actual ask/tell behavior, startup counting, failed/duplicate trials, seeded fresh repeats and interrupted/reloaded versus uninterrupted proposal traces on a bounded fixture. Record observed sequences and versions. Persistence of trial records alone establishes no resumed-TPE equivalence.
- Pre-register the unit of restart and cap on replacement attempts before launching B. Proposed policy: invalidate an interrupted formal arm repetition, preserve its trace, charge and disclose its costs, then restart that entire repetition from its frozen initial conditions against a separate, equal replacement reserve. Exhaustion leaves a reported incomplete block. Do not splice a recovered sampler trace into the primary comparison. Record all crashes, rejected attempts, replacements and costs in sensitivity summaries.
- Pair repetitions across arms on the split and evaluation-seed schedule, randomize arm order within blocks, and freeze the analysis and stopping rules. Select each incumbent using search-validation information only; reevaluate it at full reference fidelity on the same prespecified fresh training seeds across arms. The primary endpoint is mean fresh-seed incumbent validation performance within each repetition. Report paired differences and uncertainty across repetitions; seed measurements within a repetition are not independent searches. Open the official test set only for frozen finalists after selection and analysis choices are locked. Treat finalist test results as descriptive unless the registered design supports a stronger inference.

## Historical milestone sequence


All detailed requirements and acceptance conditions remain in MASTER_SPEC.md. Status is
tracked separately in DEVELOPMENT_STATUS.md; a roadmap item is not a completion claim.

| Milestone | Scope |
|---|---|
| M0 | Specification, architecture, persistent instructions, package/test foundation |
| M1 | Reliable GPU training/evaluation; current scope is the foundational engine only |
| M2 | MEMORY SQLite, complete canonical fingerprints, duplicate prevention, crash recovery |
| M3 | Majority class, logistic regression, MLP, manual and tuned CNN baselines; fair budgets |
| M4 | DARWIN/PHOENIX random, adaptive, and evolutionary search; Optuna pruning |
| M5 | ATLAS local CPU/GPU deployment constraints, measurements and Pareto recommendations |
| M6 | Custom image-folder datasets and SENTINEL quality/leakage inspection |
| M7 | HIVE persistent autonomous missions, sequential scheduling and budgets |
| M8 | TRANSFER competition, separately identified pretrained track |
| M9 | OBSERVATORY dashboard and INSIGHT mistake exploration |
| M10 | EXPORT weights/ONNX, inference package, reproducibility and deployment validation |
| M11 | Full scientific research mission with controlled comparisons and multi-seed results |
| M12 | Real-world pilot |

GUARDIAN grows from the earliest stages; resource reporting is not complete reliability.

## M1 follow-up before longer workloads

Strengthen safe signal handling and partial-run reporting; expand validation of device behavior,
resource preflight, training histories, and compatibility. Add early stopping/minimum epochs/
patience/minimum improvement and scheduler/AMP only with explicit scope and targeted tests.

## Review 001 gate before M2

Approval is needed for a small M1 portability correction: input/target metadata, dataset adapter
and model factory boundaries, rectangular/RGB support, and configurable hardware profiles.
Keep the batch loop reusable and isolate local locking/storage. The four requested shape cases
must actually pass before calling the engine dataset independent. See ARCHITECTURAL_AMENDMENTS.md.

## M2 next substantial milestone

Define a versioned canonical experimental identity covering architecture, hyperparameters,
seed, dataset content/version, split, preprocessing, training settings, source commit and
uncommitted changes, Python and relevant libraries. Store hardware/runtime separately or in
benchmark identity. Persist experiments and failure/audit records in SQLite; distinguish
pending/running/interrupted/failed/completed. Validate/resume latest valid checkpoints and
test interruption recovery before claiming exact deterministic resumption.

## Future scientific mission

Experiment 001: Fashion-MNIST, 54,000/6,000 reproducible training/validation split by default;
official 10,000-image test set held for final evaluation. Eventually assess roughly 30–50
candidates and investigate >=90% accuracy while minimizing parameters, size, latency,
and training cost. These are targets, never guarantees.

Question: can adaptive/evolutionary search improve accuracy-efficiency trade-offs over random
search and conventional CNNs under equivalent computational budgets? Include tuning costs,
failed trials, multi-seed evaluations, and a distinct pretrained track. No extended mission is
authorized as part of the current milestone.

## M001-P completed

Review 002 authorized the portability correction. See M001P_REPORT.md for the measured gate
results and M2_AMENDMENTS_002.md for the design addendum. M2 awaits separate authorization.
