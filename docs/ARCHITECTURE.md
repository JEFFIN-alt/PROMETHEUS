# Architecture

## Review 011 checkpoint boundary

The M2-B working tree binds every published epoch to an experiment, fenced attempt, immutable artifact, manifest and SQLite progress revision. SQLite determines latest, best and terminal status. Review 014 verified the supported CPU and CUDA publication paths. The platform and future CHRONOS capability are general-purpose. Benchmark choices belong to individual missions. See [amendment 004](ARCHITECTURAL_AMENDMENTS_004.md) and the [engineering report](M2B_REPORT.md). The following sections record earlier milestones.

## Current MEMORY boundary

Review 006 implements scientific and execution identities, the SQLite metadata repository, explicit repetitions and fenced attempts. The local worker uses a domain session and the existing artifact store. Schema-1 checkpoint files remain individually published. The schema, transaction boundaries, tests and open durability limitations are in [the M2-A implementation report](M2A_REPORT.md). Earlier sections below record the architecture at their named milestones.

## Engineering Review 001 status

Read [Architectural Amendments v001](ARCHITECTURAL_AMENDMENTS.md) alongside the unchanged
MASTER_SPEC.md. The current implementation is a square-grayscale classification foundation,
not a verified dataset-independent platform. Dataset adapters, a model registry, configurable
hardware profiles, and pluggable execution/storage boundaries are still missing.
See [audit evidence](REVIEW_001.md) and [proposed M2 design](M2_DESIGN.md).

## System boundary

PROMETHEUS is a research and model-discovery platform, not AGI or unrestricted recursive
self-improvement. Its complete workflow is CHECK → CONSTRAIN → DISCOVER → TRAIN →
EVALUATE → UNDERSTAND → EXPORT. The full requirements are in MASTER_SPEC.md.

## Implemented foundation

CLI → validated immutable configuration → explicit device selection → seeded data loaders
→ configurable CNN → training/validation → atomic artifacts and resource reporting.

- `config.py`: strict JSON configuration; bounded Victus defaults; project-local paths.
- `reproducibility.py`: Python/NumPy/PyTorch seeds, deterministic-operation requests,
  canonical configuration digests, RNG capture.
- `engine/data.py`: independent generator for synthetic data, seeded disjoint subsets,
  saved indices, train-only Fashion-MNIST access; no automatic download by default.
- `engine/model.py`: configurable 1–3 Conv/ReLU/MaxPool blocks, fixed-window pooling to at most 4×4,
  compact classifier, exact parameter count. Default 38,282 parameters.
- `engine/trainer.py`: sequential float32 AdamW/cross-entropy training, weighted metrics,
  validation-loss best selection, batch-boundary time checks, explicit termination status,
  no-overwrite outputs, and an advisory cross-process GPU training lock.
- `engine/checkpoint.py`: schema/configuration/split validation, restricted loading,
  same-directory atomic writes, separate latest/best artifacts.
- `guardian/resources.py`: available RAM/disk snapshots, process RSS, sampled WSL memory,
  CUDA allocator peaks and runtime free memory, NVIDIA start/end snapshots.
- `cli.py`: one experiment per invocation, structured JSON output and readable logging.

The source-root layout permits `python -m prometheus` without installation. JSON avoids
adding configuration dependencies; SQLite and Optuna integration are deliberately deferred.
Full float32 avoids introducing AMP scaler compatibility before the basic engine is verified.
Fixed-window pooling bounds classifier size and supports deterministic CUDA backward while supporting configurable convolution feature widths and square grayscale image sizes.
Input channels are currently fixed at one; RGB and rectangular inputs fail the review probes.

## Subsystem status and boundaries

| Subsystem | Current status | Future responsibility |
|---|---|---|
| Experiment engine | Foundational implementation | Scheduler/AMP, final test evaluation, richer metrics, robust recovery |
| GUARDIAN | Basic measured reporting, time checks, GPU lock | OOM recovery, heartbeat/watchdog, safe signals, retry/thermal/disk policies |
| DARWIN | Planned | Genomes, validation, random candidates, mutation/crossover, diversity, lineage/evolution |
| PHOENIX | Planned | Optuna, pruning, early stopping, adaptive selection and historical/surrogate learning |
| HIVE | Planned | Mission scheduling, budgets, states, sequential orchestration, recovery/resumption |
| MEMORY | Planned | SQLite records, full fingerprints, duplicates, histories, failures, audit logs |
| ATLAS | Planned | Static estimates, actual target benchmarking, constraints, Pareto ranking |
| SENTINEL | Planned | Image inspection, corruption/duplicates/leakage, quality and review recommendations |
| TRANSFER | Planned | Separate pretrained model competition and fine-tuning |
| OBSERVATORY / INSIGHT | Planned | Dashboard, curves, lineage, reports, mistakes/confusion/Grad-CAM |
| EXPORT | Planned | Weights/ONNX, preprocessing/labels, inference examples, validation manifests |

No empty implementation packages are created for these planned systems.

## Data and experiment identity

Training/validation subsets cover only official training data and never overlap. The complete
index partition and its digest are persisted. Current dataset identity is descriptive and
is not a content fingerprint. Seed/configuration/split digests support audit and checkpoint
compatibility but do not satisfy complete M2 experiment identity or duplicate prevention.
No scientific result, deployment constraint, or superiority claim follows from a smoke test.

## Persistence and failure semantics

Checkpoint epoch means a completed training **and validation** epoch. Latest always advances
after completion; best advances only on lower validation loss. Writes are individually atomic;
latest/best are not a multi-file transaction. An incomplete epoch is not checkpointed.
Configuration/results/splits also use atomic writes. Failures and caught interrupts are
recorded. SIGKILL, host failure, and sudden power loss can leave `running` state; recovery
reconciliation is deferred. No automatic resume command exists.

State dictionaries and RNG states are saved; scheduler/scaler entries are null because neither
is active. Exact resumption, CUDA repeatability, and cross-version determinism are not verified.
PyTorch CUDA peaks are allocator measurements; NVIDIA totals include other system processes.
RAM peaks are sampled, WSL-visible values; disk capacity may be thin-provisioned virtual capacity.

## Safety and limits

No unattended downloader, host modifications, security changes, system package installations,
architecture search, external APIs, or publishing. A requested CUDA run fails explicitly if
CUDA is unavailable. The 3 GB budget is an operational target and not an enforced allocation
cap. Training time is checked between batches; data loading/download and final export checks
are outside that budget. Before M2 or longer runs, add complete identity and recovery behavior.

## Current architecture after M001-P

DatasetAdapter.load resolves DatasetSource, containing a PyTorch dataset, DatasetMetadata and
stable sample IDs. The loader builder checks metadata, splits the source and records the
assignments. ModelFamily factories receive configuration plus InputSpec and TargetSpec.
The model registry selects the factory used for training and checkpoint reload. The task owns
target/output validation, batch transfer, cross-entropy, metric reduction and validation-loss
selection. Model geometry is independent of dataset names. The local backend owns admission,
the single-GPU process lock and the new output directory. LocalArtifactStore owns record and
checkpoint I/O. The worker still uses PyTorch and local log/monitor paths.

HardwareProfile supplies defaults and advisory budgets. HardwareCapabilities captures logical
CPU affinity, WSL-visible RAM and visible CUDA device properties. Local disk admission and the
batch-boundary deadline are enforcement controls with narrower semantics than quotas. The
existing version 1 checkpoint envelope is preserved, with optional reconstruction metadata in
new checkpoints. See ARCHITECTURAL_AMENDMENTS_002.md and M001P_REPORT.md.
