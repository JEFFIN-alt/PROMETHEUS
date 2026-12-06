# PROMETHEUS

Bounded, hardware-aware neural architecture experiment engine and search platform.

## Current scope

Implemented: strict JSON configuration, offline synthetic data, Fashion-MNIST loading,
seeded training/validation partitioning, small CNN and linear models, CPU/CUDA training,
cross-entropy, AdamW, validation metrics, transactional M2-B checkpoint publication,
checkpoint reload verification, resource reporting, and bounded R2 sequential search
(`random`, `optuna-tpe`, `aging-evolution`).

Verification limits: low-level synthetic portability (`M001-P`) covers grayscale, RGB,
square, and rectangular classification fixtures; calibrated search (`B0`/`B1`) is verified
only on single-channel 28×28 Fashion-MNIST (`a_quarter`/`a_full`). General datasets,
non-classification modalities, pretrained transfer, distributed execution, and B2 remain
unverified or postponed. See [development status](docs/DEVELOPMENT_STATUS.md) and
[roadmap](docs/ROADMAP.md); the immutable [master specification](docs/MASTER_SPEC.md)
remains a historical requirements reference.

## M001-P portability

The engine supports grayscale, RGB, square and rectangular classification inputs. The widest
verified scope is listed in [the M001-P report](docs/M001P_REPORT.md). The historical Review 001
findings are preserved, with current requirements in [the version 002 amendments](docs/ARCHITECTURAL_AMENDMENTS_002.md).

For synthetic experiments, set `input_channels`, `image_height`, `image_width` and `num_classes`
in a JSON config. `image_size` remains the shorthand for unspecified dimensions. Select
`small_cnn` or `linear` via `model_family`, and use `auto`, `cpu`, `cuda` or an explicit
device such as `cuda:0`. Override the named `hardware_profile` through JSON, including
`ram_budget_bytes` and `gpu_memory_budget_bytes` as advisory thresholds. Explicit top-level
thread, worker and batch settings override profile defaults. Run outputs include dataset.json.
The original master specification remains unchanged.

## Environment

Run **all Python, package management, tests, and GPU work in Ubuntu WSL2**:

```bash
cd /home/jeffin2005/prometheus
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_DISABLE=1
python -B -m pip check
python -B -c 'import prometheus, torch, torchvision; print(prometheus.__version__, torch.__version__, torchvision.__version__, torch.cuda.is_available())'
```

Use the existing Python 3.12.3 environment with PyTorch 2.7.1+cu128 and Torchvision
0.22.1+cu128. No installation is required for checkout-local execution. Do not run a
dependency installer or upgrade PyTorch/CUDA without approval. The project distribution
is named `prometheus-research`; its import package is `prometheus`.

## Tests

```bash
python -B -m pytest -v -p no:cacheprovider --basetemp=experiments/pytest-local
```

Tests use synthetic data, need no network, and conditionally run a tiny CUDA trial.
A CUDA skip is not a CUDA pass. Use only a disposable directory for `--basetemp`:
pytest clears that directory on subsequent invocations.

## Controlled experiments

Each run requires a **new** output directory; prior runs are never overwritten.

```bash
python -B -m prometheus --config configs/synthetic_cpu.json --output-dir experiments/my-cpu-run
python -B -m prometheus --config configs/synthetic_cuda.json --output-dir experiments/my-cuda-run
python -B -m prometheus --config configs/fashion_mnist.json --epochs 1 --output-dir experiments/my-fashion-run
```

Fashion-MNIST must already be available under `datasets/`. If absent, obtain explicit
approval before using `--download`. The December 1, 2026 milestone run was expressly
authorized to download Fashion-MNIST and train for at most one epoch on the RTX 2050.
This authorization does not grant future downloads or extended workloads.

Torchvision's standard downloader retrieves official training and test files; the engine
only instantiates `train=True`. The official test partition is never loaded or evaluated.
The official 60,000 training images are partitioned into 54,000 training and 6,000
validation examples with seed 17. Full split indices and their SHA-256 are saved per run.
The split is randomized, not stratified.

Default CNN: channels 16/32, 64 hidden features, 38,282 parameters. Defaults: batch 32,
up to four CPU threads (bounded by effective host/container CPU availability), zero
DataLoader workers, one epoch, full float32. Explicit `cpu_threads` settings and saved
configs retain their configured thread counts. No augmentation or normalization beyond
scaling image values to [0, 1]. Default checkpoint selection minimizes validation loss;
`classification_accuracy` selects maximum validation accuracy. Synthetic labels are random;
synthetic accuracy is not research evidence.

## Outputs and reliability

New runs publish a UUID-named schema-2 checkpoint and manifest per epoch. SQLite records exact sizes and SHA-256 digests. The final epoch, metrics, latest/best pointers and completion share one transaction. Each authoritative read goes through `Checkpoints(repository).resolve(run_id, "latest")` or `"best"`. The small latest.json and best.json files are convenience views. Historical schema-1 latest.pt and best.pt remain readable through the legacy restricted reader.

Resource observations and publication measurements appear in result.json. Set checkpoint_bytes, manifest_bytes, chunk_bytes and reserve_bytes under publication_policy in experiment JSON to select storage budgets. Defaults are 512 MiB, 1 MiB, 1 MiB and 2 GiB respectively. Use the existing private WSL Linux workspace. Exact continuation, abandoned intent recovery and stale-worker takeover remain future work.

The three-GB CUDA target is an operational target, not a hard cap. Sampling cannot
detect every RAM peak. Standalone `python -m prometheus` runs check time limits between
batches; bounded R2/B0/B1 supervisors additionally enforce `RLIMIT_FSIZE`, storage grants,
subreaper fencing, and watchdog resource checks.

## Persistent experiment records

The local worker registers each scientific specification before training. The default database is `experiments/memory.sqlite3` and its raw-sample manifests live in `experiments/manifests/`. Use `--memory-root experiments/<namespace>` to choose a shared local store for a set of runs. Keep a fresh artifact output directory per invocation. To intentionally repeat the same specification, supply both `--repetition <distinct-id>` and `--repetition-reason "<reason>"`. Matching completed runs retain their original evidence and cannot serve as an automatic verified result.

Generated artifacts, datasets, environments, and credentials are excluded from Git.
Do not commit, publish, or start later milestones without review.

## Sequential CPU architecture search

`python -m prometheus.search SPEC.json experiments/NEW_NAME` accepts a JSON object
with five required keys and an optional `strategy`. Supply an ordinary CPU experiment config under `trainer` (zero
loader workers, local data, downloading disabled), a fixed integer `data_seed`,
and `metric` set to `loss` or `accuracy`. Under `space`, supply `shape` (CHW),
`classes`, `families`, `widths` (lists of convolution widths), `hidden` (dense
widths) and `max_parameters`. Under `plan`, supply `search_seed`, `seeds`,
`validation_seeds`, `epochs`, `candidate_limit`, `total_seconds`, `trial_seconds`,
`reserve_seconds` and `direction` (minimize loss with `min`, maximize accuracy
with `max`). Use disjoint seed lists and reserve at least one whole worker grant
per validation seed. The grant includes worker startup and checkpoint readback.

A clean restart uses the same command with `--resume` and the same directory.
The original boot-clock deadline includes downtime. An unresolved dispatch
blocks further work. The final JSON reports the stop reason, time charges,
individual outcomes and the mean across a complete fresh-seed validation block.

Setup, replay, and sampler callbacks use the search allocation. An active restart
that cannot verify its contract within that allocation stops on HOLD. Completed
campaigns can be audited after expiry with a separate readback timeout. Their
original charges stay frozen. The ledger records a token before each sampler
request. A recorded candidate can be reused before dispatch. An interrupted
external request or acknowledgement requires investigation by token. Inspection
records elapsed time through the first same-boot review as a conservative bound.

Seeded random search is the default. For Optuna TPE, use the `tpe` project extra
(Optuna 5.1.0) and specify, for example,
`"strategy": {"name": "tpe", "startup_trials": 3, "max_draws": 8}`.
These example values are configurable. Each complete search candidate contributes
the mean verified score over its search seeds. Failed blocks carry no value.
Pruning is disabled. Only CNNs suggest convolution widths and hidden features.
After the draw limit, the sampler queues a seeded uniform choice from the
remaining valid candidates. SQLite records the proposal token, Optuna trial
numbers, parameters, rejected draws and fallback use in the generation receipt.
Optuna keeps a private in-memory study. On an active restart the controller
rebuilds it from verified history and checks the recorded draws before continuing.
An unresolved intent or a replay discrepancy blocks dispatch.

## Native Linux qualification

Use one canonical checkout per GPU allocation. Kaggle requires
`/kaggle/working/prometheus`. From that checkout, `bash scripts/qualify_kaggle.sh cpu`
reports installed versions and effective Linux resources, hides CUDA, and runs
the CPU regression suite. It uses the notebook interpreter and preinstalled
packages. Victus continues to use its PowerShell launcher and Windows telemetry.

After separate GPU authorization, `bash scripts/qualify_kaggle.sh probe GPU-UUID`
runs the bounded, training-free probe with the full UUID of one allocated T4.
Other native Linux hosts use `python -B -m prometheus.native_runtime native-linux probe GPU-UUID`.
An inherited CUDA mask must either be absent or explicitly authorize the UUID
with full UUID entries. An ambiguous scheduler mask blocks qualification.
The selected device must remain below 85°C and worker admission requires
3.5 GiB free VRAM. Linux admission needs readable unified cgroup v2 memory
and CPU controls, pressure counters, disk and device telemetry. It preserves
the 1 GiB effective RAM reserve and measured startup overhead plus 256 MiB.

Native campaign registration requires a separately authorized fresh campaign
ID. Reusing a directory fails closed. Probe receipts are scoped to the
destination, source and boot. Session-local receipts do not authorize transfer
or continuation elsewhere. Durable export and cross-session readback remain
separate qualification gates before Experiment A.

## Public experimental evidence

Sanitized experimental records from single-GPU Tesla T4 executions (Experiment A
calibration replication, B0 calibration gate, and the 3-block B1 pilot) live under
`evidence/` with checksums in `evidence/checksums.json`. Reproduce all headline statistics
offline on CPU:

```bash
python -B -m scripts.reproduce_evidence
```

These records represent a bounded 9-architecture Fashion-MNIST pilot (`N = 3` paired seed
blocks, official test set unopened). They do **not** claim statistical superiority for TPE,
scientific novelty, or retrospective preregistration. See `evidence/README.md` for per-block
variability and TPE fallback counts.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
