# PROMETHEUS

Local model research engine with transactional checkpoints, recovery, and bounded calibration.

## Fresh installation and verification

Use Ubuntu x86-64 in WSL2, Git, authenticated GitHub CLI, and Python 3.12 with venv support. The original interpreter was 3.12.3. From the Linux filesystem:

```bash
gh repo clone JEFFIN-alt/PROMETHEUS
cd PROMETHEUS
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.lock
.venv/bin/python -m pip check
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_config.py tests/test_startup_pressure.py
```

Run from the checkout. These verification tests need no datasets or training. The full regression suite includes training. Dependency versions come from the original environment; wheel availability must be verified at installation. Checkout-local imports do not require an editable install.

CPU execution is supported. CUDA execution requires a compatible NVIDIA driver. The calibration and startup probe specifically check for RTX 2050. The PowerShell telemetry launchers expect a Windows host, a WSL distribution named Ubuntu and this checkout's .venv. The installation directory and Ubuntu username may vary. A different GPU requires a separately reviewed calibration. Local datasets and experiments directories are ignored. Historical evidence-dependent verifier scripts, milestone reports, original retirement identifiers and hash pins are withheld. The recovery implementation is included, and historical clearance fails closed without original evidence. Independent experiments need their own identities, stores, authorizations and budgets.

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
The selected device must remain below 85�C and worker admission requires
3.5 GiB free VRAM. Linux admission needs readable unified cgroup v2 memory
and CPU controls, pressure counters, disk and device telemetry. It preserves
the 1 GiB effective RAM reserve and measured startup overhead plus 256 MiB.

Native campaign registration requires a separately authorized fresh campaign
ID. Reusing a directory fails closed. Probe receipts are scoped to the
destination, source and boot. Session-local receipts do not authorize transfer
or continuation elsewhere. Durable export and cross-session readback remain
separate qualification gates before Experiment A.
