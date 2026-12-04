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