#!/usr/bin/env bash
# Run from a private checkout. CPU qualification is the default.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
case "${1:-cpu}" in
    cpu)
        [[ $# -le 1 ]]
        export CUDA_VISIBLE_DEVICES=-1
        python -B - <<'PY'
import json, platform, sqlite3, sys
from importlib.metadata import version
from pathlib import Path
from prometheus import native_runtime as runtime
runtime.validate_host("kaggle-t4", platform.release(), Path("/kaggle/working").is_dir(), runtime.PROJECT)
import torch, torchvision, optuna, psutil, numpy, pytest
versions = {p:version(p) for p in ("torch","torchvision","optuna","psutil","numpy","pytest")}
print(json.dumps(dict(packages=versions, python=sys.version, sqlite=sqlite3.sqlite_version,
                      qualification="CPU software only", gpu_admission="unevaluated"), indent=2))
if versions["optuna"] != "5.1.0":
    raise SystemExit("TPE qualification requires Optuna 5.1.0")
PY
        exec python -B -m pytest -q -p no:cacheprovider -m 'not cuda' tests
        ;;
    probe)
        [[ $# -eq 2 ]]
        exec python -B -m prometheus.native_runtime kaggle-t4 probe "$2"
        ;;
    *) echo 'Expected cpu or probe GPU-UUID' >&2; exit 2 ;;
esac
