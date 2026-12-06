"""Torch-free launcher and supervisor for a single ledger-authorized Kaggle evaluation."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import sqlite3
import subprocess
import sys
import time
from uuid import uuid4
from contextlib import closing, contextmanager, nullcontext

from . import gpu_scope as scope, native_runtime as runtime
from .memory.search_history import SearchHistory, SearchHold
from .storage_budget import FILE_LIMIT, RECEIPT_BYTES, size, validation_reserve


EXPERIMENTS = runtime.PROJECT / "experiments"
WORKER_MODULE = "prometheus.search_cuda"
GPU_MEMORY_LIMIT = 3584 * runtime.MIB


def configure(identifier):
    runtime.select_uuid(identifier)
    os.environ.update(PROMETHEUS_PROFILE="kaggle-t4", PROMETHEUS_NATIVE_OPERATION="r2-search",
                      PROMETHEUS_CAMPAIGN_ID=uuid4().hex, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    destination = runtime.destination()
    os.environ["PROMETHEUS_NATIVE_CONTRACT"] = json.dumps(destination, sort_keys=True)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(destination["cpu_threads"])
    from . import experiment_a as calibration
    from scripts.kaggle_bounded_training import admit_resources
    admit_resources(calibration)


def outcome_path(request):
    root = Path(request["root"]).absolute()
    if (root.resolve(strict=True) != root or EXPERIMENTS not in root.parents
            or not re.fullmatch("[0-9a-f]{64}", request["evaluation"])):
        raise SearchHold("HOLD: invalid CUDA evaluation path")
    return root / ("." + request["evaluation"] + ".cuda.json")


def closed_outcome(request):
    raw = scope.read_bytes(outcome_path(request))
    receipt = json.loads(scope.read_bytes(scope.receipt_path(EXPERIMENTS, request["token"], "closeout")))
    measured = json.loads(raw)
    if (receipt.get("status") != 0 or receipt.get("scope") != "linux_subreaper_echild_v1"
            or receipt.get("reservation") != request["token"] or measured["token"] != request["token"]
            or measured["evaluation"] != request["evaluation"]
            or measured["destination"] != request["context"]["execution"]["destination"]
            or receipt.get("boot_id") != measured["destination"]["boot"]
            or not 0 < receipt["start_ns"] < receipt["end_ns"] <= request["deadline"]
            or receipt["upper_ns"] != receipt["end_ns"] - receipt["start_ns"]
            or receipt.get("measurement_sha256") != hashlib.sha256(raw).hexdigest()):
        raise SearchHold("HOLD: CUDA outcome has no matching bounded closeout")
    return measured["outcome"]


def dispatch(config, data_seed, metric, request, deadline):
    remaining = (deadline - scope.clock()) / 1e9
    if deadline != request["deadline"] or remaining <= 0:
        raise SearchHold("HOLD: CUDA dispatch grant expired")
    payload = json.dumps(dict(config=config, data_seed=data_seed, metric=metric, request=request),
                         allow_nan=False).encode()
    subprocess.run([sys.executable, "-B", "-m", WORKER_MODULE, "supervisor"],
                   input=payload, check=True, timeout=remaining)
    return closed_outcome(request)


def watchdog(calibration, *, root=None, storage_limit=None, external_receipts=0, storage_reserve=0):
    from .startup_probe import check_container
    expected = runtime.contract()
    previous = time.monotonic()
    device_sampled = float("-inf")

    def sample():
        nonlocal previous, device_sampled
        if time.monotonic() - device_sampled >= 0.5:
            calibration.native_memory()
            if root is not None and storage_limit is not None:
                if size(root) + external_receipts * RECEIPT_BYTES + FILE_LIMIT > storage_limit:
                    raise SearchHold("HOLD: campaign storage budget exceeded")
            device_sampled = time.monotonic()
        telemetry = runtime.host_sample()
        check_container(telemetry, expected)
        now = time.monotonic()
        if now - previous > 1:
            raise SearchHold("HOLD: training telemetry gap exceeded one second")
        if telemetry["disk_free"] < (2 << 30) + storage_reserve:
            raise SearchHold("HOLD: insufficient destination disk")
        previous = now
        return telemetry["available"]

    return sample


@contextmanager
def file_ceiling():
    original = resource.getrlimit(resource.RLIMIT_FSIZE)
    soft = FILE_LIMIT if original[0] == resource.RLIM_INFINITY else min(original[0], FILE_LIMIT)
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, original[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, original)


def check_dispatch(request, root):
    database = root / "search.sqlite3"
    if database.resolve(strict=True) != database:
        raise SearchHold("HOLD: invalid search ledger path")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        row = db.execute("""SELECT p.*, c.boot, c.start, c.spec, c.state, c.issued
                            FROM proposals p CROSS JOIN campaign c
                            WHERE p.evaluation=? AND p.token=?""",
                         (request["evaluation"], request["token"])).fetchone()
        if row is not None:
            campaign = db.execute("SELECT * FROM campaign WHERE id=1").fetchone()
            frozen = json.loads(row["spec"])
            if campaign["state"] == "ACTIVE":
                SearchHistory(db).bind(frozen)
            SearchHistory.check_phase(campaign, frozen, row["phase"], row["deadline"])
            val_issued = db.execute("SELECT COUNT(*) FROM proposals WHERE phase='validation'").fetchone()[0]
        else:
            val_issued = 0
    if row is None or row["state"] != "ACTIVE" or row["boot"] != scope.boot() or row["outcome"] is not None:
        raise SearchHold("HOLD: CUDA dispatch has no active ledger grant")
    frozen = json.loads(row["spec"])
    plan = frozen["plan"]
    phase = row["phase"]
    if phase == "search":
        epochs, seconds, reserve = plan["epochs"], plan["trial_seconds"], plan["reserve_seconds"]
        seeds = plan["seeds"]
    else:
        epochs = plan.get("validation_epochs") or plan["epochs"]
        seconds, reserve = plan.get("validation_trial_seconds", plan["trial_seconds"]), 0
        seeds = plan["validation_seeds"]
    cutoff = row["start"] + (plan["total_seconds"] - reserve) * 10**9
    if "b0" in frozen:
        from .b0 import bounds
        index = row["seq"] - 1
        jobs = frozen["b0"]
        if (not 0 <= index < len(jobs) or row["seq"] != row["issued"]
                or jobs[index] != [phase, row["candidate"], row["seed"]]):
            raise SearchHold("HOLD: CUDA dispatch outside frozen B0 schedule")
        cutoff, _ = bounds(jobs, index, row["start"])
    if (request["seed"] != row["seed"] or row["seed"] not in seeds or request["phase"] != phase
            or request["epochs"] != epochs or request["deadline"] != row["deadline"]
            or not 0 < row["deadline"] - row["started"] <= seconds * 10**9
            or row["deadline"] > cutoff or request["context"] != frozen["objective"]
            or request["candidate"] != frozen["candidates"][row["candidate"]]):
        raise SearchHold("HOLD: CUDA request differs from its frozen ledger grant")
    return frozen, row["issued"], val_issued


def supervise(payload, request):
    from . import experiment_a as calibration
    from scripts.kaggle_bounded_training import admit_resources

    if not runtime.kaggle_search() or request["context"]["execution"]["destination"] != runtime.contract():
        raise SearchHold("HOLD: CUDA dispatch destination changed")
    outcome = outcome_path(request)
    scope.receipt_path(EXPERIMENTS, request["token"], "closeout")
    start = scope.clock()
    if start >= request["deadline"] or os.path.lexists(outcome):
        raise SearchHold("HOLD: expired or repeated CUDA dispatch")
    frozen, issued, val_issued = check_dispatch(request, outcome.parent)
    bounded = "phase_budget" in frozen
    storage_limit = frozen["plan"].get("storage_limit_bytes") if bounded else None
    storage_reserve = 0
    if bounded:
        plan = frozen["plan"]
        seeds = plan["validation_seeds"]
        if plan.get("finalists", 1) == 2:
            if request["phase"] == "search":
                remaining = 3
            elif request["seed"] == seeds[1]:
                remaining = 0
            else:
                remaining = max(1, 3 - val_issued)
        else:
            remaining = len(seeds)
            if request["phase"] == "validation":
                remaining -= seeds.index(request["seed"]) + 1
        storage_reserve = validation_reserve(plan.get("validation_epochs") or plan["epochs"], remaining)
        storage_limit -= storage_reserve
        if plan.get("output_limit_bytes") is not None:
            storage_limit = min(storage_limit, plan["output_limit_bytes"] - remaining * (32 << 20))
    if "b0" in frozen:
        from .b0 import bounds
        jobs = frozen["b0"]
        _, storage_limit = bounds(jobs, issued-1, 0)
        storage_reserve = sum(p == "validation" for p, _, _ in jobs[issued:]) * (80 << 20)
        bounded = True
    with (file_ceiling() if bounded else nullcontext()):
        admit_resources(calibration)
        monitor = watchdog(calibration, root=outcome.parent, storage_limit=storage_limit,
                           external_receipts=issued, storage_reserve=storage_reserve)
        monitor()
        if scope.clock() >= request["deadline"]:
            raise SearchHold("HOLD: CUDA admission exhausted the dispatch grant")
        root = outcome.parent.relative_to(runtime.PROJECT)
        record = dict(reservation=request["token"], start_ns=start, runtime=runtime.signature(),
                      memory_root=str(root), output=str(root / request["evaluation"]), operation="r2-search",
                      request_sha256=hashlib.sha256(payload).hexdigest())
        with scope.reservation(EXPERIMENTS, "cuda", record) as handle:
            scope.supervise(EXPERIMENTS, handle, [sys.executable, "-B", "-m", WORKER_MODULE, "worker"],
                            payload, (request["deadline"] - start) / 1e9, measurement=outcome, watchdog=monitor)


def worker(payload, values):
    request = values["request"]
    slot = scope.inherited_slot(EXPERIMENTS)
    # Bind worker lifetime to the supervisor before importing any scientific libraries.
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != slot["pid"]:
        raise SearchHold("HOLD: CUDA supervisor exited")
    cfg = values["config"]
    if (not runtime.kaggle_search() or slot.get("operation") != "r2-search"
            or slot["runtime"] != runtime.signature() or slot["reservation"] != request["token"]
            or slot["request_sha256"] != hashlib.sha256(payload).hexdigest()
            or scope.clock() >= request["deadline"]
            or cfg["device"] != "cuda" or cfg["dataset"] != "a_quarter" or cfg["download"]
            or cfg["num_workers"] != 0
            or (request["phase"], request["epochs"]) not in (("search", 1), ("validation", 4))):
        raise SearchHold("HOLD: CUDA worker configuration or dispatch identity differs")
    outcome = outcome_path(request)

    import torch
    from .config import ExperimentConfig
    from .execution import LocalExecutionBackend
    from .search_trainer import KaggleTrainerObjective

    runtime.verify_cuda(torch.cuda)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_MEMORY_LIMIT / total), 0)
    backend = LocalExecutionBackend()
    backend.supervised_worker = True
    objective = KaggleTrainerObjective(ExperimentConfig.from_dict(cfg), values["data_seed"], values["metric"])
    score, evidence = objective.evaluate(request, backend=backend)
    scope.persist(outcome, dict(token=request["token"], evaluation=request["evaluation"],
                                destination=runtime.contract(),
                                outcome=dict(state="COMPLETE", score=score, evidence=evidence)))


if __name__ == "__main__":
    raw = sys.stdin.buffer.read()
    values = json.loads(raw)
    if sys.argv[1:] == ["supervisor"]:
        supervise(raw, values["request"])
    elif sys.argv[1:] == ["worker"]:
        worker(raw, values)
    else:
        raise SystemExit("Expected supervisor or worker")
