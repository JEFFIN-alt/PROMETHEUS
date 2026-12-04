"""Real Linux process scopes, with a CPU stand-in for the GPU worker."""
import multiprocessing
import select
import os
import signal
import sqlite3
import time
from dataclasses import replace
import hashlib
import sys
from types import SimpleNamespace

import pytest

from prometheus import execution, gpu_scope, recovery
from prometheus.memory.repository import SQLiteExperimentStore
from prometheus.config import PROJECT_ROOT
from prometheus.engine import trainer
from prometheus.engine.publication import ArtifactIntegrityError, Checkpoints
from test_memory_engine import small_config
from test_memory_identity import make_ids


TOKEN = "1" * 32


def losing_scope(root, survivor):
    execution.PROJECT_ROOT = root
    metadata = {"reservation": TOKEN, "start_ns": gpu_scope.clock(),
                "memory_root": str(root / "memory"), "output": "experiments/scoped-worker"}
    script = "import os; os._exit(79)"
    if survivor:
        script = ("import subprocess,sys,os; subprocess.Popen([sys.executable,'-c',"
                  "'import time; time.sleep(3)'],start_new_session=True,close_fds=True); os._exit(79)")
    try:
        with execution.LocalExecutionBackend().gpu_slot(SimpleNamespace(type="cuda"), metadata=metadata) as handle:
            gpu_scope.supervise(root / "experiments", handle, [sys.executable, "-c", script], b"", 10)
    except RuntimeError as error:
        assert "HOLD" in str(error)
        return
    raise AssertionError("Expected interrupted GPU worker")


@pytest.mark.parametrize("survivor", [False, True])
def test_abrupt_scope_investigation_and_clearance(tmp_path, monkeypatch, survivor):
    monkeypatch.setattr(recovery, "PROJECT_ROOT", tmp_path)
    repo = SQLiteExperimentStore(tmp_path / "memory/memory.sqlite3")
    ids = make_ids()
    owner = repo.claim(repo.register(ids), ids, "experiments/scoped-worker", gpu_scope=TOKEN)
    (repo.path.parent / (owner.run_id + ".lock")).touch()
    worker = multiprocessing.get_context("spawn").Process(target=losing_scope, args=(tmp_path, survivor))
    worker.start()
    try:
        worker.join(45)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
    directory = tmp_path / "experiments"
    lock = directory / ".gpu-training.lock"
    prior = lock.read_bytes()
    with lock.open("rb") as handle:
        decision = gpu_scope.inspect_reservation(directory, handle)
        assert gpu_scope.inspect_reservation(directory, handle) == decision
    with pytest.raises(ValueError):
        recovery.clear_gpu(TOKEN, "")
    with pytest.raises(ValueError):
        recovery.clear_gpu("2"*32, "different reservation")
    assert lock.read_bytes() == prior
    with pytest.raises(RuntimeError, match="HOLD"):
        recovery.investigate_startup(recovery.ResearchSession(repo.path.parent))
    if survivor:
        assert decision == {"state": "unresolved", "upper_ns": None}
        with pytest.raises(ValueError, match="quiescence"):
            recovery.clear_gpu(TOKEN, "reviewed")
        assert lock.read_bytes() == prior
    else:
        assert decision["upper_ns"] > 0
        evidence = recovery.clear_gpu(TOKEN, "reviewed")
        assert evidence == recovery.clear_gpu(TOKEN, "reviewed")
        assert lock.read_bytes() == b""
        with repo.connection() as conn:
            assert conn.execute("SELECT state FROM runs").fetchone()[0] == "FAILED"
            assert conn.execute("SELECT count(*) FROM events WHERE reason='GPU crash closeout'").fetchone()[0] == 1
        with pytest.raises(ValueError, match="stale"):
            repo.finish(owner, "FAILED", "late owner", {})


@pytest.mark.parametrize("additional_hold", [False, True])
def test_clear_integrity_requires_isolated_and_charged_trial(tmp_path, additional_hold):
    cfg = replace(small_config(tmp_path), epochs=3)
    memory = trainer.run_experiment(cfg, pause_after_epoch=1)["memory"]
    db = tmp_path / "memory"
    repo = SQLiteExperimentStore(db / "memory.sqlite3")
    ck = Checkpoints(repo)
    checkpoint = ck.records.progress(memory["run"])["latest"]
    (PROJECT_ROOT / ck.records.record(checkpoint)["artifact_key"]).unlink()
    with pytest.raises(ArtifactIntegrityError):
        trainer.run_experiment(replace(cfg, output_dir=str(tmp_path / "resume")), resume_run=memory["run"])
    marker = db / "memory.sqlite3.recovery-hold"
    digest = hashlib.sha256(marker.read_bytes()).hexdigest()
    args = (db, memory["run"], memory["attempt"])
    with pytest.raises(ValueError, match="stale"):
        recovery.clear_integrity(*args, "0"*64, "reviewed")
    if additional_hold:
        repo.hold_dispatch("unresolved accounting")
        with pytest.raises(ValueError, match="ambiguous"):
            recovery.clear_integrity(*args, digest, "reviewed")
        assert marker.exists()
    else:
        evidence = recovery.clear_integrity(*args, digest, "reviewed")
        assert recovery.clear_integrity(*args, digest, "reviewed") == evidence
        assert evidence["retained_quarantine"] == checkpoint and not marker.exists()
        with pytest.raises(ValueError, match="quarantined"):
            ck.open(checkpoint)
        with repo.connection() as conn:
            assert conn.execute("SELECT state FROM runs").fetchone()[0] == "FAILED"
            assert conn.execute("SELECT count(*) FROM events WHERE reason='integrity hold clearance authorized'").fetchone()[0] == 1


def test_corrupt_store_on_restart_holds_before_admission(tmp_path):
    root = tmp_path / "memory"
    root.mkdir()
    (root / "memory.sqlite3").write_bytes(b"not a SQLite database" * 200)
    with pytest.raises(sqlite3.DatabaseError):
        recovery.investigate_startup(recovery.ResearchSession(root))
    with pytest.raises(ValueError, match="HOLD"):
        recovery.investigate_startup(recovery.ResearchSession(root))


def supervised_sleeper(root):
    directory = root / "experiments"
    metadata = {"reservation": TOKEN, "start_ns": gpu_scope.clock()}
    script = ("import os,pathlib,sys,time; "
              "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(20)")
    with gpu_scope.reservation(directory, "cuda:0", metadata) as handle:
        gpu_scope.supervise(directory, handle, [sys.executable, "-c", script, str(root / "ready")], b"", 25)


def test_supervisor_loss_never_creates_clearance_proof(tmp_path):
    guard = multiprocessing.get_context("spawn").Process(target=supervised_sleeper, args=(tmp_path,))
    guard.start()
    pidfd = None
    try:
        ready = tmp_path / "ready"
        deadline = time.monotonic() + 30
        while not (ready.exists() and ready.read_text()) and guard.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        pidfd = os.pidfd_open(int(ready.read_text()))
        guard.kill()
        guard.join(5)
        assert guard.exitcode == -signal.SIGKILL
        directory = tmp_path / "experiments"
        with pytest.raises(RuntimeError, match="holds the training slot"):
            with gpu_scope.reservation(directory, "cuda:0"):
                pytest.fail("Live worker lost its inherited exclusion")
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        assert select.select([pidfd], [], [], 5)[0]
        with pytest.raises(RuntimeError, match="HOLD"):
            with gpu_scope.reservation(directory, "cuda:0"):
                pytest.fail("Worker exit released an uncharged reservation")
        assert not gpu_scope.receipt_path(directory, TOKEN, "closeout").exists()
    finally:
        if guard.is_alive():
            guard.kill()
            guard.join()
        if pidfd is not None:
            if not select.select([pidfd], [], [], 0)[0]:
                signal.pidfd_send_signal(pidfd, signal.SIGKILL)
            os.close(pidfd)
