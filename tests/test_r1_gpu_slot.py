"""Exercise the Linux GPU admission lock without initializing CUDA."""
import json
import multiprocessing
import os
import signal
import subprocess
import sys

import pytest
import torch

from prometheus import execution


def orphan_holder(root, channel):
    execution.PROJECT_ROOT = root
    with execution.LocalExecutionBackend().gpu_slot(torch.device("cuda:0")):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"],
                                 close_fds=True, start_new_session=True)
        channel.send(child.pid)
        channel.recv()
        os._exit(71)


def test_orphan_after_worker_exit_blocks_new_gpu_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(execution, "PROJECT_ROOT", tmp_path)
    ctx = multiprocessing.get_context("spawn")
    control, remote = ctx.Pipe()
    proc = ctx.Process(target=orphan_holder, args=(tmp_path, remote))
    proc.start()
    remote.close()
    pidfd = None
    try:
        assert control.poll(30)
        pidfd = os.pidfd_open(control.recv())
        backend = execution.LocalExecutionBackend()
        with pytest.raises(RuntimeError, match="holds the training slot"):
            with backend.gpu_slot(torch.device("cuda:0")):
                pytest.fail("Duplicate admission")
        control.send("exit")
        proc.join(10)
        assert proc.exitcode == 71
        signal.pidfd_send_signal(pidfd, 0)
        record = json.loads((tmp_path / "experiments/.gpu-training.lock").read_bytes())
        assert record["pid"] == proc.pid and record["start_ticks"] > 0
        for _ in range(2):
            with pytest.raises(RuntimeError, match="HOLD"):
                with backend.gpu_slot(torch.device("cuda:0")):
                    pytest.fail("Crash reservation was lost")
    finally:
        control.close()
        if proc.is_alive():
            proc.kill()
            proc.join()
        if pidfd is not None:
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            except ProcessLookupError:
                pass
            os.close(pidfd)


def test_gpu_slot_ambiguous_record_and_clean_release(tmp_path, monkeypatch):
    monkeypatch.setattr(execution, "PROJECT_ROOT", tmp_path)
    backend = execution.LocalExecutionBackend()
    lock = tmp_path / "experiments/.gpu-training.lock"
    for _ in range(2):
        with backend.gpu_slot(torch.device("cuda")):
            assert json.loads(lock.read_bytes())["pid"] == os.getpid()
        assert lock.read_bytes() == b""
    lock.write_bytes(b"{")
    with pytest.raises(RuntimeError, match="HOLD"):
        with backend.gpu_slot(torch.device("cuda")):
            pytest.fail("Partial ownership record admitted")
    assert lock.read_bytes() == b"{"
