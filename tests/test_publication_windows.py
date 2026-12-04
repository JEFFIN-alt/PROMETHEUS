"""Observe durable state after real Linux process loss and filesystem faults."""
from dataclasses import replace
import errno
import json
import multiprocessing
import os
from pathlib import Path
import stat

import pytest

from prometheus.engine import immutable, trainer
from prometheus.engine.publication import Checkpoints
from test_memory_engine import small_config
from test_publication import instrument, repository, snapshot


def dying_worker(root, stop, target_epoch):
    class Worker(Checkpoints):
        def publish(self, owner, request, state, verify_final=None):
            def cut(stage):
                if stage == stop and request["epoch"] == target_epoch:
                    os._exit(79)
            self.boundary = cut
            return super().publish(owner, request, state, verify_final)
    trainer.Checkpoints = Worker
    cfg = replace(small_config(root), epochs=target_epoch)
    trainer.run_experiment(cfg, memory_root=root / "memory")


@pytest.mark.parametrize("target_epoch", [1, 2])
@pytest.mark.parametrize("stage", [
    "before_intent","after_intent","checkpoint_writing","checkpoint_file_synced","checkpoint_linked",
    "checkpoint_directory_synced","manifest_writing","manifest_file_synced","manifest_linked",
    "manifest_directory_synced","before_commit","after_commit",
])
def test_process_cut(tmp_path, stage, target_epoch):
    child = multiprocessing.get_context("spawn").Process(target=dying_worker, args=(tmp_path,stage,target_epoch))
    child.start()
    try:
        child.join(60)
        assert child.exitcode == 79
    finally:
        if child.is_alive():
            child.kill()
            child.join(5)
        child.close()
    repo = repository(tmp_path)
    state, attempt, rows, progress, metrics = snapshot(repo)
    committed = target_epoch if stage == "after_commit" else target_epoch-1
    pending = stage not in ("before_intent", "after_commit")
    assert rows == ["COMMITTED"] * committed + (["PREPARING"] if pending else [])
    assert progress[:2] == (committed, committed) and metrics == 6*committed
    assert state == attempt == ("COMPLETED" if stage == "after_commit" else "RUNNING")
    ck = Checkpoints(repo)
    if committed:
        assert ck.open(progress[2])["epoch"] == committed
        assert ck.open(progress[3])["epoch"] <= committed
    else:
        assert progress[2:] == (None,None)
    output = tmp_path / "first"
    linked = stage in ("checkpoint_linked","checkpoint_directory_synced","manifest_writing","manifest_file_synced",
                       "manifest_linked","manifest_directory_synced","before_commit","after_commit")
    manifested = stage in ("manifest_linked","manifest_directory_synced","before_commit","after_commit")
    assert len(list(output.glob("*.pt"))) == target_epoch-1 + int(linked)
    assert len(list(output.glob("*.manifest.json"))) == target_epoch-1 + int(manifested)
    alias = output / "latest.json"
    if target_epoch == 1:
        assert not alias.exists()
    else:
        assert json.loads(alias.read_bytes())["revision"] == 1


@pytest.mark.parametrize("fault", ["file_fsync","directory_fsync","link","disk_full","hash","flush"])
def test_filesystem_fault(tmp_path, monkeypatch, fault):
    def arm(stage):
        if stage != "after_intent":
            return
        def fail(*args, **kwargs):
            raise OSError(errno.ENOSPC if fault == "disk_full" else errno.EIO, "injected storage failure")
        if fault in ("file_fsync","directory_fsync"):
            original = os.fsync
            def sync(fd):
                matches = stat.S_ISDIR(os.fstat(fd).st_mode) == (fault == "directory_fsync")
                if matches:
                    # Fault only one sync so diagnostics and cleanup have a working filesystem.
                    monkeypatch.setattr(os, "fsync", original)
                    fail()
                return original(fd)
            monkeypatch.setattr(os,"fsync",sync)
        elif fault == "link":
            monkeypatch.setattr(immutable.os,"link",fail)
        elif fault == "hash":
            monkeypatch.setattr(immutable,"measure",fail)
        else:
            monkeypatch.setattr(immutable.BoundedWriter,"write" if fault == "disk_full" else "flush",fail)
    instrument(monkeypatch, arm)
    with pytest.raises((OSError,RuntimeError)):
        trainer.run_experiment(small_config(tmp_path))
    assert snapshot(repository(tmp_path)) == ("FAILED","FAILED",["PREPARING"],(0,0,None,None),0)


@pytest.mark.parametrize("artifact", ["checkpoint","manifest"])
def test_live_owner_replays_exact_files_after_link(tmp_path, monkeypatch, artifact):
    class Retry(Checkpoints):
        def publish(self, owner, request, state, verify_final=None):
            def stop(stage):
                if stage == artifact + "_linked":
                    raise OSError("interrupted before directory sync")
            self.boundary = stop
            with pytest.raises(OSError, match="interrupted"):
                super().publish(owner,request,state,verify_final)
            original = {p:p.read_bytes() for p in Path(state["config"]["output_dir"]).glob("*.pt")}
            assert original
            self.boundary = lambda _:None
            completed = super().publish(owner,request,state,verify_final)
            assert all(p.read_bytes() == data for p,data in original.items())
            return completed
    monkeypatch.setattr(trainer,"Checkpoints",Retry)
    assert trainer.run_experiment(small_config(tmp_path))["status"] == "completed"
