"""Offline acceptance tests for M2-B storage and epoch boundaries."""
from dataclasses import replace
import errno
import json
from pathlib import Path
import sqlite3

import pytest
import torch

from prometheus.config import PROJECT_ROOT
from prometheus.engine import trainer
from prometheus.engine.publication import Checkpoints, CommitOutcomeUnknown
from prometheus.engine.store import LocalArtifactStore
from prometheus.memory.publications import Publications, selection_value
from prometheus.memory.repository import SQLiteExperimentStore
from prometheus.memory.schema import MIGRATIONS
from prometheus.publication_policy import PublicationPolicy
from test_memory_engine import small_config
from test_memory_identity import make_ids


def repository(root):
    return SQLiteExperimentStore(root / "memory" / "memory.sqlite3")


def snapshot(repo):
    with repo.connection() as con:
        return (con.execute("SELECT state FROM runs").fetchone()[0],
                con.execute("SELECT state FROM attempts").fetchone()[0],
                [r[0] for r in con.execute("SELECT state FROM checkpoint_publications ORDER BY epoch")],
                tuple(con.execute("SELECT revision,epoch,latest,best FROM run_checkpoint_progress").fetchone()),
                con.execute("SELECT COUNT(*) FROM checkpoint_metrics").fetchone()[0])


def instrument(monkeypatch, hook=None):
    saved = {}
    class Inspect(Checkpoints):
        def publish(self, owner, request, state, verify_final=None):
            saved.update(checkpoints=self, owner=owner, request=request, state=state, verify_final=verify_final)
            if hook:
                self.boundary = hook
            return super().publish(owner, request, state, verify_final)
    monkeypatch.setattr(trainer, "Checkpoints", Inspect)
    return saved


def test_receipt_replay_conflict_and_views(tmp_path, monkeypatch):
    saved = instrument(monkeypatch)
    cfg = small_config(tmp_path)
    result = trainer.run_experiment(cfg)
    ck, owner = saved["checkpoints"], saved["owner"]
    request, state = saved["request"], saved["state"]
    before = snapshot(ck.records.db)
    assert before[:3] == ("COMPLETED", "COMPLETED", ["COMMITTED"])
    assert before[4] == 6
    path = Path(cfg.output_dir)
    artifacts = list(path.glob("*.pt"))
    assert len(artifacts) == 1 and not (path / "latest.pt").exists()
    stamps = {f: (f.stat().st_ino, f.stat().st_mtime_ns) for f in [*artifacts, *path.glob("*.manifest.json")]}
    doc, _ = ck.publish(owner, request, state)
    assert doc["id"] == before[3][2] == before[3][3]
    assert snapshot(ck.records.db) == before
    assert all((f.stat().st_ino, f.stat().st_mtime_ns) == v for f,v in stamps.items())
    with pytest.raises(ValueError, match="Conflicting"):
        ck.publish(owner, {**request, "step": request["step"]+1}, state)
    with pytest.raises(ValueError, match="Conflicting"):
        ck.publish(owner, request, {**state, "boundary": "changed"})
    for field,value in (("generation", 99), ("token", "stale-token")):
        with pytest.raises(ValueError, match="stale"):
            ck.publish(replace(owner, **{field:value}), request, state)
    for view in ("latest","best"):
        ref = path / (view+".json")
        assert json.loads(ref.read_bytes())["checkpoint"] == doc["id"]
        ref.write_text('{"checkpoint":"forged"}')
        assert ck.resolve(owner.run_id, view)["publication"]["id"] == doc["id"]
    assert result["publications"][0]["artifact_bytes"] == artifacts[0].stat().st_size
    assert result["publications"][0]["peak_temp_bytes"] >= artifacts[0].stat().st_size
    assert result["publications"][0]["process_peak_rss_bytes"] > 0
    assert result["publications"][0]["publication_seconds"] >= result["publications"][0]["hash_seconds"] > 0


@pytest.mark.parametrize("which", ["artifact", "manifest"])
@pytest.mark.parametrize("damage", ["remove","truncate","flip","symlink"])
def test_committed_corruption_never_falls_back(tmp_path, which, damage):
    cfg = replace(small_config(tmp_path), epochs=2)
    result = trainer.run_experiment(cfg)
    ck = Checkpoints(repository(tmp_path))
    run = result["memory"]["run"]
    before = snapshot(ck.records.db)
    row = ck.records.record(before[3][2])
    path = PROJECT_ROOT / row[which+"_key"]
    if damage == "remove":
        path.unlink()
    elif damage == "truncate":
        with path.open("r+b") as f:
            f.truncate(path.stat().st_size//2)
    elif damage == "flip":
        with path.open("r+b") as f:
            first = f.read(1)
            f.seek(0)
            f.write(bytes([first[0] ^ 1]))
    else:
        other = path.with_suffix(".displaced")
        path.rename(other)
        path.symlink_to(other)
    with pytest.raises((OSError,ValueError)):
        ck.resolve(run, "latest")
    assert snapshot(ck.records.db) == before
    with ck.records.db.connection() as con:
        assert con.execute("SELECT reason FROM events ORDER BY id DESC").fetchone()[0] == "checkpoint integrity failure"


@pytest.mark.parametrize("stage", ["metrics_inserted","publication_sealed","progress_updated","attempt_completed",
                                   "run_completed","before_commit"])
def test_final_transaction_rollback_and_fresh_retry_block(tmp_path, monkeypatch, stage):
    def fail(s):
        if s == stage:
            raise sqlite3.OperationalError("injected transaction failure")
    saved = instrument(monkeypatch, fail)
    with pytest.raises(sqlite3.OperationalError, match="injected"):
        trainer.run_experiment(small_config(tmp_path))
    repo = repository(tmp_path)
    assert snapshot(repo) == ("FAILED","FAILED",["PREPARING"], (0,0,None,None), 0)
    from prometheus.memory.repository import Registration
    with repo.connection() as con:
        revision = con.execute("SELECT revision FROM runs").fetchone()[0]
    with pytest.raises(ValueError, match="Fresh retry blocked"):
        repo.request(Registration(saved["owner"].run_id,"FAILED",revision,"",False), "PENDING","manual retry")


def test_lost_final_acknowledgment_and_failed_alias(tmp_path, monkeypatch):
    def lost(stage):
        if stage == "after_commit":
            raise OSError("lost acknowledgment")
    instrument(monkeypatch, lost)
    class FailedView(LocalArtifactStore):
        def write_record(self, name, value):
            if name == "latest":
                raise OSError("view unavailable")
            super().write_record(name, value)
    result = trainer.run_experiment(small_config(tmp_path), store_factory=FailedView)
    assert result["status"] == "completed" and result["view_errors"] == ["view unavailable"]
    assert snapshot(repository(tmp_path))[0:3] == ("COMPLETED","COMPLETED",["COMMITTED"])


def test_unknown_final_outcome_preserves_success(tmp_path, monkeypatch):
    def lost(stage):
        if stage == "after_commit":
            def unavailable(*args):
                raise sqlite3.OperationalError("cannot read receipt")
            monkeypatch.setattr(Publications, "record", unavailable)
            raise OSError("reply lost")
    instrument(monkeypatch, lost)
    with pytest.raises(CommitOutcomeUnknown):
        trainer.run_experiment(small_config(tmp_path))
    assert snapshot(repository(tmp_path))[:3] == ("COMPLETED","COMPLETED",["COMMITTED"])


def test_isolated_probes_preserve_rng_and_loader_order(tmp_path, monkeypatch):
    import random
    import numpy as np
    real = trainer.final_probes
    def checked(build, model, data, device, latest, best):
        def states():
            return (torch.get_rng_state(), data.training.generator.get_state(), data.validation.generator.get_state())
        before = states()
        a, b = random.getstate(), np.random.get_state()
        checks = real(build, model, data, device, latest, best)
        assert all(torch.equal(x,y) for x,y in zip(before,states()))
        assert random.getstate() == a
        after = np.random.get_state()
        assert np.array_equal(after[1], b[1]) and after[2:] == b[2:]
        return checks
    monkeypatch.setattr(trainer, "final_probes", checked)
    assert trainer.run_experiment(small_config(tmp_path))["checkpoint_validation"]["best"]["passed"]


def test_migrate_populated_v1_and_rollback(tmp_path):
    class V1(SQLiteExperimentStore):
        def migrate(self, migrations=None):
            super().migrate(MIGRATIONS[:1])
    path = tmp_path / "v1.db"
    old = V1(path)
    reg = old.register(make_ids())
    with pytest.raises(sqlite3.OperationalError):
        old.migrate = SQLiteExperimentStore.migrate.__get__(old)
        old.migrate((MIGRATIONS[0], (2, "bad publication", (*MIGRATIONS[1][2], "BAD DDL"))))
    with old.connection() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='checkpoint_metrics'").fetchone()
    repo = SQLiteExperimentStore(path)
    with repo.connection() as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
        assert conn.execute("SELECT id FROM runs").fetchone()[0] == reg.run_id
        assert not conn.execute("SELECT * FROM checkpoint_publications").fetchall()
    backups = list(tmp_path.glob("*.bak"))
    assert len(backups) == 2
    for file in backups:
        with sqlite3.connect(file) as c:
            assert c.execute("PRAGMA user_version").fetchone() == (1,)
            assert c.execute("SELECT id FROM runs").fetchone() == (reg.run_id,)


def test_resource_admission_and_configuration(tmp_path):
    cfg = replace(small_config(tmp_path), publication_policy=PublicationPolicy(reserve_bytes=2**60))
    with pytest.raises(OSError) as caught:
        trainer.run_experiment(cfg)
    assert caught.value.errno == errno.ENOSPC
    assert snapshot(repository(tmp_path))[2:] == (["PREPARING"], (0,0,None,None), 0)
    with pytest.raises(ValueError):
        PublicationPolicy(chunk_bytes=True)


@pytest.mark.parametrize("direction", ["min","max"])
def test_task_neutral_selection_and_ties(tmp_path, direction):
    cfg = replace(small_config(tmp_path), epochs=4)
    repo = repository(tmp_path)
    ids = make_ids(cfg, task={"id": "forecast", "version": 3,
                             "selection": ["rmse", direction, "keep_first_tie"]})
    owner = repo.claim(repo.register(ids), ids, "experiments/example")
    records = Publications(repo)
    selection = {"metric":"forecast.rmse","metric_version":3,"partition":"validation",
                 "version":1,"direction":direction,"tie":"first"}
    first = None
    maximum = None
    for epoch,value in enumerate([3.0, 3.0, 4.0, 2.0], 1):
        m = dict(partition="validation",metric="forecast.rmse",version=3,unit="cycles",value=value,
                 count=12,seconds=0.1)
        assert selection_value([m], selection) == value
        with pytest.raises(ValueError):
            selection_value([dict(m, value=float("nan"))], selection)
        progress = records.progress(owner.run_id)
        args = dict(revision=epoch-1, parent=progress["latest"], best=progress["best"], epoch=epoch,
                    step=epoch*4, metrics=[m], selection=selection, final=epoch==4, state_hash="0"*64)
        with pytest.raises(ValueError):
            records.prepare(owner, **dict(args, parent="wrong"))
        with pytest.raises(ValueError):
            records.prepare(owner, **dict(args, revision=epoch))
        row = records.prepare(owner, **args)
        first = first or row["id"]
        doc = json.loads(row["intent"])
        if epoch == 3:
            maximum = row["id"]
        expected_best = maximum if direction == "max" and epoch >= 3 else first
        if direction == "min" and epoch == 4:
            expected_best = row["id"]
        assert doc["best"] == expected_best
        # Repository-only fixture exercises the short transaction independently of serialization.
        records._commit(owner,row,("a"*64,100,"b"*64,200),{} if epoch==4 else None,lambda _:None,lambda:None)
    assert snapshot(repo)[4] == 4

def test_uncommitted_epoch_invisible_to_independent_reader(tmp_path, monkeypatch):
    def inspect(stage):
        if stage != "run_completed":
            return
        # Opening the raw reader avoids the migration lock/BEGIN IMMEDIATE of a new store.
        with sqlite3.connect(tmp_path / "memory" / "memory.sqlite3") as reader:
            assert reader.execute("SELECT state FROM runs").fetchone() == ("RUNNING",)
            assert reader.execute("SELECT state FROM attempts").fetchone() == ("RUNNING",)
            assert reader.execute("SELECT state FROM checkpoint_publications").fetchone() == ("PREPARING",)
            assert reader.execute("SELECT revision,latest FROM run_checkpoint_progress").fetchone() == (0,None)
            assert reader.execute("SELECT count(*) FROM checkpoint_metrics").fetchone() == (0,)
    instrument(monkeypatch, inspect)
    assert trainer.run_experiment(small_config(tmp_path))["status"] == "completed"


def test_concurrent_prepare_conflicting_and_exact_replay(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    repo = repository(tmp_path)
    ids = make_ids(task={"id": "regression", "version": 1, "selection": ["mae", "min", "keep_first_tie"]})
    owner = repo.claim(repo.register(ids), ids, "experiments/worker")
    stores = [Publications(repo), Publications(SQLiteExperimentStore(repo.path))]
    barrier = Barrier(2)
    m = dict(partition="validation",metric="regression.mae",version=1,unit="days",value=2.2,count=2,seconds=None)
    args = dict(epoch=1,step=2,revision=0,parent=None,best=None,metrics=[m],state_hash="f"*64,
                selection=dict(metric=m["metric"],metric_version=1,partition="validation",direction="min",
                               tie="first",version=1),final=True)
    def prepare(store):
        barrier.wait(timeout=5)
        return store.prepare(owner, **args)
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(prepare, stores)
    assert first == second
    with pytest.raises(ValueError, match="Conflicting"):
        stores[1].prepare(owner, **dict(args, state_hash="e"*64))
    assert snapshot(repo)[2:] == (["PREPARING"], (0,0,None,None), 0)
    with pytest.raises(ValueError, match="stale"):
        stores[0]._commit(replace(owner,token="stale"),first,("a"*64,1,"b"*64,1),{},lambda _:None,lambda:None)


def test_corrupt_retained_best_blocks_final_completion(tmp_path, monkeypatch):
    cfg = replace(small_config(tmp_path), epochs=2)
    vals = iter([0.25, 0.75])
    def phase(model, loader, optimizer, device, deadline, monitor, task):
        return {"loss": 1.0 if optimizer else next(vals), "accuracy":0.5, "samples":len(loader.dataset)}
    monkeypatch.setattr(trainer,"_phase",phase)
    def corrupt(stage):
        if stage == "after_intent":
            files = list(Path(cfg.output_dir).glob("*.pt"))
            if files:
                assert len(files) == 1
                files[0].write_bytes(b"damaged retained best")
    instrument(monkeypatch,corrupt)
    with pytest.raises(ValueError, match="digest or size"):
        trainer.run_experiment(cfg)
    state,attempt,rows,progress,metrics = snapshot(repository(tmp_path))
    assert state == attempt == "FAILED" and rows == ["COMMITTED","PREPARING"]
    assert progress[:2] == (1,1) and progress[2] == progress[3] and metrics == 6


@pytest.mark.parametrize("change", ["schema","rng","scaler","groups","model"])
def test_invalid_schema2_components(tmp_path,monkeypatch,change):
    from prometheus.engine.publication import validate
    result = trainer.run_experiment(small_config(tmp_path))
    payload = Checkpoints(repository(tmp_path)).resolve(result["memory"]["run"],"latest")
    if change == "schema":
        payload["schema_version"] = True
    elif change == "rng":
        payload["random_state"]["validation_loader"] = torch.empty(0,dtype=torch.uint8)
    elif change == "scaler":
        payload["amp_scaler"] = {"status":"enabled"}
    elif change == "groups":
        payload["optimizer_spec"]["groups"] = []
    else:
        key = next(iter(payload["model"]))
        payload["model"][key] = torch.empty(0)
    with pytest.raises(ValueError):
        validate(payload,payload["publication"])
