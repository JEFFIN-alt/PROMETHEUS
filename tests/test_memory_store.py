from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import sqlite3
from threading import Barrier
import time

import pytest

from prometheus.memory.canonical import Record
from prometheus.memory.database import Database
from prometheus.memory.repository import SQLiteExperimentStore
from prometheus.memory.schema import MIGRATIONS
from test_memory_identity import make_ids


@pytest.fixture
def repo(tmp_path):
    return SQLiteExperimentStore(tmp_path / "memory.sqlite3")


def select(repo, query, args=()):
    with repo.connection() as conn:
        return [tuple(row) for row in conn.execute(query, args)]


def test_reopen_schema_and_pragmas(repo):
    fresh = SQLiteExperimentStore(repo.path)
    assert select(fresh, "PRAGMA user_version") == [(2,)]
    assert select(fresh, "PRAGMA foreign_keys") == [(1,)]
    assert select(fresh, "PRAGMA synchronous") == [(3,)]
    assert select(fresh, "PRAGMA busy_timeout") == [(5000,)]
    assert select(fresh, "PRAGMA journal_mode") == [("delete",)]
    assert len(select(fresh, "SELECT * FROM schema_migrations")) == 2
    assert not list(repo.path.parent.glob("*.bak"))


def test_migrations_backup_rollback_and_restore(repo, tmp_path):
    ids = make_ids()
    first = repo.register(ids)
    migration = (3, "example", ("CREATE TABLE demonstration(id INTEGER)",))
    with pytest.raises(ValueError, match="ordered"):
        repo.migrate((migration,))
    with pytest.raises(sqlite3.OperationalError):
        repo.migrate((*MIGRATIONS, (3, "bad", (*migration[2], "INVALID STATEMENT"))))
    assert select(repo, "PRAGMA user_version") == [(2,)]
    assert not select(repo, "SELECT name FROM sqlite_master WHERE name='demonstration'")
    assert len(select(repo, "SELECT * FROM schema_migrations")) == 2
    backups = list(tmp_path.glob("*.bak"))
    assert len(backups) == 1
    restored = tmp_path / "restored.sqlite3"
    Database.copy_verified(backups[0], restored)
    assert SQLiteExperimentStore(restored).register(ids).run_id == first.run_id
    with pytest.raises(FileExistsError):
        Database.copy_verified(backups[0], restored)
    old_worker = SQLiteExperimentStore(repo.path)
    repo.migrate((*MIGRATIONS, migration))
    with pytest.raises(ValueError, match="changed since initialization"):
        old_worker.register(ids)
    assert select(repo, "PRAGMA user_version") == [(3,)]
    assert select(repo, "SELECT name FROM sqlite_master WHERE name='demonstration'")
    with pytest.raises(ValueError, match="newer"):
        SQLiteExperimentStore(repo.path)


def test_migration_checksum_and_unrecognized_db(repo, tmp_path):
    with repo.transaction() as conn:
        conn.execute("UPDATE schema_migrations SET checksum='broken'")
    with pytest.raises(ValueError, match="checksum"):
        Database(repo.path)
    other = tmp_path / "unrelated.db"
    with sqlite3.connect(other) as con:
        con.execute("CREATE TABLE keep_this(id INTEGER)")
    with pytest.raises(ValueError, match="Unrecognized"):
        Database(other)


def test_database_constraints_and_rollback(repo):
    ids = make_ids()
    reg = repo.register(ids)
    with pytest.raises(sqlite3.IntegrityError):
        with repo.transaction() as con:
            con.execute("UPDATE runs SET reason='rolled back'")
            con.execute("UPDATE runs SET experiment_id='nonexistent'")
    assert select(repo, "SELECT reason FROM runs") == [("ordinary registration",)]
    with repo.transaction() as con:
        row = list(con.execute("SELECT * FROM runs").fetchone())
    row[0] = "another-run"
    with pytest.raises(sqlite3.IntegrityError):
        with repo.transaction() as con:
            con.execute("INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?)", row)
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        with repo.transaction() as con:
            con.execute("UPDATE experiments SET canonical=x'00'")
    assert repo.register(ids).run_id == reg.run_id


def test_bounded_busy_and_reopen(repo):
    other = SQLiteExperimentStore(repo.path, timeout_ms=75)
    with repo.transaction():
        before = time.monotonic()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            other.register(make_ids())
        assert time.monotonic() - before < 2
    assert other.register(make_ids()).created


def test_registration_and_repetition_reasons(repo):
    ids = make_ids()
    first = repo.register(ids)
    assert first.created and first.state == "PENDING"
    again = repo.register(ids)
    assert not again.created and again.run_id == first.run_id
    repeat = repo.register(ids, "r2", "independent trial")
    assert repeat.created and repeat.run_id != first.run_id
    assert select(repo, "SELECT COUNT(*) FROM experiments") == [(1,)]
    assert select(repo, "SELECT reason FROM runs WHERE id=?", (repeat.run_id,)) == [("independent trial",)]
    for repetition, reason in (("r2", "other reason"), ("x", ""), (None,"why"), ("default","why")):
        with pytest.raises(ValueError):
            repo.register(ids, repetition, reason)
    invalid = replace(ids, dataset=replace(ids.dataset, encoded=Record.make("dataset", {"other": 1}).encoded))
    with pytest.raises(ValueError, match="Conflicting"):
        repo.register(invalid)
    inconsistent = replace(ids, split=Record.make("split", {"dataset": "different"}))
    with pytest.raises(ValueError, match="Inconsistent"):
        repo.register(inconsistent)


def test_competing_registrations_and_owners(repo):
    second = SQLiteExperimentStore(repo.path)
    ids = make_ids()
    barrier = Barrier(2)
    def register(store):
        barrier.wait(timeout=5)
        return store.register(ids)
    with ThreadPoolExecutor(2) as pool:
        registrations = list(pool.map(register, (repo, second)))
    assert sorted(r.created for r in registrations) == [False, True]
    assert registrations[0].run_id == registrations[1].run_id
    def claim(store):
        barrier.wait(timeout=5)
        try:
            return store.claim(registrations[0], ids, "experiments/worker")
        except ValueError as error:
            assert "rejected" in str(error)
    with ThreadPoolExecutor(2) as pool:
        owners = [o for o in pool.map(claim, (repo, second)) if o]
    assert len(owners) == 1
    assert select(repo, "SELECT state,generation FROM runs") == [("RUNNING", 1)]
    assert len(select(repo, "SELECT id FROM attempts")) == 1
    assert "RUNNING" in repo.register(ids).reason


def test_fence_retry_and_fail_closed_reuse(repo):
    ids = make_ids()
    registration = repo.register(ids)
    owner = repo.claim(registration, ids, "experiments/first")
    with pytest.raises(ValueError):
        repo.finish(replace(owner, token="wrong"), "FAILED", "denied", {})
    with pytest.raises(ValueError):
        repo.finish(owner, "INTERRUPTED", "illegal", {})
    repo.finish(owner, "FAILED", "injected", {"exception_type": "ValueError"})
    failed = repo.register(ids)
    assert failed.state == "FAILED"
    repo.request(failed, "PENDING", "authorized retry")
    with pytest.raises(ValueError, match="Stale"):
        repo.request(failed, "PENDING", "repeat stale request")
    new = repo.claim(repo.register(ids), ids, "experiments/second")
    assert owner.run_id == new.run_id
    assert new.generation == 2 and new.attempt_id != owner.attempt_id and new.token != owner.token
    with pytest.raises(ValueError, match="stale"):
        repo.finish(owner, "COMPLETED", "late", {})
    with pytest.raises(ValueError, match="final checkpoint"):
        repo.finish(new, "COMPLETED", "finished", {"history": []})
    repo.finish(new, "FAILED", "second failure", {"generation": 2})
    states = select(repo, "SELECT state,result FROM attempts ORDER BY generation")
    assert states == [("FAILED", b'{"exception_type":"ValueError"}'), ("FAILED", b'{"generation":2}')]
    duplicate = repo.register(ids)
    assert "FAILED" in duplicate.reason
    with pytest.raises(ValueError):
        repo.claim(duplicate, ids, "experiments/third")
    assert select(repo, "SELECT reason FROM events WHERE id=(SELECT MAX(id) FROM events)") == [(duplicate.reason,)]


def test_incompatible_execution_and_interrupt(repo):
    ids = make_ids()
    reg = repo.register(ids)
    runtime = dict(ids.execution.payload()["compatibility"], device="other_device")
    different = make_ids(runtime=runtime)
    assert repo.register(different).reason == "incompatible execution"
    with pytest.raises(ValueError):
        repo.claim(reg, different, "runs/x")
    owner = repo.claim(reg, ids, "runs/x")
    repo.finish(owner, "INTERRUPTING", "operator", {})
    repo.finish(owner, "INTERRUPTED", "operator", {})
    assert repo.register(ids).state == "INTERRUPTED"
    with pytest.raises(ValueError):
        repo.claim(repo.register(ids), ids, "runs/y")
    other = repo.register(different, "r2", "hardware comparison")
    repo.request(other, "CANCELLED", "withdrawn")
    assert repo.register(different, "r2", "hardware comparison").state == "CANCELLED"
    assert select(repo, "SELECT COUNT(*) FROM attempts") == [(1,)]
