import fcntl
import multiprocessing
from dataclasses import replace

import pytest

from prometheus.engine import trainer
from prometheus.engine.publication import Checkpoints
from prometheus.memory.repository import Registration
from prometheus.recovery import investigate, quarantine
from test_memory_engine import small_config
from test_publication import instrument, repository, snapshot
from test_publication_windows import dying_worker


def test_unowned_crashed_attempt_holds_and_preserves_evidence(tmp_path):
    proc = multiprocessing.get_context("spawn").Process(target=dying_worker, args=(tmp_path, "manifest_linked", 1))
    proc.start()
    try:
        proc.join(90)
        assert proc.exitcode == 79
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
    repo = repository(tmp_path)
    with repo.connection() as conn:
        row = conn.execute("SELECT r.id,a.id,r.generation,r.revision FROM runs r JOIN attempts a ON a.run_id=r.id").fetchone()
    before = snapshot(repo)
    args = (tmp_path / "memory", *row)
    assert investigate(*args)["disposition"] == "HOLD"
    assert investigate(*args)["disposition"] == "HOLD"
    with pytest.raises(ValueError, match="current ended"):
        quarantine(*args)
    assert snapshot(repo) == before
    with repo.connection() as conn:
        assert conn.execute("SELECT count(*) FROM events WHERE reason LIKE 'Unresolved worker%'").fetchone()[0] == 1


@pytest.mark.parametrize("stage", ["after_intent", "checkpoint_linked", "manifest_linked"])
def test_ended_attempt_quarantine(tmp_path, monkeypatch, stage):
    def fail(s):
        if s == stage:
            raise RuntimeError("publication interrupted")
    saved = instrument(monkeypatch, fail)
    with pytest.raises(RuntimeError, match="publication interrupted"):
        trainer.run_experiment(replace(small_config(tmp_path), epochs=2))
    repo = repository(tmp_path)
    owner = saved["owner"]
    with repo.connection() as con:
        revision = con.execute("SELECT revision FROM runs").fetchone()[0]
    args = (tmp_path / "memory", owner.run_id, owner.attempt_id, owner.generation, revision)
    before = snapshot(repo)
    def artifacts():
        return {p.name: p.read_bytes() for p in (tmp_path / "first").iterdir()
                if p.suffix == ".pt" or p.name.endswith(".manifest.json")}
    original = artifacts()
    with pytest.raises(ValueError, match="current ended"):
        quarantine(*args[:-2], owner.generation + 1, revision)
    with pytest.raises(ValueError, match="current ended"):
        quarantine(*args[:-1], revision + 1)
    with (tmp_path / "memory" / (owner.run_id + ".lock")).open("a") as locked:
        fcntl.flock(locked, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            quarantine(*args)
    assert snapshot(repo) == before
    records = quarantine(*args)
    assert len(records) == 1 and quarantine(*args) == records
    assert snapshot(repo) == (*before[:2], ["ABORTED"], *before[3:])
    assert artifacts() == original
    with pytest.raises(ValueError, match="no committed receipt"):
        Checkpoints(repo).open(records[0]["checkpoint"])
    with repo.connection() as con:
        assert con.execute("SELECT COUNT(*) FROM events WHERE reason='abandoned publication quarantined'").fetchone()[0] == 1
    with pytest.raises(ValueError, match="Fresh retry blocked"):
        repo.request(Registration(owner.run_id, "FAILED", revision, "", False), "PENDING", "retry")
