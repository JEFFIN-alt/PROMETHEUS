from dataclasses import replace
import json

import pytest

from prometheus.config import PROJECT_ROOT
from prometheus.engine import trainer
from prometheus.engine.publication import ArtifactIntegrityError, Checkpoints
from test_memory_engine import small_config
from test_publication import repository


@pytest.mark.parametrize("damage", ["missing", "digest", "ledger"])
def test_paused_recovery_integrity_disposition(tmp_path, damage):
    cfg = replace(small_config(tmp_path), epochs=3)
    result = trainer.run_experiment(cfg, pause_after_epoch=1)
    run = result["memory"]["run"]
    repo = repository(tmp_path)
    ck = Checkpoints(repo)
    checkpoint = ck.records.progress(run)["latest"]
    row = ck.records.record(checkpoint)
    if damage == "ledger":
        with repo.transaction() as con:
            evidence = json.loads(con.execute("SELECT result FROM attempts").fetchone()[0])
            evidence["pause_budget"]["start_ns"] += 1
            con.execute("UPDATE attempts SET result=?", (json.dumps(evidence).encode(),))
    else:
        path = PROJECT_ROOT / row["artifact_key"]
        if damage == "missing":
            path.unlink()
        else:
            with path.open("r+b") as stream:
                first = stream.read(1)
                stream.seek(0)
                stream.write(bytes([first[0] ^ 1]))
    with pytest.raises(ValueError if damage == "ledger" else ArtifactIntegrityError):
        trainer.run_experiment(replace(cfg, output_dir=str(tmp_path / "resume")), resume_run=run)
    assert ck.records.progress(run)["latest"] == checkpoint
    with repo.connection() as con:
        assert con.execute("SELECT count(*) FROM attempts").fetchone()[0] == 1
        state = con.execute("SELECT state FROM runs").fetchone()[0]
        assert state == ("INTERRUPTED" if damage == "ledger" else "FAILED")
        if damage != "ledger":
            event = con.execute("SELECT evidence FROM events WHERE reason='FAILED_INTEGRITY'").fetchone()
            assert json.loads(event[0])["elapsed_upper_ns_including_downtime"] > 0
    if damage != "ledger":
        with pytest.raises(ValueError, match="quarantined"):
            ck.open(checkpoint)
    with pytest.raises(ValueError, match="HOLD"):
        trainer.run_experiment(replace(cfg, output_dir=str(tmp_path / "another")),
                               repetition="new", repetition_reason="test shared-store interlock")


def test_pause_successor_limit(tmp_path):
    cfg = replace(small_config(tmp_path), epochs=4)
    run = trainer.run_experiment(cfg, pause_after_epoch=1)["memory"]["run"]
    for epoch in (2, 3):
        trainer.run_experiment(replace(cfg, output_dir=str(tmp_path / f"p{epoch}")),
                               pause_after_epoch=epoch, resume_run=run)
    with pytest.raises(ValueError, match="successor limit"):
        trainer.run_experiment(replace(cfg, output_dir=str(tmp_path / "blocked")), resume_run=run)
    with repository(tmp_path).connection() as con:
        assert con.execute("SELECT count(*) FROM attempts").fetchone()[0] == 3
