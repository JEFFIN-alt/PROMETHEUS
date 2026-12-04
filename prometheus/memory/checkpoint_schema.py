"""Migration 2. No backfill or provenance claims for historical attempts."""

def digest(column):
    return f"length({column})=64 AND {column} NOT GLOB '*[^0-9a-f]*'"

PUBLICATION = (
    f"""CREATE TABLE checkpoint_publications(
        id TEXT PRIMARY KEY NOT NULL, operation_id TEXT NOT NULL UNIQUE,
        run_id TEXT NOT NULL, attempt_id TEXT NOT NULL, fence INTEGER NOT NULL CHECK(fence>0),
        revision INTEGER NOT NULL CHECK(revision>=0), epoch INTEGER NOT NULL CHECK(epoch=revision+1),
        step INTEGER NOT NULL CHECK(step>0), parent TEXT, intent BLOB NOT NULL,
        intent_hash TEXT NOT NULL CHECK({digest("intent_hash")}),
        artifact_key TEXT NOT NULL UNIQUE, manifest_key TEXT NOT NULL UNIQUE,
        schema_version INTEGER NOT NULL CHECK(schema_version=2),
        manifest_version INTEGER NOT NULL CHECK(manifest_version=1),
        state TEXT NOT NULL CHECK(state IN ('PREPARING','COMMITTED','ABORTED')),
        artifact_hash TEXT, artifact_size INTEGER, manifest_hash TEXT, manifest_size INTEGER,
        created_at_us INTEGER NOT NULL, committed_at_us INTEGER,
        FOREIGN KEY(run_id,attempt_id) REFERENCES attempts(run_id,id),
        UNIQUE(run_id,id), FOREIGN KEY(run_id,parent) REFERENCES checkpoint_publications(run_id,id),
        UNIQUE(run_id,attempt_id,epoch),
        CHECK((epoch=1 AND parent IS NULL) OR (epoch>1 AND parent IS NOT NULL)),
        CHECK((state='COMMITTED' AND committed_at_us IS NOT NULL AND artifact_hash IS NOT NULL
        AND manifest_hash IS NOT NULL AND {digest("artifact_hash")} AND {digest("manifest_hash")}
        AND artifact_size IS NOT NULL AND artifact_size>0 AND manifest_size IS NOT NULL AND manifest_size>0)
        OR (state!='COMMITTED' AND artifact_hash IS NULL AND manifest_hash IS NULL
        AND artifact_size IS NULL AND manifest_size IS NULL AND committed_at_us IS NULL)))""",
    "CREATE UNIQUE INDEX committed_epoch ON checkpoint_publications(run_id,epoch) WHERE state='COMMITTED'",
    "CREATE INDEX checkpoint_parent ON checkpoint_publications(run_id,parent)",
    """CREATE TABLE run_checkpoint_progress(
        run_id TEXT PRIMARY KEY NOT NULL REFERENCES runs, revision INTEGER NOT NULL DEFAULT 0,
        epoch INTEGER NOT NULL DEFAULT 0 CHECK(epoch=revision AND epoch>=0),
        step INTEGER NOT NULL DEFAULT 0, latest TEXT, best TEXT, best_value REAL, selection BLOB,
        FOREIGN KEY(run_id,latest) REFERENCES checkpoint_publications(run_id,id),
        FOREIGN KEY(run_id,best) REFERENCES checkpoint_publications(run_id,id),
        CHECK((epoch=0 AND step=0 AND latest IS NULL AND best IS NULL AND selection IS NULL
        AND best_value IS NULL) OR (epoch>0 AND step>0 AND latest IS NOT NULL
        AND best IS NOT NULL AND best_value IS NOT NULL AND selection IS NOT NULL)))""",
    """CREATE TABLE checkpoint_metrics(checkpoint_id TEXT NOT NULL REFERENCES checkpoint_publications,
        partition TEXT NOT NULL, metric TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0),
        value REAL NOT NULL CHECK(abs(value)<=1.7976931348623157e308), unit TEXT NOT NULL,
        count INTEGER CHECK(count>0), seconds REAL CHECK(seconds>=0 AND seconds<=1.7976931348623157e308),
        PRIMARY KEY(checkpoint_id,partition,metric,version))""",
    """CREATE TRIGGER checkpoint_transition BEFORE UPDATE ON checkpoint_publications
        WHEN OLD.state!='PREPARING' OR NEW.state='PREPARING'
        BEGIN SELECT RAISE(ABORT,'immutable checkpoint'); END""",
    """CREATE TRIGGER checkpoint_identity BEFORE UPDATE OF id,operation_id,run_id,attempt_id,fence,
        revision,epoch,step,parent,intent,intent_hash,artifact_key,manifest_key,schema_version,
        manifest_version,created_at_us ON checkpoint_publications
        BEGIN SELECT RAISE(ABORT,'immutable checkpoint identity'); END""",
    """CREATE TRIGGER progress_guard BEFORE UPDATE ON run_checkpoint_progress
        WHEN NEW.revision!=OLD.revision+1 OR NEW.step<=OLD.step OR NEW.run_id!=OLD.run_id
        OR NOT EXISTS(SELECT 1 FROM checkpoint_publications WHERE run_id=NEW.run_id AND id=NEW.latest
        AND epoch=NEW.epoch AND step=NEW.step AND state='COMMITTED' AND parent IS OLD.latest)
        OR NOT EXISTS(SELECT 1 FROM checkpoint_publications WHERE run_id=NEW.run_id AND id=NEW.best
        AND state='COMMITTED' AND epoch<=NEW.epoch)
        BEGIN SELECT RAISE(ABORT,'invalid checkpoint progress'); END""",
    """CREATE TRIGGER progress_genesis BEFORE INSERT ON run_checkpoint_progress WHEN NEW.epoch!=0
        BEGIN SELECT RAISE(ABORT,'invalid genesis'); END""",
    """CREATE TRIGGER checkpoint_metric_insert BEFORE INSERT ON checkpoint_metrics
        WHEN (SELECT state FROM checkpoint_publications WHERE id=NEW.checkpoint_id)!='PREPARING'
        BEGIN SELECT RAISE(ABORT,'sealed checkpoint metrics'); END""",
)
for table, operations in (("checkpoint_publications", ["DELETE"]), ("run_checkpoint_progress", ["DELETE"]),
                          ("checkpoint_metrics", ["UPDATE", "DELETE"])):
    for operation in operations:
        PUBLICATION += (f"CREATE TRIGGER immutable_{table}_{operation} BEFORE {operation} ON {table} "
                        "BEGIN SELECT RAISE(ABORT,'immutable checkpoint evidence'); END",)
