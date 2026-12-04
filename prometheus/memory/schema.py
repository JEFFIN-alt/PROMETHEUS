"""Ordered SQLite migration statements. Applied statements are immutable."""
from hashlib import sha256

from .checkpoint_schema import PUBLICATION


IDENTITIES = {"dataset": "datasets", "split": "splits", "source": "source_snapshots",
              "experiment": "experiments", "execution": "execution_manifests",
              "resume": "resume_contracts"}
DIGEST = "length(id)=64 AND id NOT GLOB '*[^0-9a-f]*'"
STATES = "('PENDING','RUNNING','INTERRUPTING','INTERRUPTED','FAILED','COMPLETED','CANCELLED')"


def identity_table(table, links=""):
    return (f"CREATE TABLE {table}(id TEXT NOT NULL PRIMARY KEY CHECK({DIGEST}), "
            f"canonical BLOB NOT NULL CHECK(typeof(canonical)='blob'){links})")


FOUNDATION = (
    "CREATE TABLE schema_migrations(version INTEGER PRIMARY KEY, name TEXT NOT NULL, "
    "checksum TEXT NOT NULL, applied_at_us INTEGER NOT NULL, application_version TEXT NOT NULL)",
    identity_table("datasets"),
    identity_table("splits", ", dataset_id TEXT NOT NULL REFERENCES datasets"),
    identity_table("source_snapshots"),
    identity_table("execution_manifests"),
    identity_table("experiments", ", dataset_id TEXT NOT NULL REFERENCES datasets, "
                   "split_id TEXT NOT NULL REFERENCES splits, first_source_id TEXT NOT NULL REFERENCES source_snapshots"),
    identity_table("resume_contracts", ", experiment_id TEXT NOT NULL REFERENCES experiments"),
    f"""CREATE TABLE runs(id TEXT PRIMARY KEY NOT NULL, experiment_id TEXT NOT NULL REFERENCES experiments,
        repetition TEXT NOT NULL, reason TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN {STATES}),
        revision INTEGER NOT NULL DEFAULT 0 CHECK(revision>=0),
        generation INTEGER NOT NULL DEFAULT 0 CHECK(generation>=0),
        resume_id TEXT NOT NULL REFERENCES resume_contracts,
        created_at_us INTEGER NOT NULL, UNIQUE(experiment_id,repetition))""",
    """CREATE TABLE attempts(id TEXT PRIMARY KEY NOT NULL, run_id TEXT NOT NULL REFERENCES runs,
        generation INTEGER NOT NULL CHECK(generation>0), owner TEXT UNIQUE NOT NULL,
        execution_id TEXT NOT NULL REFERENCES execution_manifests, source_id TEXT NOT NULL REFERENCES source_snapshots,
        resume_id TEXT NOT NULL REFERENCES resume_contracts, artifact_key TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('RUNNING','INTERRUPTING','INTERRUPTED','COMPLETED','FAILED')),
        started_at_us INTEGER NOT NULL, ended_at_us INTEGER, result BLOB,
        UNIQUE(run_id,generation), UNIQUE(run_id,id))""",
    """CREATE UNIQUE INDEX one_live_attempt ON attempts(run_id) WHERE state IN ('RUNNING','INTERRUPTING')""",
    """CREATE TABLE events(id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs, attempt_id TEXT,
        revision INTEGER NOT NULL, from_state TEXT, to_state TEXT NOT NULL, reason TEXT NOT NULL,
        evidence BLOB NOT NULL, created_at_us INTEGER NOT NULL,
        FOREIGN KEY(run_id,attempt_id) REFERENCES attempts(run_id,id))""",
    "CREATE INDEX events_by_run ON events(run_id,id)",
    "CREATE INDEX runs_by_state ON runs(state)",
    "CREATE INDEX attempts_by_execution ON attempts(execution_id)",
)
# Block accidental in-place mutation of scientific evidence, including through a raw connection.
for table in (*IDENTITIES.values(), "events"):
    for operation in ("UPDATE", "DELETE"):
        FOUNDATION += (f"CREATE TRIGGER immutable_{table}_{operation} BEFORE {operation} ON {table} "
                       "BEGIN SELECT RAISE(ABORT,'immutable scientific record'); END",)

MIGRATIONS = ((1, "identity_registration_ownership", FOUNDATION),
              (2, "transactional_checkpoint_publication", PUBLICATION))


def checksum(statements):
    return sha256("\0".join(statements).encode()).hexdigest()
