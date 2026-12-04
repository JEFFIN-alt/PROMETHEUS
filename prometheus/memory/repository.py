"""Database-neutral registration outcomes and fenced lifecycle operations."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import PurePosixPath
from typing import Protocol
from uuid import uuid4

from .canonical import canonical
from .database import Database, now_us
from .schema import IDENTITIES


@dataclass(frozen=True)
class Registration:
    run_id: str
    state: str
    revision: int
    reason: str
    created: bool


@dataclass(frozen=True)
class Owner:
    run_id: str
    attempt_id: str
    token: str
    generation: int


class ExperimentRepository(Protocol):
    def register(self, ids, repetition=None, reason=None) -> Registration: ...
    def claim(self, registration, ids, artifact_key) -> Owner: ...
    def finish(self, owner, state, reason, evidence) -> None: ...


def _event(conn, run, attempt, revision, before, after, reason, evidence=None):
    conn.execute("INSERT INTO events(run_id,attempt_id,revision,from_state,to_state,reason,evidence,"
                 "created_at_us) VALUES(?,?,?,?,?,?,?,?)",
                 (run, attempt, revision, before, after, reason, canonical(evidence or {}), now_us()))


def _put(conn, record, *links):
    table = IDENTITIES[record.domain]
    values = (record.digest, record.encoded, *links)
    params = ",".join("?" for _ in values)
    conn.execute(f"INSERT INTO {table} VALUES({params}) ON CONFLICT(id) DO NOTHING", values)
    row = conn.execute(f"SELECT canonical FROM {table} WHERE id=?", (record.digest,)).fetchone()
    if row[0] != record.encoded:
        raise ValueError(f"Conflicting immutable {record.domain} evidence")


class SQLiteExperimentStore(Database):
    def live_attempts(self):
        with self.connection() as conn:
            rows = conn.execute("""SELECT r.id AS run,a.id AS attempt,r.generation,r.revision,e.evidence,
                r.state AS lifecycle,a.state AS worker FROM runs r LEFT JOIN attempts a
                ON a.run_id=r.id AND a.generation=r.generation LEFT JOIN events e
                ON e.run_id=r.id AND e.attempt_id=a.id AND e.reason='claimed'
                WHERE r.state IN ('RUNNING','INTERRUPTING')""").fetchall()
            if (len({r["run"] for r in rows}) != len(rows)
                    or any(r["evidence"] is None or r["lifecycle"] != r["worker"] for r in rows)
                    or conn.execute("""SELECT 1 FROM attempts a JOIN runs r ON r.id=a.run_id
                        WHERE a.state IN ('RUNNING','INTERRUPTING')
                        AND (a.state!=r.state OR a.generation!=r.generation)""").fetchone()):
                self.hold_dispatch("Inconsistent live ownership ledger")
                raise ValueError("HOLD: inconsistent live ownership ledger")
            return rows

    def gpu_scope_owner(self, output, token):
        with self.connection() as conn:
            rows = conn.execute("""SELECT a.run_id,a.id,e.evidence FROM attempts a JOIN events e
                ON e.attempt_id=a.id AND e.run_id=a.run_id AND e.reason='claimed'
                WHERE a.artifact_key=?""", (output,)).fetchall()
            matches = [(r[0], r[1]) for r in rows if json.loads(r[2]).get("gpu_reservation") == token]
            if len(matches) != 1:
                raise ValueError("HOLD: no unique registered scope owner")
            return matches[0]

    def charge_gpu_closeout(self, run, attempt, token, upper_ns):
        """Charge a witnessed process scope once, fencing any unfinished attempt."""
        with self.transaction() as conn:
            row = conn.execute("""SELECT r.state,r.revision,r.generation,a.state AS worker,e.evidence
                FROM runs r JOIN attempts a ON a.run_id=r.id AND a.generation=r.generation
                JOIN events e ON e.run_id=r.id AND e.attempt_id=a.id AND e.reason='claimed'
                WHERE r.id=? AND a.id=?""", (run, attempt)).fetchone()
            if row is None or json.loads(row["evidence"]).get("gpu_reservation") != token:
                raise ValueError("HOLD: stale GPU scope")
            charge = {"reservation": token, "elapsed_upper_ns": upper_ns}
            existing = conn.execute("SELECT evidence FROM events WHERE attempt_id=? AND reason='GPU crash closeout'",
                                    (attempt,)).fetchone()
            if existing:
                if existing[0] != canonical(charge):
                    raise ValueError("HOLD: conflicting GPU charge")
                return row["generation"], row["revision"], row["state"]
            state, revision = row["state"], row["revision"]
            if state != row["worker"]:
                raise ValueError("HOLD: inconsistent GPU owner lifecycle")
            if state in ("RUNNING", "INTERRUPTING"):
                state, revision = "FAILED", revision + 1
                conn.execute("UPDATE attempts SET state=?,ended_at_us=?,result=? WHERE id=?",
                             (state, now_us(), canonical(charge), attempt))
                conn.execute("UPDATE runs SET state=?,revision=? WHERE id=?", (state, revision, run))
            _event(conn, run, attempt, revision, row["state"], state, "GPU crash closeout", charge)
            return row["generation"], revision, state

    def investigate_unowned(self, run, attempt, generation, revision):
        with self.transaction() as conn:
            row = conn.execute("""SELECT r.state FROM runs r JOIN attempts a ON a.run_id=r.id
                AND a.state=r.state AND a.generation=r.generation WHERE r.id=? AND a.id=?
                AND r.generation=? AND r.revision=? AND r.state IN ('RUNNING','INTERRUPTING')""",
                (run, attempt, generation, revision)).fetchone()
            if row is None:
                raise ValueError("Stale or terminal investigation request")
            reason = "Unresolved worker scope or interrupted expenditure"
            self.hold_dispatch(reason)
            if not conn.execute("SELECT 1 FROM events WHERE attempt_id=? AND reason=? AND revision=?",
                                (attempt, reason, revision)).fetchone():
                _event(conn, run, attempt, revision, row["state"], row["state"], reason,
                       {"disposition": "HOLD", "generation": generation})
            return {"run": run, "attempt": attempt, "disposition": "HOLD", "reason": reason}

    @contextmanager
    def hold_lock(self):
        fd = os.open(str(self.path) + ".hold-lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def hold_dispatch(self, reason, *, scope=None):
        """Admission interlock remains readable even if SQLite is unavailable."""
        with self.hold_lock():
            self._hold_dispatch(reason, scope)

    def _hold_dispatch(self, reason, scope):
        marker = self.path.with_name(self.path.name + ".recovery-hold")
        try:
            fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except FileExistsError:
            # Coalescing unrelated holds would make later clearance ambiguous.
            from ..gpu_scope import read_bytes, persist
            present = json.loads(read_bytes(marker))
            if present.get("scope") != scope or present.get("reason") != reason:
                persist(marker.with_suffix(".multiple-holds"), {"requires_review": True})
            return
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical({"reason": reason, "time_us": now_us(), "scope": scope}))
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(marker.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def fail_paused_integrity(self, run, parent, checkpoint, upper_ns):
        with self.transaction() as conn:
            row = conn.execute("""SELECT r.revision, a.generation FROM runs r JOIN attempts a
                ON a.run_id=r.id AND a.generation=r.generation JOIN run_checkpoint_progress p
                ON p.run_id=r.id JOIN checkpoint_publications c ON c.run_id=r.id
                AND c.id IN (p.latest,p.best) WHERE r.id=? AND a.id=? AND r.state='INTERRUPTED'
                AND a.state='INTERRUPTED' AND c.id=? AND c.state='COMMITTED'""",
                (run, parent, checkpoint)).fetchone()
            if row is None:
                raise ValueError("Integrity disposition conflicts with authoritative progress")
            # Keep the original attempt result, receipt and progress pointers intact.
            conn.execute("UPDATE runs SET state='FAILED',revision=revision+1 WHERE id=?", (run,))
            _event(conn, run, parent, row["revision"]+1, "INTERRUPTED", "FAILED", "FAILED_INTEGRITY",
                   {"quarantined_checkpoint": checkpoint, "generation": row["generation"],
                    "elapsed_upper_ns_including_downtime": upper_ns})

    def register(self, ids, repetition=None, reason=None, *, expected_run=None):
        ids.validate()  # Hashing and serialization precede the write transaction.
        if repetition is None and reason is None:
            repetition, reason = "default", "ordinary registration"
        elif (not isinstance(repetition, str) or not repetition.strip() or repetition == "default"
              or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("Explicit repetition requires a distinct ID and a reason")
        with self.transaction() as conn:
            _put(conn, ids.dataset)
            _put(conn, ids.split, ids.dataset.digest)
            _put(conn, ids.source)
            _put(conn, ids.execution)
            _put(conn, ids.experiment, ids.dataset.digest, ids.split.digest, ids.source.digest)
            _put(conn, ids.resume, ids.experiment.digest)
            candidate = uuid4().hex
            conn.execute("INSERT INTO runs(id,experiment_id,repetition,reason,state,resume_id,created_at_us) "
                         "VALUES(?,?,?,?,'PENDING',?,?) ON CONFLICT(experiment_id,repetition) DO NOTHING",
                         (candidate, ids.experiment.digest, repetition, reason, ids.resume.digest, now_us()))
            row = conn.execute("SELECT * FROM runs WHERE experiment_id=? AND repetition=?",
                               (ids.experiment.digest, repetition)).fetchone()
            if expected_run is not None and (row["id"] != expected_run or row["resume_id"] != ids.resume.digest):
                raise ValueError("Requested run has a different experiment or resume identity")
            if row["reason"] != reason:
                raise ValueError("Repetition ID already has a different reason")
            state, revision = row["state"], row["revision"]
            created = row["id"] == candidate
            if row["resume_id"] != ids.resume.digest:
                decision = "incompatible execution"
            elif state == "COMPLETED":
                published = conn.execute("SELECT latest FROM run_checkpoint_progress WHERE run_id=?",
                                         (row["id"],)).fetchone()
                decision = ("completed checkpoint; automatic result reuse is disabled"
                            if published and published[0] else "completed artifacts lack verified integrity")
            elif state == "PENDING":
                decision = "claimable"
            else:
                decision = f"existing run is {state}"
            _event(conn, row["id"], None, revision, None if created else state, state,
                   "registered" if created else decision, {"execution": ids.execution.digest,
                   "source": ids.source.digest, "resume": ids.resume.digest})
            return Registration(row["id"], state, revision, decision, created)

    def claim(self, registration, ids, artifact_key, *, paused_parent=None, gpu_scope=None):
        ids.validate()
        path = PurePosixPath(artifact_key)
        if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in artifact_key:
            raise ValueError("Expected a relative artifact key")
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id=?", (registration.run_id,)).fetchone()
            if any(os.path.lexists(self.path.with_name(self.path.name + suffix))
                   for suffix in (".recovery-hold", ".database-hold")):
                raise ValueError("HOLD: recovery integrity or accounting review required")
            before = "INTERRUPTED" if paused_parent is not None else "PENDING"
            if (row is None or row["state"] != before or row["revision"] != registration.revision
                    or row["resume_id"] != ids.resume.digest or row["experiment_id"] != ids.experiment.digest):
                raise ValueError("Ownership claim rejected: incompatible, stale or active run")
            if paused_parent is not None:
                parent, checkpoint = paused_parent
                valid = conn.execute("""SELECT 1 FROM attempts a JOIN run_checkpoint_progress p
                    ON a.run_id=p.run_id WHERE a.id=? AND a.run_id=? AND a.generation=?
                    AND a.state='INTERRUPTED' AND p.latest=? AND a.ended_at_us IS NOT NULL
                    AND EXISTS(SELECT 1 FROM events e WHERE e.attempt_id=a.id
                               AND e.to_state='INTERRUPTED' AND e.reason='operator_pause')
                    AND NOT EXISTS(SELECT 1 FROM checkpoint_publications c
                        WHERE c.run_id=a.run_id AND c.state!='COMMITTED')""",
                    (parent, row["id"], row["generation"], checkpoint)).fetchone()
                if not valid or row["generation"] >= 3:
                    raise ValueError("Paused predecessor, checkpoint or successor limit rejected")
            owner = Owner(row["id"], uuid4().hex, uuid4().hex, row["generation"] + 1)
            conn.execute("UPDATE runs SET state='RUNNING',generation=?,revision=revision+1 WHERE id=?",
                         (owner.generation, owner.run_id))
            conn.execute("INSERT INTO attempts(id,run_id,generation,owner,execution_id,source_id,resume_id,"
                         "artifact_key,state,started_at_us) VALUES(?,?,?,?,?,?,?,?,'RUNNING',?)",
                         (owner.attempt_id, owner.run_id, owner.generation, owner.token, ids.execution.digest,
                          ids.source.digest, ids.resume.digest, artifact_key, now_us()))
            conn.execute("INSERT OR IGNORE INTO run_checkpoint_progress(run_id) VALUES(?)", (owner.run_id,))
            _event(conn, owner.run_id, owner.attempt_id, row["revision"]+1, before, "RUNNING", "claimed",
                   {"paused_parent": parent, "checkpoint": checkpoint} if paused_parent else
                   {"gpu_reservation": gpu_scope} if gpu_scope else {})
            return owner

    def paused_attempt(self, run):
        with self.connection() as conn:
            row = conn.execute("""SELECT a.id, a.result, e.evidence FROM attempts a JOIN runs r
                ON a.run_id=r.id AND a.generation=r.generation JOIN events e ON e.run_id=r.id
                AND e.attempt_id=a.id AND e.revision=r.revision AND e.to_state='INTERRUPTED'
                AND e.reason='operator_pause' WHERE r.id=? AND r.state='INTERRUPTED'
                AND a.state='INTERRUPTED' AND a.ended_at_us IS NOT NULL""", (run,)).fetchone()
            if row is None:
                raise ValueError("No ended paused attempt")
            evidence = json.loads(row["result"])
            if row["evidence"] != canonical({"pause_budget": evidence.get("pause_budget")}):
                self.hold_dispatch("Inconsistent paused attempt budget evidence")
                raise ValueError("HOLD: inconsistent paused attempt budget evidence")
            return row["id"], row["result"]

    def finish(self, owner, state, reason, evidence):
        transitions = {"RUNNING": {"FAILED", "COMPLETED", "INTERRUPTING"},
                       "INTERRUPTING": {"INTERRUPTED", "FAILED"}}
        encoded = canonical(evidence)
        with self.transaction() as conn:
            row = conn.execute("SELECT r.state,r.revision FROM runs r JOIN attempts a ON a.run_id=r.id "
                               "AND a.generation=r.generation AND a.state=r.state WHERE r.id=? AND a.id=? "
                               "AND a.owner=? AND a.generation=?",
                               (owner.run_id, owner.attempt_id, owner.token, owner.generation)).fetchone()
            if row is None or state not in transitions.get(row["state"], ()):
                raise ValueError("Illegal transition or stale owner")
            if state == "COMPLETED":
                raise ValueError("Completion requires verified final checkpoint publication")
            ended = None if state == "INTERRUPTING" else now_us()
            conn.execute("UPDATE attempts SET state=?,ended_at_us=?,result=? WHERE id=?",
                         (state, ended, encoded, owner.attempt_id))
            conn.execute("UPDATE runs SET state=?,revision=revision+1 WHERE id=?", (state, owner.run_id))
            _event(conn, owner.run_id, owner.attempt_id, row["revision"]+1, row["state"], state, reason,
                   {"pause_budget": evidence["pause_budget"]} if state == "INTERRUPTED"
                   and reason == "operator_pause" else None)

    def request(self, registration, state, reason):
        """Explicit administrator action. Retrying a failed run preserves all attempts."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Transition requires a reason")
        before = {"PENDING": "FAILED", "CANCELLED": "PENDING"}.get(state)
        if before is None:
            raise ValueError("Illegal administrative transition")
        with self.transaction() as conn:
            if state == "PENDING" and conn.execute(
                    "SELECT 1 FROM events WHERE run_id=? AND reason='GPU crash closeout'",
                    (registration.run_id,)).fetchone():
                raise ValueError("Fresh retry blocked by charged GPU interruption")
            if state == "PENDING" and conn.execute(
                    "SELECT 1 FROM checkpoint_publications WHERE run_id=?",
                    (registration.run_id,)).fetchone():
                raise ValueError("Fresh retry blocked by existing checkpoint publication")
            changed = conn.execute("UPDATE runs SET state=?,revision=revision+1 WHERE id=? AND revision=? AND state=?",
                                   (state, registration.run_id, registration.revision, before))
            if changed.rowcount != 1:
                raise ValueError("Stale or illegal transition")
            _event(conn, registration.run_id, None, registration.revision+1, before, state, reason)
