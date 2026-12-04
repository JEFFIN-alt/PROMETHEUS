"""Local recovery operations for the existing experiment store."""
import argparse
import fcntl
import hashlib
import io
import json
import os
import re
import sqlite3
import stat
from contextlib import contextmanager

from .memory.publications import Publications, _attempt, _intent, verify_metric_rows, selection_value
from .memory.repository import _event
from .memory.canonical import canonical
from .memory.session import ResearchSession
from .config import PROJECT_ROOT
from .gpu_scope import inherited_slot, inspect_reservation, persist, read_bytes, receipt_path


@contextmanager
def locked_attempt(memory_root, run, attempt):
    if any(not re.fullmatch(r"[0-9a-f]{32}", value) for value in (run, attempt)):
        raise ValueError("Expected a registered run and attempt ID")
    session = ResearchSession(memory_root)
    database = session.root / "memory.sqlite3"
    if not database.is_file():
        raise ValueError("Expected an existing experiment store")
    fd = os.open(session.root / (run + ".lock"), os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Unexpected run lock identity")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield session.repository_factory(database)
    finally:
        os.close(fd)


def quarantine(memory_root, run, attempt, generation, revision):
    with locked_attempt(memory_root, run, attempt) as repo:
        return Publications(repo).quarantine_ended_attempt(run, attempt, generation, revision)


def investigate(memory_root, run, attempt, generation, revision):
    """An available flock cannot establish a crashed worker's residual cost or descendants."""
    with locked_attempt(memory_root, run, attempt) as repo:
        return repo.investigate_unowned(run, attempt, generation, revision)


def investigate_startup(session):
    """Inspect live claims on admission. A busy run lock belongs to an active investigation or worker."""
    # A worker can commit completion and still leave an unaccounted descendant.
    # Inspect the resource reservation even when SQLite has no live attempt.
    directory = PROJECT_ROOT / "experiments"
    try:
        raw = read_bytes(directory / ".gpu-training.lock")
    except FileNotFoundError:
        raw = b""
    if raw:
        try:
            reservation = json.loads(raw)
            bound_root = PROJECT_ROOT / reservation["memory_root"]
        except (ValueError, TypeError, KeyError) as error:
            raise RuntimeError("HOLD: GPU reservation has no verifiable store binding") from error
        if bound_root == session.root:
            if "PROMETHEUS_SLOT_FD" not in os.environ:
                decision = inspect_reservation(directory, io.BytesIO(raw))
                raise RuntimeError(f"HOLD: store GPU reservation {reservation.get('reservation')}: {decision}")
            inherited_slot(directory)
    database = session.root / "memory.sqlite3"
    damaged = database.with_name(database.name + ".database-hold")
    if os.path.lexists(damaged):
        raise ValueError("HOLD: database recovery needs an independent store audit")
    if not database.is_file():
        return
    try:
        repo = session.repository_factory(database)
        live = repo.live_attempts()
    except sqlite3.DatabaseError as error:
        code = getattr(error, "sqlite_errorcode", 0) & 255
        if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_IOERR):
            persist(damaged, {"reason": "authoritative database unavailable"})
        raise
    for row in live:
        try:
            with locked_attempt(session.root, row["run"], row["attempt"]) as locked:
                # The owner may have finished between the inventory and flock acquisition.
                current = [r for r in locked.live_attempts() if r["attempt"] == row["attempt"]]
                if not current:
                    continue
                token = json.loads(current[0]["evidence"]).get("gpu_reservation")
                if token:
                    raise RuntimeError(f"HOLD: interrupted GPU attempt requires witnessed closeout for {token}")
                locked.investigate_unowned(row["run"], row["attempt"], current[0]["generation"],
                                           current[0]["revision"])
                raise RuntimeError("HOLD: unresolved interrupted worker or resource expenditure")
        except BlockingIOError:
            continue


def clear_gpu(token, reason):
    if not reason.strip() or len(reason) > 500:
        raise ValueError("Explicit GPU clearance requires an operator reason of 1..500 characters")
    directory = PROJECT_ROOT / "experiments"
    audit = receipt_path(directory, token, "clearance")
    fd = os.open(directory / ".gpu-training.lock", os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r+b") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or directory != directory.resolve():
            raise ValueError("Unexpected GPU lock identity")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.fstat(fd).st_size == 0 and audit.exists():
            previous = json.loads(read_bytes(audit))
            if previous["reservation"] == token and previous["reason"] == reason:
                return previous
            raise ValueError("Conflicting prior GPU clearance")
        decision = inspect_reservation(directory, handle)
        if decision.get("reservation") != token or decision["state"] != "quiescent":
            raise ValueError("HOLD: named reservation has no matching quiescence and cost proof")
        handle.seek(0)
        record = json.load(handle)
        session = ResearchSession(record["memory_root"])
        database = session.root / "memory.sqlite3"
        if not database.is_file():
            raise ValueError("HOLD: missing authoritative store")
        repo = session.repository_factory(database)
        run, attempt = repo.gpu_scope_owner(record["output"], token)
        with locked_attempt(session.root, run, attempt) as repo:
            with repo.connection() as conn:
                if ([r[0] for r in conn.execute("PRAGMA integrity_check")] != ["ok"]
                        or conn.execute("PRAGMA foreign_key_check").fetchone()):
                    raise ValueError("HOLD: failed store integrity check")
            generation, revision, state = repo.charge_gpu_closeout(run, attempt, token, decision["upper_ns"])
            if state in ("FAILED", "INTERRUPTED"):
                Publications(repo).quarantine_ended_attempt(run, attempt, generation, revision)
            evidence = {**decision, "uid": os.getuid(), "reason": reason, "run": run, "attempt": attempt}
            persist(audit, evidence)
            handle.truncate(0)
            os.fsync(fd)
            return evidence


def clear_integrity(memory_root, run, attempt, hold_digest, reason):
    """Bounded clearance for one isolated failed CPU trial. Preserve its quarantine."""
    if not reason.strip() or len(reason) > 500:
        raise ValueError("Expected an explicit operator reason")
    from .engine.publication import Checkpoints
    with locked_attempt(memory_root, run, attempt) as repo:
        marker = repo.path.with_name(repo.path.name + ".recovery-hold")
        with repo.transaction() as conn:
            with repo.hold_lock():
                if not os.path.lexists(marker):
                    prior = conn.execute("SELECT evidence FROM events WHERE run_id=? AND attempt_id=? "
                                         "AND reason='integrity hold clearance authorized'", (run, attempt)).fetchone()
                    if prior:
                        previous = json.loads(prior[0])
                        if previous["hold_sha256"] == hold_digest and previous["reason"] == reason:
                            return previous
                    raise ValueError("No matching integrity hold")
                raw = read_bytes(marker)
                hold = json.loads(raw)
                scope = hold.get("scope") or {}
                if (hashlib.sha256(raw).hexdigest() != hold_digest or scope.get("run") != run
                        or scope.get("attempt") != attempt or os.path.lexists(marker.with_suffix(".multiple-holds"))
                        or hold["reason"] != "Committed artifact damage; store and budget review required"):
                    raise ValueError("HOLD: ambiguous or stale clearance request")
                if ([r[0] for r in conn.execute("PRAGMA integrity_check")] != ["ok"]
                        or conn.execute("PRAGMA foreign_key_check").fetchone()):
                    raise ValueError("HOLD: store integrity failed")
                # Restrict automatic trust checks to one failed trial plus unclaimed registrations.
                if conn.execute("SELECT 1 FROM attempts WHERE run_id!=?", (run,)).fetchone():
                    raise ValueError("HOLD: shared historical ledger needs wider review")
                state = conn.execute("SELECT state,revision,generation FROM runs WHERE id=?", (run,)).fetchone()
                rows = conn.execute("SELECT * FROM attempts WHERE run_id=? ORDER BY generation", (run,)).fetchall()
                if (state["state"] != "FAILED" or not rows or rows[-1]["id"] != attempt
                        or [r["generation"] for r in rows] != list(range(1, state["generation"]+1))
                        or any(r["state"] != "INTERRUPTED" or not r["ended_at_us"] for r in rows)):
                    raise ValueError("HOLD: inconsistent interruption ledger")
                invalid = conn.execute("SELECT evidence FROM events WHERE run_id=? AND attempt_id=? "
                                       "AND reason='FAILED_INTEGRITY'", (run, attempt)).fetchall()
                if len(invalid) != 1:
                    raise ValueError("HOLD: expected a single integrity disposition")
                charge = json.loads(invalid[0][0])
                if (charge["quarantined_checkpoint"] != scope["checkpoint"] or
                        type(charge["elapsed_upper_ns_including_downtime"]) is not int
                        or charge["elapsed_upper_ns_including_downtime"] <= 0):
                    raise ValueError("HOLD: incomplete integrity charge")
                first_budget = json.loads(rows[0]["result"])["pause_budget"]
                elapsed = 0.0
                for r in rows:
                    evidence = json.loads(r["result"])
                    attested = conn.execute("SELECT evidence FROM events WHERE attempt_id=? AND "
                                            "to_state='INTERRUPTED' AND reason='operator_pause'", (r["id"],)).fetchall()
                    if (evidence["pause_budget"] != first_budget or len(attested) != 1 or
                            attested[0][0] != canonical({"pause_budget": first_budget})
                            or not 0 <= evidence["run_wall_seconds"] < float("inf")):
                        raise ValueError("HOLD: inconsistent pause charge")
                    elapsed += evidence["run_wall_seconds"]
                if elapsed * 1e9 > charge["elapsed_upper_ns_including_downtime"]:
                    raise ValueError("HOLD: observed usage exceeds closed charge")
                pubs = conn.execute("SELECT * FROM checkpoint_publications WHERE run_id=? ORDER BY epoch LIMIT 65",
                                    (run,)).fetchall()
                ck = Checkpoints(repo)
                progress = ck.records.progress(run)
                if (not 1 <= len(pubs) <= 64 or any(r["state"] != "COMMITTED" for r in pubs)
                        or sum(r["artifact_size"] for r in pubs) > 256 * 1024**2
                        or progress["epoch"] != len(pubs) or progress["latest"] != pubs[-1]["id"]
                        or scope["checkpoint"] not in (progress["latest"], progress["best"])):
                    raise ValueError("HOLD: unsupported or inconsistent publication ledger")
                parent = best = rule = best_value = None
                step = 0
                for epoch, r in enumerate(pubs, 1):
                    doc = _intent(r, _attempt(conn, run, r["attempt_id"]))
                    verify_metric_rows(conn, r["id"], doc["metrics"])
                    if (r["epoch"] != epoch or r["parent"] != parent or r["step"] <= step
                            or doc["previous_best"] != best or (rule is not None and doc["selection"] != rule)):
                        raise ValueError("HOLD: inconsistent checkpoint chain")
                    rule = doc["selection"]
                    value = selection_value(doc["metrics"], rule)
                    if best is None or (value < best_value if rule["direction"] == "min" else value > best_value):
                        best, best_value = r["id"], value
                    if doc["best"] != best or doc["best_value"] != best_value:
                        raise ValueError("HOLD: inconsistent selection ledger")
                    if r["id"] != scope["checkpoint"]:
                        ck.open(r["id"])
                    parent, step = r["id"], r["step"]
                if (progress["revision"] != len(pubs) or progress["step"] != step or progress["best"] != best
                        or progress["best_value"] != best_value or progress["selection"] != canonical(rule)):
                    raise ValueError("HOLD: inconsistent committed progress")
                audit = {"hold_sha256": hold_digest, "operator_uid": os.getuid(), "reason": reason,
                         "retained_quarantine": scope["checkpoint"], "charge": charge}
                previous = conn.execute("SELECT evidence FROM events WHERE attempt_id=? "
                                        "AND reason='integrity hold clearance authorized'", (attempt,)).fetchone()
                if previous and previous[0] != canonical(audit):
                    raise ValueError("Conflicting prior clearance authorization")
                if not previous:
                    _event(conn, run, attempt, state["revision"], "FAILED", "FAILED",
                           "integrity hold clearance authorized", audit)
                # Persist authorization before releasing admission. Keep the marker lock
                # across both operations so a concurrent HOLD cannot be removed.
                conn.commit()
                marker.unlink()
                directory = os.open(repo.path.parent, os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
                return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    clear = commands.add_parser("clear-gpu", help="Audit and release a witnessed GPU reservation")
    clear.add_argument("--reservation", required=True)
    clear.add_argument("--reason", required=True)
    integrity = commands.add_parser("clear-integrity", help="Review and release an isolated CPU integrity hold")
    for flag in ("memory-root", "run", "attempt", "hold-sha256", "reason"):
        integrity.add_argument("--" + flag, required=True)
    for name, help_text in (("quarantine", "Quarantine publications of an ended attempt"),
                            ("investigate", "Investigate an apparently abandoned live attempt")):
        action = commands.add_parser(name, help=help_text)
        action.add_argument("--memory-root", required=True)
        action.add_argument("--run", required=True)
        action.add_argument("--attempt", required=True)
        action.add_argument("--generation", type=int, required=True)
        action.add_argument("--revision", type=int, required=True)
    args = parser.parse_args()
    try:
        if args.operation == "clear-gpu":
            print(json.dumps(clear_gpu(args.reservation, args.reason), indent=2))
            return
        if args.operation == "clear-integrity":
            print(json.dumps(clear_integrity(args.memory_root, args.run, args.attempt,
                                             args.hold_sha256, args.reason), indent=2))
            return
        operation = quarantine if args.operation == "quarantine" else investigate
        rows = operation(args.memory_root, args.run, args.attempt, args.generation, args.revision)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"Recovery stopped: {error}\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
