"""Fenced SQLite operations for epoch publication. Artifact I/O stays outside transactions."""
import hashlib
import json
import math
from uuid import NAMESPACE_URL, uuid5

from .canonical import canonical
from .database import now_us
from .repository import _event


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exact_real(value):
    """SQLite REAL stores binary64. Check before binding, including oversized Python ints."""
    if type(value) not in (int, float):
        raise ValueError("Metric requires a finite, exactly representable SQLite REAL")
    try:
        stored = float(value)
    except OverflowError as exc:
        raise ValueError("Metric exceeds SQLite REAL range") from exc
    if not math.isfinite(stored) or stored != value:
        raise ValueError("Metric requires a finite, exactly representable SQLite REAL")
    return stored


def positive_integer(value):
    return type(value) is int and 0 < value <= 2**63 - 1


def storage_metric(item):
    return {**item, "value": exact_real(item["value"]),
            "seconds": None if item["seconds"] is None else exact_real(item["seconds"])}


def registered_selection(task):
    rule = task.get("selection")
    if (not isinstance(rule, (list, tuple)) or len(rule) != 3
            or not isinstance(rule[0], str) or not rule[0] or rule[1] not in ("min", "max")
            or rule[2] != "keep_first_tie" or not positive_integer(task.get("version"))
            or not isinstance(task.get("id"), str) or not task["id"]):
        raise ValueError("Unsupported registered selection rule")
    return {"version": 1, "partition": "validation", "metric": f"{task['id']}.{rule[0]}",
            "metric_version": task["version"], "direction": rule[1], "tie": "first"}


def check_selection(selection, specification):
    if canonical(selection) != canonical(registered_selection(specification["task"])):
        raise ValueError("Selection differs from registered experiment")


def verify_metric_rows(conn, checkpoint, expected):
    rows = [dict(m) for m in conn.execute("""SELECT partition,metric,version,value,unit,
        count,seconds FROM checkpoint_metrics WHERE checkpoint_id=? ORDER BY partition,metric,version""",
        (checkpoint,))]
    # Frozen JSON owns the int/float type. Its exact REAL projection must match every SQL row.
    if canonical(rows) != canonical([storage_metric(m) for m in expected]):
        raise ValueError("Published metrics disagree with intent")


def selection_value(metrics, selection):
    keys = set()
    if (selection.get("direction") not in ("min", "max") or selection.get("tie") != "first"
            or selection.get("partition") != "validation" or selection.get("version") != 1):
        raise ValueError("Invalid selection policy")
    for item in metrics:
        if set(item) != {"partition", "metric", "version", "value", "unit", "count", "seconds"}:
            raise ValueError("Invalid metric record")
        key = (item["partition"], item["metric"], item["version"])
        stored = storage_metric(item)
        if (key in keys or not positive_integer(key[2])
                or not all(isinstance(x, str) and x for x in (*key[:2], item["unit"]))
                or (item["count"] is not None and not positive_integer(item["count"]))
                or (stored["seconds"] is not None and stored["seconds"] < 0)):
            raise ValueError("Invalid or duplicate metric")
        keys.add(key)
    values = [m["value"] for m in metrics if (m["partition"], m["metric"], m["version"]) ==
              (selection["partition"], selection["metric"], selection["metric_version"])]
    if len(values) != 1:
        raise ValueError("Missing selection metric")
    return values[0]


def _attempt(conn, run_id, attempt_id):
    row = conn.execute("""SELECT r.id AS run,r.state,r.revision,r.experiment_id AS experiment,
        r.generation AS current_fence,r.resume_id AS run_resume,a.resume_id AS resume,a.id AS attempt,
        a.owner,a.state AS attempt_state,a.generation AS fence,a.artifact_key AS directory,
        a.execution_id AS execution,a.source_id AS source,e.dataset_id AS dataset,e.split_id AS split,
        e.canonical AS specification FROM runs r JOIN attempts a ON r.id=a.run_id
        JOIN experiments e ON r.experiment_id=e.id WHERE r.id=? AND a.id=?""", (run_id, attempt_id)).fetchone()
    if row is None:
        raise ValueError("Unknown checkpoint attempt")
    return row


def _owner(row, owner, *, live=True):
    if (row["owner"] != owner.token or row["fence"] != owner.generation
            or row["current_fence"] != owner.generation or row["run_resume"] != row["resume"]
            or (live and (row["state"] != "RUNNING" or row["attempt_state"] != "RUNNING"))):
        raise ValueError("Checkpoint ownership rejected: stale fence or owner")


def _identity(row):
    return {k: row[k] for k in ("run", "attempt", "fence", "experiment", "dataset", "split",
                                "execution", "source", "resume")}


def _intent(row, attempt):
    raw = row["intent"]
    doc = json.loads(raw)
    if (canonical(doc) != raw or sha(raw) != row["intent_hash"] or doc["identity"] != _identity(attempt)
            or any(doc[k] != row[k] for k in ("id", "operation_id", "revision", "parent", "epoch", "step"))
            or row["artifact_key"] != f"{attempt['directory']}/{row['id']}.pt"
            or row["manifest_key"] != f"{attempt['directory']}/{row['id']}.manifest.json"):
        raise ValueError("Checkpoint provenance mismatch")
    check_selection(doc["selection"], json.loads(attempt["specification"])["payload"])
    return doc


class Publications:
    def __init__(self, repository):
        self.db = repository

    def progress(self, run):
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM run_checkpoint_progress WHERE run_id=?", (run,)).fetchone()
            if row is None:
                raise ValueError("Run has no schema-2 checkpoint progress")
            return dict(row)

    def quarantine_ended_attempt(self, run, attempt_id, generation, revision):
        """Seal abandoned intents under the run lock; preserve all registered files."""
        with self.db.transaction() as conn:
            attempt = _attempt(conn, run, attempt_id)
            if (attempt["state"] not in ("FAILED", "INTERRUPTED")
                    or attempt["attempt_state"] != attempt["state"]
                    or attempt["fence"] != generation or attempt["current_fence"] != generation
                    or attempt["revision"] != revision):
                raise ValueError("Quarantine requires the current ended attempt and revision")
            rows = conn.execute("""SELECT * FROM checkpoint_publications
                WHERE run_id=? AND attempt_id=? AND state IN ('PREPARING','ABORTED')
                ORDER BY epoch""", (run, attempt_id)).fetchall()
            dispositions = []
            for row in rows:
                _intent(row, attempt)
                if row["fence"] != generation:
                    raise ValueError("Inconsistent abandoned publication fence")
                evidence = {"checkpoint": row["id"], "operation": row["operation_id"],
                            "artifact_key": row["artifact_key"], "manifest_key": row["manifest_key"],
                            "intent_hash": row["intent_hash"], "generation": generation}
                if row["state"] == "PREPARING":
                    if conn.execute("SELECT 1 FROM checkpoint_metrics WHERE checkpoint_id=?",
                                    (row["id"],)).fetchone():
                        raise ValueError("Unsealed publication has visible metric rows")
                    conn.execute("UPDATE checkpoint_publications SET state='ABORTED' WHERE id=?",
                                 (row["id"],))
                    _event(conn, run, attempt_id, revision, attempt["state"], attempt["state"],
                           "abandoned publication quarantined", evidence)
                dispositions.append(evidence)
            return dispositions

    def prepare(self, owner, *, epoch, step, revision, parent, best, metrics, selection, final, state_hash):
        metrics = sorted(metrics, key=lambda m: (m["partition"], m["metric"], m["version"]))
        value = selection_value(metrics, selection)
        if (any(type(i) is not int for i in (epoch, revision, step)) or epoch != revision+1 or epoch < 1
                or step < 1 or type(final) is not bool):
            raise ValueError("Invalid checkpoint boundary")
        if not isinstance(state_hash, str) or len(state_hash) != 64 or any(c not in "0123456789abcdef" for c in state_hash):
            raise ValueError("Invalid checkpoint state digest")
        operation = uuid5(NAMESPACE_URL, f"prometheus/epoch/{owner.attempt_id}/{epoch}")
        checkpoint = uuid5(operation, "checkpoint").hex
        with self.db.transaction() as conn:
            attempt = _attempt(conn, owner.run_id, owner.attempt_id)
            _owner(attempt, owner, live=False)
            specification = json.loads(attempt["specification"])["payload"]
            check_selection(selection, specification)
            epochs = specification["epochs"]
            if epoch > epochs or final != (epoch == epochs):
                raise ValueError("Final boundary differs from experiment")
            request = dict(id=checkpoint, operation_id=operation.hex, epoch=epoch, step=step,
                           parent=parent, revision=revision, previous_best=best, final=final,
                           metrics=metrics, metrics_digest=sha(canonical(metrics)), selection=selection,
                           identity=_identity(attempt), scientific_version=1, state_hash=state_hash)
            row = conn.execute("SELECT * FROM checkpoint_publications WHERE operation_id=?",
                               (operation.hex,)).fetchone()
            if row:
                existing = _intent(row, attempt)
                if any(canonical(existing[k]) != canonical(v) for k,v in request.items()):
                    raise ValueError("Conflicting checkpoint operation")
                if row["state"] != "COMMITTED":
                    _owner(attempt, owner)
                    if row["state"] != "PREPARING":
                        raise ValueError("Closed checkpoint operation")
                return dict(row)
            _owner(attempt, owner)
            p = conn.execute("SELECT * FROM run_checkpoint_progress WHERE run_id=?", (owner.run_id,)).fetchone()
            if (not p or revision != p["revision"] or parent != p["latest"] or step <= p["step"]
                    or best != p["best"] or (revision and p["selection"] != canonical(selection))):
                raise ValueError("Conflicting checkpoint parent, progress or selection")
            better = best is None or (value < p["best_value"] if selection["direction"] == "min"
                                      else value > p["best_value"])
            request.update(best=checkpoint if better else best, best_value=value if better else p["best_value"])
            raw = canonical(request)
            directory = attempt["directory"]
            conn.execute("""INSERT INTO checkpoint_publications(id,operation_id,run_id,attempt_id,
                fence,revision,epoch,step,parent,intent,intent_hash,artifact_key,manifest_key,
                schema_version,manifest_version,state,created_at_us)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,2,1,'PREPARING',?)""",
                (checkpoint, operation.hex, owner.run_id, owner.attempt_id, owner.generation, revision,
                 epoch, step, parent, raw, sha(raw), f"{directory}/{checkpoint}.pt",
                 f"{directory}/{checkpoint}.manifest.json", now_us()))
            _event(conn, owner.run_id, owner.attempt_id, attempt["revision"], "RUNNING", "RUNNING",
                   "checkpoint preparing", {"operation": operation.hex})
            return dict(conn.execute("SELECT * FROM checkpoint_publications WHERE id=?", (checkpoint,)).fetchone())

    def record(self, checkpoint):
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM checkpoint_publications WHERE id=?", (checkpoint,)).fetchone()
            if row is None:
                raise ValueError("Unknown checkpoint")
            invalidations = conn.execute("""SELECT evidence FROM events
                WHERE run_id=? AND reason='FAILED_INTEGRITY'""", (row["run_id"],))
            if any(json.loads(e[0]).get("quarantined_checkpoint") == checkpoint for e in invalidations):
                raise ValueError("Committed checkpoint quarantined after integrity failure")
            attempt = _attempt(conn, row["run_id"], row["attempt_id"])
            intent = _intent(row, attempt)
            if row["state"] == "COMMITTED":
                verify_metric_rows(conn, checkpoint, intent["metrics"])
            return dict(row)

    def observe(self, row, reason, stage, error):
        with self.db.transaction() as conn:
            run = conn.execute("SELECT state,revision FROM runs WHERE id=?", (row["run_id"],)).fetchone()
            _event(conn, row["run_id"], row["attempt_id"], run["revision"], run["state"], run["state"],
                   reason, {"checkpoint": row["id"], "operation": row["operation_id"], "stage": stage,
                            "exception": type(error).__name__, "detail": str(error)[:1024]})

    def rejection(self, owner, error):
        # Audit only the supplied public identifiers. Never write an ownership credential.
        try:
            with self.db.transaction() as conn:
                row = _attempt(conn, owner.run_id, owner.attempt_id)
                _event(conn, owner.run_id, owner.attempt_id, row["revision"], row["state"], row["state"],
                       "checkpoint request rejected", {"fence": owner.generation, "exception": type(error).__name__})
        except Exception:
            import logging
            logging.getLogger("prometheus").exception("Could not record secondary publication conflict")

    def contracts(self, row):
        with self.db.connection() as conn:
            a = _attempt(conn, row["run_id"], row["attempt_id"])
            _intent(row, a)
            contracts = {}
            for table, key in (("datasets", "dataset"), ("resume_contracts", "resume"), ("experiments", "experiment")):
                raw = conn.execute(f"SELECT canonical FROM {table} WHERE id=?", (a[key],)).fetchone()[0]
                contracts[key] = json.loads(raw)["payload"]
            return contracts

    def _commit(self, owner, candidate, receipt, terminal, boundary, verify_files):
        with self.db.transaction() as conn:
            attempt = _attempt(conn, owner.run_id, owner.attempt_id)
            _owner(attempt, owner)
            row = conn.execute("SELECT * FROM checkpoint_publications WHERE id=?", (candidate["id"],)).fetchone()
            doc = _intent(row, attempt)
            if row["state"] != "PREPARING" or row["intent"] != candidate["intent"]:
                raise ValueError("Checkpoint intent changed")
            if doc["final"] != (terminal is not None):
                raise ValueError("Final checkpoint requires verified terminal evidence")
            p = conn.execute("SELECT * FROM run_checkpoint_progress WHERE run_id=?", (owner.run_id,)).fetchone()
            if (row["revision"] != p["revision"] or row["parent"] != p["latest"]
                    or doc["previous_best"] != p["best"]):
                raise ValueError("Stale progress revision or parent")
            for item in doc["metrics"]:
                m = storage_metric(item)
                conn.execute("INSERT INTO checkpoint_metrics VALUES(?,?,?,?,?,?,?,?)",
                             (row["id"], *(m[k] for k in ("partition","metric","version","value","unit","count","seconds"))))
            boundary("metrics_inserted")
            verify_metric_rows(conn, row["id"], doc["metrics"])
            conn.execute("""UPDATE checkpoint_publications SET state='COMMITTED',artifact_hash=?,
                artifact_size=?,manifest_hash=?,manifest_size=?,committed_at_us=? WHERE id=?""",
                (*receipt, now_us(), row["id"]))
            boundary("publication_sealed")
            conn.execute("""UPDATE run_checkpoint_progress SET revision=revision+1,epoch=?,step=?,
                latest=?,best=?,selection=?,best_value=? WHERE run_id=?""", (row["epoch"], row["step"],
                row["id"], doc["best"], canonical(doc["selection"]), exact_real(doc["best_value"]), owner.run_id))
            boundary("progress_updated")
            state = "COMPLETED" if doc["final"] else "RUNNING"
            if doc["final"]:
                conn.execute("UPDATE attempts SET state=?,result=?,ended_at_us=? WHERE id=?",
                             (state, canonical(terminal), now_us(), owner.attempt_id))
                boundary("attempt_completed")
                conn.execute("UPDATE runs SET state=?,revision=revision+1 WHERE id=?", (state, owner.run_id))
                boundary("run_completed")
            _event(conn, owner.run_id, owner.attempt_id, attempt["revision"] + int(doc["final"]),
                   "RUNNING", state, "checkpoint committed", {"operation": row["operation_id"]})
            boundary("before_commit")
            verify_files()
