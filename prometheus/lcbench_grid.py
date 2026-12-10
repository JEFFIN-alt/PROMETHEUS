"""Private sequential LCBench event journal. An arm has exactly one charged ledger."""
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

from . import lcbench_transfer as lt
from .lcbench_scoring import TARIFF_RECEIPT_SHA256, _score_grid, verify_ledger


def schedule(mode):
    if mode == "confirmatory":
        if not lt.CONFIRMATORY_RELEASED:
            raise PermissionError("Held-out execution disabled")
        tasks, seeds = lt.SPEC["held_out"], lt.SPEC["paired_seeds"]
    elif mode == "development":
        tasks, seeds = lt.SPEC["development"], [lt.SPEC["development_seed"]]
    elif mode == "synthetic":
        tasks, seeds = ["synthetic"], [6900]
    else:
        raise ValueError("Unknown grid")
    return [(t, s, p) for t in tasks for s in seeds for p in lt.POLICIES]


def identity(mode, receipt, keys):
    files = ["configs/lcbench_transfer_v1.json", "docs/LCBENCH_069.md",
             "prometheus/lcbench_transfer.py", "prometheus/lcbench_scoring.py",
             "prometheus/lcbench_grid.py", "scripts/lcbench_replay.py"]
    hashes = {p: hashlib.sha256((lt.ROOT/p).read_bytes()).hexdigest() for p in files}
    if mode != "synthetic" and (lt.digest(receipt) != TARIFF_RECEIPT_SHA256
            or receipt["manifest"] != hashes[files[0]] or receipt["protocol"] != hashes[files[1]]
            or receipt["archive"] != lt.SPEC["archive_sha256"]
            or lt.digest(lt.SPEC) != lt.digest(json.loads((lt.ROOT/files[0]).read_bytes()))):
        raise ValueError("Frozen inputs changed")
    return lt.encoded(dict(version=1, mode=mode, archive=receipt["archive"], files=hashes,
                           tariffs=lt.digest(receipt), keys=keys, python=sys.version))


@contextmanager
def journal(root, binding, *, create):
    raw = Path(root)
    if not raw.parts or raw.name in ("", ".", "..") or raw.is_symlink():
        raise ValueError("Private grid directory required")
    root = raw.absolute()
    if root.is_symlink() or root.resolve() != root or (os.path.lexists(root) and not root.is_dir()):
        raise ValueError("Private grid directory required")
    new = False
    if create:
        try:
            root.mkdir(mode=0o700)
            new = True
        except FileExistsError:
            pass
    if not create and not root.exists():
        raise ValueError("Missing private journal")
    if root.stat().st_mode & 0o077:
        raise ValueError("Private grid directory required")
    directory = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root/"grid.sqlite"
        if not new and (path.is_symlink() or not path.is_file()):
            raise ValueError("Missing private journal")
        for suffix in ("-journal", "-wal", "-shm"):
            if Path(str(path) + suffix).is_symlink():
                raise ValueError("Unexpected journal sidecar symlink")
        with closing(sqlite3.connect(path.as_uri()+("?mode=rwc" if new else "?mode=rw"),
                                     uri=True, isolation_level=None)) as db:
            db.execute("PRAGMA synchronous=FULL")
            if new:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE meta (name TEXT PRIMARY KEY, value BLOB NOT NULL)")
                db.execute("CREATE TABLE arms (id INTEGER PRIMARY KEY, header BLOB NOT NULL, seal TEXT NOT NULL)")
                db.execute("CREATE TABLE events (arm INTEGER NOT NULL, seq INTEGER NOT NULL, data BLOB NOT NULL,"
                           " PRIMARY KEY(arm,seq)) WITHOUT ROWID")
                db.execute("INSERT INTO meta VALUES ('binding',?)", (binding,))
                db.commit()
                os.fsync(directory)
                parent = os.open(root.parent, os.O_DIRECTORY)
                try:
                    os.fsync(parent)
                finally:
                    os.close(parent)
            else:
                try:
                    if (db.execute("PRAGMA journal_mode").fetchone()[0] != "delete"
                            or db.execute("PRAGMA quick_check").fetchone()[0] != "ok"
                            or [r[0] for r in db.execute(
                                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
                            != ["arms", "events", "meta"]):
                        raise ValueError("Corrupt or incomplete private journal")
                except sqlite3.DatabaseError as exc:
                    raise ValueError("Corrupt or incomplete private journal") from exc
            if db.execute("SELECT value FROM meta WHERE name='binding'").fetchone() != (binding,):
                raise ValueError("Grid binding mismatch")
            if db.execute("SELECT 1 FROM meta WHERE name='hold'").fetchone():
                raise ValueError("Grid on HOLD")
            yield db
    finally:
        os.close(directory)


def prefix(db, index):
    events = []
    for seq, data in db.execute("SELECT seq,data FROM events WHERE arm=? ORDER BY seq", (index,)):
        if seq != len(events):
            raise ValueError("Discontinuous journal")
        events.append(data)
    return events


def load_arm(db, index, key, binding_hash):
    header, seal = db.execute("SELECT header,seal FROM arms WHERE id=?", (index,)).fetchone()
    trace = json.loads(header)
    trace["events"] = [json.loads(data) for data in prefix(db, index)]
    if (tuple(trace[k] for k in ("task","seed","policy")) != key
            or lt.digest([binding_hash, key, trace]) != seal):
        raise ValueError("Sealed arm differs from binding")
    return trace, seal


def _check_metadata(db):
    if db.execute("SELECT 1 FROM meta WHERE name NOT IN ('binding','complete','hold') LIMIT 1").fetchone():
        raise ValueError("Unexpected journal metadata")


def execute(root, mode, receipt, evaluate, progress):
    keys = schedule(mode)
    binding = identity(mode, receipt, keys)
    binding_hash = hashlib.sha256(binding).hexdigest()
    with journal(root, binding, create=True) as db:
        try:
            ids = [r[0] for r in db.execute("SELECT id FROM arms ORDER BY id")]
            if ids != list(range(len(ids))) or len(ids) > len(keys):
                raise ValueError("Nonsequential sealed grid")
            _check_metadata(db)
            if db.execute("SELECT 1 FROM events WHERE typeof(arm)!='integer' OR typeof(seq)!='integer'"
                          " OR arm<0 OR arm>? OR arm>=? LIMIT 1",
                          (len(ids), len(keys))).fetchone():
                raise ValueError("Unexpected journal arm")
            complete = db.execute("SELECT value FROM meta WHERE name='complete'").fetchone()
            if complete and len(ids) != len(keys):
                raise ValueError("Truncated completed grid")
            seals = []
            paired = {}
            for i, key in enumerate(keys):
                if i >= len(ids):
                    saved = prefix(db, i)
                    pos = 0
                    def record(event):
                        nonlocal pos
                        data = lt.encoded(event)
                        if pos < len(saved):
                            if saved[pos] != data:
                                raise ValueError("Interrupted prefix diverged")
                        else:
                            db.execute("INSERT INTO events VALUES (?,?,?)", (i, pos, data))
                        pos += 1
                    trace = evaluate(key, record)
                    if (pos < len(saved) or prefix(db, i) != [lt.encoded(e) for e in trace["events"]]
                            or tuple(trace[f] for f in ("task","seed","policy")) != key):
                        raise ValueError("Replayed ledger mismatch")
                    anchors = verify_ledger(trace, receipt["seconds"])
                    if paired.get(key[:2], anchors) != anchors:
                        raise ValueError("Paired anchors differ")
                    header = {k:v for k,v in trace.items() if k != "events"}
                    db.execute("INSERT INTO arms VALUES (?,?,?)",
                               (i, lt.encoded(header), lt.digest([binding_hash, key, trace])))
                trace, seal = load_arm(db, i, key, binding_hash)
                anchors = verify_ledger(trace, receipt["seconds"])
                if paired.setdefault(key[:2], anchors) != anchors:
                    raise ValueError("Paired anchors differ")
                seals.append(seal)
                progress(i+1, len(keys))
            stamp = lt.digest([binding_hash, seals])
            if complete and complete != (stamp,):
                raise ValueError("Grid seal mismatch")
            if not complete:
                db.execute("INSERT INTO meta VALUES ('complete',?)", (stamp,))
        except (ValueError, KeyError, TypeError, IndexError, sqlite3.DatabaseError):
            try:
                db.execute("INSERT OR IGNORE INTO meta VALUES ('hold','verification failed')")
            except sqlite3.Error:
                pass
            raise ValueError("Grid verification failed; HOLD") from None


def score_completed(root, receipt, load_endpoints):
    keys = schedule("confirmatory")
    binding = identity("confirmatory", receipt, keys)
    binding_hash = hashlib.sha256(binding).hexdigest()
    with journal(root, binding, create=False) as db:
        _check_metadata(db)
        complete = db.execute("SELECT value FROM meta WHERE name='complete'").fetchone()
        rows = list(db.execute("SELECT id,seal FROM arms ORDER BY id"))
        if ([i for i,_ in rows] != list(range(len(keys)))
                or complete != (lt.digest([binding_hash, [s for _,s in rows]]),)
                or db.execute("SELECT 1 FROM events WHERE typeof(arm)!='integer' OR typeof(seq)!='integer'"
                              " OR arm<0 OR arm>=? LIMIT 1", (len(keys),)).fetchone()):
            raise ValueError("Entire sealed grid required")
        indices = {k:i for i,k in enumerate(keys)}
        def load(key):
            return load_arm(db, indices[key], key, binding_hash)[0]
        seals = {key: lt.digest(load(key)) for key in keys}
        return _score_grid(load, seals, load_endpoints, tariff_receipt=receipt)
