"""Local rollback-journal database and verified, non-overwriting backup/restore."""
from contextlib import closing, contextmanager
import fcntl
import os
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from .. import __version__
from .schema import MIGRATIONS, checksum


def now_us():
    return time.time_ns() // 1000


def safe_path(path):
    path = Path(path).absolute()
    if path != path.resolve() or path.is_symlink():
        raise ValueError("A local canonical database path is required")
    for suffix in ("-journal", "-wal", "-shm", ".migration-lock"):
        if Path(str(path) + suffix).is_symlink():
            raise ValueError("Unexpected database sidecar symlink")
    return path


class Database:
    def __init__(self, path, *, timeout_ms=5000):
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 5000:
            raise ValueError("SQLite timeout must be 1..5000 ms")
        self.path = safe_path(path)
        self.timeout_ms = timeout_ms
        self.schema_version = MIGRATIONS[-1][0]
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.migrate()

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(safe_path(self.path), isolation_level=None,
                                     timeout=self.timeout_ms / 1000)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            # Refuse an unexpectedly reconfigured DB rather than changing its journal mid-run.
            if conn.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                raise ValueError("Expected local SQLite DELETE journal")
            conn.execute("PRAGMA synchronous=EXTRA")
            for key, expected in (("foreign_keys", 1), ("synchronous", 3), ("busy_timeout", self.timeout_ms)):
                if conn.execute(f"PRAGMA {key}").fetchone()[0] != expected:
                    raise ValueError(f"Unsupported SQLite setting {key}")
            yield conn

    @contextmanager
    def transaction(self, *, migration=False):
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if not migration and conn.execute("PRAGMA user_version").fetchone()[0] != self.schema_version:
                    raise ValueError("Database schema changed since initialization")
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def migrate(self, migrations=MIGRATIONS):
        versions = [v for v, _, _ in migrations]
        if versions != list(range(1, len(versions) + 1)) or not versions:
            raise ValueError("Migrations must be consecutively ordered")
        lock_path = safe_path(self.path).with_name(self.path.name + ".migration-lock")
        with lock_path.open("a") as lock:
            deadline = time.monotonic() + self.timeout_ms / 1000
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Migration lock busy")
                    time.sleep(0.01)
            with self.transaction(migration=True) as conn:
                current = conn.execute("PRAGMA user_version").fetchone()[0]
                if current > versions[-1]:
                    raise ValueError("Unsupported newer database schema")
                if current == 0 and conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("Unrecognized existing database")
                if current:
                    history = [tuple(row) for row in conn.execute(
                        "SELECT version,name,checksum FROM schema_migrations ORDER BY version")]
                    if history != [(v, n, checksum(s)) for v, n, s in migrations[:current]]:
                        raise ValueError("Migration checksum/history mismatch")
                if current and current < versions[-1]:
                    self.backup(self.path.with_name(f"{self.path.name}.v{current}.{uuid4().hex}.bak"))
                for version, name, statements in migrations[current:]:
                    for statement in statements:
                        conn.execute(statement)
                    conn.execute("INSERT INTO schema_migrations VALUES(?,?,?,?,?)",
                                 (version, name, checksum(statements), now_us(), __version__))
                    conn.execute(f"PRAGMA user_version={version}")
            self.schema_version = versions[-1]

    def backup(self, destination):
        self.copy_verified(self.path, destination, self.timeout_ms)

    @staticmethod
    def copy_verified(source, destination, timeout_ms=5000):
        """Online backup / offline restoration into a NEW file. Never replace the input."""
        source, target = safe_path(source), safe_path(destination)
        if not source.is_file():
            raise ValueError("Backup source missing")
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 5000:
            raise ValueError("Invalid backup timeout")
        deadline = time.monotonic() + timeout_ms / 1000
        def progress(status, remaining, total):
            if time.monotonic() > deadline:
                raise TimeoutError("SQLite backup timed out")
        # Build privately, verify, then link exclusively so failure cannot publish a partial copy.
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=target.parent, prefix=".db-copy-") as temporary:
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=timeout_ms/1000)) as src:
                with closing(sqlite3.connect(temporary.name)) as dst:
                    src.backup(dst, pages=128, progress=progress, sleep=0.01)
                    if dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or dst.execute(
                            "PRAGMA foreign_key_check").fetchone():
                        raise ValueError("Backup verification failed")
            os.fsync(temporary.fileno())
            os.link(temporary.name, target)
            directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
