"""Local Linux child-subreaper and receipts for a single GPU reservation."""
from contextlib import contextmanager
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
from uuid import uuid4


def boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def clock():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def subreaper():
    # Called only in the dedicated, single-purpose supervisor before launching a child.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "Cannot establish Linux child subreaper")


def quiescent():
    # __WALL includes clone children with nonstandard termination signals.
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG | 0x40000000)
        except ChildProcessError:
            return True
        if pid == 0:
            return False


def receipt_path(directory, token, kind):
    if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("Invalid GPU reservation identifier")
    return directory / f".gpu-{token}.{kind}.json"


def persist(path, value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, path)
        except FileExistsError:
            if read_bytes(path) != raw:
                raise ValueError("Conflicting GPU recovery receipt")
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def read_bytes(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Invalid GPU recovery receipt")
        raw = stream.read(16385)
        if len(raw) > 16384:
            raise ValueError("Oversized GPU recovery receipt")
        return raw


def supervise(directory, handle, command, request, limit, *, measurement=None, watchdog=None):
    """Return only on successful exit and positive scope closure. Caller owns flock."""
    subreaper()
    if not quiescent():
        raise RuntimeError("HOLD: supervisor already owns children")
    start = clock()
    handle.seek(0)
    raw = handle.read()
    record = json.loads(raw)
    token = record["reservation"]
    identity = hashlib.sha256(raw).hexdigest()
    deadline = record["start_ns"] + int(limit * 1_000_000_000)
    if clock() >= deadline:
        raise TimeoutError("GPU scope budget exhausted before worker launch")
    env = dict(os.environ, PROMETHEUS_SLOT_FD=str(handle.fileno()))
    watchdog_error = None
    minimum = None
    def poll_watchdog():
        nonlocal minimum
        reading = watchdog()
        minimum = reading if minimum is None else min(minimum,reading)
    with tempfile.TemporaryFile() as stdin:
        stdin.write(request)
        stdin.seek(0)
        worker = subprocess.Popen(command, stdin=stdin, env=env, pass_fds=(handle.fileno(),))
        try:
            while True:
                remaining = max(0, deadline - clock()) / 1_000_000_000
                try:
                    status = worker.wait(timeout=min(0.2,remaining) if watchdog else remaining)
                except subprocess.TimeoutExpired:
                    if not watchdog or clock() >= deadline:
                        raise
                    poll_watchdog()
                    continue
                if watchdog:
                    poll_watchdog()
                break
        except subprocess.TimeoutExpired:
            worker.kill()
            status = worker.wait(timeout=5)
            if watchdog:
                watchdog_error = "startup deadline exhausted"
        except Exception as error:
            worker.kill()
            status = worker.wait(timeout=5)
            if watchdog is None:
                raise
            watchdog_error = str(error)
    # Worker death may reparent a detached grandchild to this supervisor.
    if not quiescent():
        raise RuntimeError("HOLD: surviving GPU descendant; interrupted expenditure unresolved")
    end = clock()
    if record["boot_id"] != boot() or not 0 < record["start_ns"] <= start <= end:
        raise RuntimeError("HOLD: inconsistent reservation clock")
    proof = {"reservation_sha256": identity, "reservation": token, "worker_pid": worker.pid,
             "status": status, "upper_ns": end - record["start_ns"], "boot_id": record["boot_id"],
             "start_ns": record["start_ns"], "end_ns": end, "scope": "linux_subreaper_echild_v1"}
    if watchdog_error is not None:
        proof["watchdog_error"] = watchdog_error
    elif measurement is not None and status == 0:
        if watchdog:
            proof["supervisor_minimum_bytes"] = minimum
        raw_measurement = read_bytes(measurement)
        if json.loads(raw_measurement)["token"] != token:
            raise RuntimeError("HOLD: measurement reservation mismatch")
        proof["measurement_sha256"] = hashlib.sha256(raw_measurement).hexdigest()
    persist(receipt_path(directory, token, "closeout"), proof)
    if "watchdog_error" in proof:
        raise RuntimeError("HOLD: "+proof["watchdog_error"])
    if status:
        raise RuntimeError(f"HOLD: GPU worker exited {status}; bounded charge recorded for {token}")


def inherited_slot(directory):
    fd = int(os.environ["PROMETHEUS_SLOT_FD"])
    current = (directory / ".gpu-training.lock").stat(follow_symlinks=False)
    actual = os.fstat(fd)
    if not stat.S_ISREG(actual.st_mode) or (actual.st_dev, actual.st_ino) != (current.st_dev, current.st_ino):
        raise RuntimeError("Invalid inherited GPU slot")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record = json.loads(os.pread(fd, 16384, 0))
    parent = Path("/proc") / str(os.getppid())
    start = int((parent / "stat").read_text().rsplit(")", 1)[1].split()[19])
    if (record["pid"] != os.getppid() or record["boot_id"] != boot() or not record.get("reservation")
            or start != record["start_ticks"] or (parent / "ns/pid").stat().st_ino != record["pid_namespace"]):
        raise RuntimeError("HOLD: worker is outside its reserved supervisor scope")
    os.set_inheritable(fd, False)
    return record


def inspect_reservation(directory, handle):
    """Observe under flock. Legacy, partial and unwitnessed reservations stay blocked."""
    handle.seek(0)
    raw = handle.read(16385)
    try:
        if len(raw) > 16384:
            raise ValueError("oversized")
        record = json.loads(raw)
        token = record["reservation"]
        proof = json.loads(read_bytes(receipt_path(directory, token, "closeout")))
        if (proof["reservation_sha256"] != hashlib.sha256(raw).hexdigest()
                or proof["reservation"] != token or proof["scope"] != "linux_subreaper_echild_v1"
                or proof["boot_id"] != record["boot_id"] or proof["start_ns"] != record["start_ns"]
                or any(type(proof[k]) is not int for k in ("upper_ns", "start_ns", "end_ns", "status"))
                or not 0 < proof["start_ns"] <= proof["end_ns"]
                or proof["upper_ns"] != proof["end_ns"] - proof["start_ns"]):
            raise ValueError("inconsistent closeout")
        return {"reservation": token, "state": "quiescent", "upper_ns": proof["upper_ns"]}
    except (KeyError, TypeError, OSError, ValueError):
        return {"state": "unresolved", "upper_ns": None}


@contextmanager
def reservation(directory, device, metadata=None):
    directory.mkdir(exist_ok=True)
    if directory != directory.resolve():
        raise ValueError("GPU lock requires a canonical experiments directory")
    fd = os.open(directory / ".gpu-training.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
                 | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b") as handle:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("GPU lock requires a private regular file")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another PROMETHEUS GPU trial holds the training slot") from error
        # flock protects transitions. A nonempty lock file survives exit even
        # when an orphan closed every inherited descriptor before exec.
        if os.fstat(handle.fileno()).st_size:
            decision = inspect_reservation(directory, handle)
            raise RuntimeError(f"HOLD: {decision}")
        if metadata:
            from .retirement import guard, RECEIPT, TOKEN
            if metadata.get("reservation")==TOKEN and os.path.lexists(directory/RECEIPT):
                raise ValueError("HOLD: permanently retired reservation")
            for key in ("memory_root","output"):
                if key in metadata:
                    guard(directory,(directory.parent/metadata[key]).resolve())
        proc = Path("/proc/self")
        identity = {
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "pid_namespace": (proc / "ns/pid").stat().st_ino,
            "pid": os.getpid(),
            "start_ticks": int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19]),
            "device": str(device),
        }
        if metadata:
            identity.update(metadata)
        handle.write(json.dumps(identity, sort_keys=True).encode("ascii"))
        handle.flush()
        os.fsync(handle.fileno())
        directory_fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        yield handle
        # An exception or process death deliberately bypasses this release.
        if os.getpid() != identity["pid"]:
            raise RuntimeError("HOLD: only the original GPU worker may release its reservation")
        handle.truncate(0)
        os.fsync(handle.fileno())


def main():
    project = Path(__file__).resolve().parents[1]
    request = sys.stdin.buffer.read()
    values = json.loads(request)
    config = values.pop("config")
    if sys.argv[1:] == ["worker"]:
        inherited_slot(project / "experiments")
        from .config import ExperimentConfig
        from .execution import LocalExecutionBackend
        from .engine.trainer import run_experiment
        backend = LocalExecutionBackend()
        backend.supervised_worker = True
        print(json.dumps(run_experiment(ExperimentConfig.from_dict(config), backend=backend, **values),
                         allow_nan=False))
        return
    if sys.argv[1:]:
        raise ValueError("Unexpected GPU supervisor arguments")
    metadata = {"reservation": uuid4().hex, "start_ns": clock(),
                "memory_root": str(Path(values["memory_root"]).relative_to(project)),
                "output": str((project / config["output_dir"]).resolve().relative_to(project))}
    with reservation(project / "experiments", config["device"], metadata) as handle:
        supervise(project / "experiments", handle, [sys.executable, "-B", "-m", __spec__.name, "worker"],
                  request, config["max_seconds"])


if __name__ == "__main__":
    main()
