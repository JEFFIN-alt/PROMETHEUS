"""Immutable local files in the private project workspace."""
from contextlib import contextmanager
import errno
import hashlib
import logging
import os
from pathlib import Path
import re
import stat
import sys
import time
from uuid import uuid4

from ..config import PROJECT_ROOT


@contextmanager
def directory(key, *, sync=False):
    parts = Path(key).parts
    if not parts or Path(key).is_absolute() or ".." in parts or "\\" in key:
        raise ValueError("Unsafe checkpoint directory")
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(PROJECT_ROOT, flags)
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=fd)
            try:
                if sync:
                    os.fsync(fd)  # Persist newly created run ancestors.
            finally:
                os.close(fd)
                fd = child
        if os.fstat(fd).st_mode & 0o077:
            raise ValueError("Checkpoint run directory must be private")
        yield fd
    finally:
        os.close(fd)


def leaf(name):
    if not re.fullmatch(r"[0-9a-f]{32}\.(?:pt|manifest\.json)", name):
        raise ValueError("Invalid immutable checkpoint filename")
    return name


@contextmanager
def reader(fd, name, limit):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    handle = os.open(name, flags, dir_fd=fd)
    with os.fdopen(handle, "rb") as stream:
        info = os.fstat(handle)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("Invalid checkpoint file type or size")
        yield stream


def measure(stream, chunk, limit, stats):
    started = time.perf_counter()
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(chunk), b""):
        size += len(block)
        if size > limit:
            raise ValueError("Checkpoint size limit exceeded")
        digest.update(block)
    stats["hash_seconds"] += time.perf_counter() - started
    stream.seek(0)
    return digest.hexdigest(), size


class BoundedWriter:
    def __init__(self, stream, limit, hook):
        self.stream, self.limit, self.hook = stream, limit, hook
        self.size = 0

    def write(self, data):
        size = len(data)
        if self.size + size > self.limit:
            raise ValueError("Checkpoint publication size limit exceeded")
        if self.stream.write(data) != size:
            raise OSError(errno.EIO, "Short checkpoint write")
        self.size += size
        if self.size == size:
            self.hook()
        return size

    def flush(self):
        self.stream.flush()


def publish_file(fd, name, serialize, limit, policy, stats, boundary, stage):
    leaf(name)
    temp = "." + uuid4().hex + ".tmp"
    handle = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    try:
        with os.fdopen(handle, "wb") as stream:
            writer = BoundedWriter(stream, limit, lambda: boundary(stage + "_writing"))
            serialize(writer)
            writer.flush()
            os.fsync(stream.fileno())
            stats["peak_temp_bytes"] = max(stats["peak_temp_bytes"], writer.size)
            boundary(stage + "_file_synced")
        with reader(fd, temp, limit) as stream:
            expected = measure(stream, policy.chunk_bytes, limit, stats)
        try:
            os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        except FileExistsError:
            pass
        else:
            boundary(stage + "_linked")
        with reader(fd, name, limit) as stream:
            if measure(stream, policy.chunk_bytes, limit, stats) != expected:
                raise ValueError("Conflicting immutable checkpoint bytes")
            os.fsync(stream.fileno())
        os.fsync(fd)
        boundary(stage + "_directory_synced")
        return expected
    finally:
        primary = sys.exception()
        try:
            os.unlink(temp, dir_fd=fd)
            os.fsync(fd)
        except OSError:
            if primary is None:
                raise
            logging.getLogger("prometheus").exception("Secondary error cleaning a private checkpoint temporary")
