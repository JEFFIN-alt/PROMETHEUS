"""Configurable local checkpoint storage and streaming budgets."""
from dataclasses import dataclass, fields
import errno
import shutil


@dataclass(frozen=True)
class PublicationPolicy:
    checkpoint_bytes: int = 512 << 20
    manifest_bytes: int = 1 << 20
    chunk_bytes: int = 1 << 20
    reserve_bytes: int = 2 << 30

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < (0 if field.name == "reserve_bytes" else 1):
                raise ValueError(f"Invalid publication policy {field.name}")

    def admit(self, root, database):
        # Include rollback journal, page growth and the current candidate on shared volumes.
        journal = max(database.stat().st_size, self.manifest_bytes) + (1 << 20)
        volumes = {}
        for path, amount in ((root, self.checkpoint_bytes + self.manifest_bytes), (database.parent, journal)):
            device = path.stat().st_dev
            volumes[device] = (path, volumes.get(device, (None, 0))[1] + amount)
        for path, required in volumes.values():
            if shutil.disk_usage(path).free < self.reserve_bytes + required:
                raise OSError(errno.ENOSPC, "Insufficient free disk for checkpoint publication", str(path))
