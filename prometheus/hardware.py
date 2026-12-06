"""Local execution defaults and observable hardware capabilities."""
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path


def _cgroup_cpu_limit():
    """Return effective container CPU quota if bounded on Linux, else None."""
    limit = None
    try:
        membership = Path("/proc/self/cgroup").read_text().splitlines()
        mounts = [
            line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()
            if " - cgroup2 " in line and line.split()[4] == "/sys/fs/cgroup"
        ]
        if len(membership) == 1 and membership[0].startswith("0::/") and len(mounts) == 1:
            root = Path(mounts[0][4])
            rel = Path(membership[0][3:])
            if ".." not in rel.parts:
                group = root / rel.relative_to("/")
                while True:
                    cpu_max = group / "cpu.max"
                    if cpu_max.is_file():
                        quota, period = cpu_max.read_text().split()
                        if quota != "max" and int(period) > 0 and int(quota) > 0:
                            cpus = max(1, int(quota) // int(period))
                            limit = cpus if limit is None else min(limit, cpus)
                    if group == root or group == group.parent:
                        break
                    group = group.parent
    except (OSError, ValueError):
        pass
    if limit is None:
        try:
            cpu_max = Path("/sys/fs/cgroup/cpu.max")
            if cpu_max.is_file():
                quota, period = cpu_max.read_text().split()
                if quota != "max" and int(period) > 0 and int(quota) > 0:
                    limit = max(1, int(quota) // int(period))
            else:
                quota_f = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
                period_f = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
                if quota_f.is_file() and period_f.is_file():
                    quota, period = int(quota_f.read_text()), int(period_f.read_text())
                    if quota > 0 and period > 0:
                        limit = max(1, quota // period)
        except (OSError, ValueError):
            pass
    return limit


def effective_cpus():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = _cgroup_cpu_limit()
    return max(1, min(affinity, quota) if quota is not None else affinity)


def default_cpu_threads():
    return min(4, effective_cpus())


@dataclass(frozen=True)
class HardwareProfile:
    name: str = "victus"
    cpu_threads: int = field(default_factory=default_cpu_threads)
    batch_size: int = 32
    num_workers: int = 0
    gpu_memory_budget_bytes: int | None = 3 * 1024**3
    ram_budget_bytes: int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Hardware profile requires a name")
        for name in ("cpu_threads", "batch_size", "num_workers"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "num_workers" else 1):
                raise ValueError(f"Invalid hardware profile {name}")
        for name in ("gpu_memory_budget_bytes", "ram_budget_bytes"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or null")

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    total_bytes: int
    compute_capability: tuple[int, int]
    uuid: str | None = None


@dataclass(frozen=True)
class HardwareCapabilities:
    logical_cpus: int
    visible_ram_bytes: int
    gpus: tuple[GPU, ...]


def discover_hardware(*, probe_gpu=True):
    import psutil
    import torch

    cpus = effective_cpus()
    gpus = []
    for index in range(torch.cuda.device_count() if probe_gpu and torch.cuda.is_available() else 0):
        p = torch.cuda.get_device_properties(index)
        identifier = getattr(p, "uuid", None)
        gpus.append(GPU(index, p.name, p.total_memory, (p.major, p.minor),
                        str(identifier) if identifier is not None else None))
    return HardwareCapabilities(cpus, psutil.virtual_memory().total, tuple(gpus))
