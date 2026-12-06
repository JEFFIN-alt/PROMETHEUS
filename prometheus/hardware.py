"""Local execution defaults and observable hardware capabilities."""
from dataclasses import asdict, dataclass
import os


@dataclass(frozen=True)
class HardwareProfile:
    name: str = "victus"
    cpu_threads: int = 4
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

    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    gpus = []
    for index in range(torch.cuda.device_count() if probe_gpu and torch.cuda.is_available() else 0):
        p = torch.cuda.get_device_properties(index)
        identifier = getattr(p, "uuid", None)
        gpus.append(GPU(index, p.name, p.total_memory, (p.major, p.minor),
                        str(identifier) if identifier is not None else None))
    return HardwareCapabilities(cpus, psutil.virtual_memory().total, tuple(gpus))
