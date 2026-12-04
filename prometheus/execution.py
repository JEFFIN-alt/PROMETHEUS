"""Single-process local execution and project artifact addressing."""
from contextlib import contextmanager, nullcontext
import shutil
from typing import Protocol
from .config import PROJECT_ROOT, project_path
from .device import select_device
from .hardware import discover_hardware


class ExecutionBackend(Protocol):
    def run(self, config, worker): ...


class LocalExecutionBackend:
    supervised_worker = False

    def run(self, config, worker):
        from .retirement import guard
        guard(PROJECT_ROOT/"experiments",project_path(config.output_dir))
        if self.supervised_worker:
            from .gpu_scope import inherited_slot
            inherited_slot(PROJECT_ROOT / "experiments")
        if config.device != "cpu" and not self.supervised_worker:
            raise RuntimeError("GPU discovery requires a supervised local worker")
        capabilities = discover_hardware(probe_gpu=config.device != "cpu")
        device = select_device(config.device, capabilities)
        if config.cpu_threads > capabilities.logical_cpus:
            raise ValueError(f"Requested {config.cpu_threads} threads, but only {capabilities.logical_cpus} CPUs are available")
        output = project_path(config.output_dir)
        requested = PROJECT_ROOT / config.output_dir
        if any(path.is_symlink() for path in (requested, *requested.parents)):
            raise ValueError("Checkpoint output cannot traverse a symlink")
        if output.exists():
            raise FileExistsError(f"Output directory already exists: {output}; choose a new run directory")
        parent = next(path for path in output.parents if path.exists())
        if shutil.disk_usage(parent).free < config.minimum_free_disk_mb * 1024**2:
            raise RuntimeError("Insufficient free disk space")
        guard = nullcontext() if self.supervised_worker else self.gpu_slot(device)
        with guard:
            output.mkdir(mode=0o700, parents=True, exist_ok=False)
            return worker(device, capabilities, output)

    @contextmanager
    def gpu_slot(self, device, *, metadata=None):
        if device.type != "cuda":
            yield
            return
        directory = PROJECT_ROOT / "experiments"
        from .gpu_scope import reservation
        with reservation(directory, str(device), metadata) as handle:
            yield handle
