"""Resolved scientific, execution and numerical compatibility records."""
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import platform

import torch
from PIL import __version__ as pillow_version

from .canonical import Record


@dataclass(frozen=True)
class Identities:
    dataset: Record
    split: Record
    source: Record
    execution: Record
    experiment: Record
    resume: Record

    def validate(self):
        for domain, record in vars(self).items():
            record.validate(domain)
        spec = self.experiment.payload()
        source = self.source.payload()
        resume = self.resume.payload()
        if any(resume[key] != spec[key] for key in ("dataset", "split", "model", "optimizer", "scheduler", "rng", "source")):
            raise ValueError("Inconsistent resume references")
        runtime = self.execution.payload()["compatibility"]
        if spec["versions"] != runtime["versions"] or spec["numerics"] != runtime["numeric"]:
            raise ValueError("Inconsistent scientific runtime")
        if (self.split.payload()["dataset"] != self.dataset.digest
                or spec["dataset"] != self.dataset.digest or spec["split"] != self.split.digest
                or spec["source"] != {"commit": source["commit"], "effective": source["effective"]}
                or self.resume.payload()["experiment"] != self.experiment.digest
                or self.resume.payload()["runtime"] != self.execution.payload()["compatibility"]):
            raise ValueError("Inconsistent identity references")


def execution_record(config, device, capabilities, versions, backend):
    with Path("/proc/cpuinfo").open() as handle:
        cpu = next((line.partition(":")[2].strip() for line in handle if line.startswith("model name")), None)
    gpu = next((asdict(g) for g in capabilities.gpus if device.type == "cuda" and g.index == device.index), None)
    numeric = {"default_dtype": str(torch.get_default_dtype()), "amp": False,
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
               "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
               "cudnn_enabled": torch.backends.cudnn.enabled, "cudnn_deterministic": torch.backends.cudnn.deterministic,
               "cudnn_benchmark": torch.backends.cudnn.benchmark,
               "matmul_precision": torch.get_float32_matmul_precision(),
               "matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
               "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    deps = {**versions, "pillow": pillow_version, "cudnn": torch.backends.cudnn.version()}
    hardware = {"architecture": platform.machine(), "cpu_model": cpu,
                "affinity": sorted(os.sched_getaffinity(0)), "selected_gpu": gpu,
                "device": str(device), "os": platform.platform()}
    compatibility = {**hardware, "threads": torch.get_num_threads(),
                     "interop_threads": torch.get_num_interop_threads(), "workers": config.num_workers,
                     "versions": deps, "numeric": numeric, "backend": backend}
    return Record.make("execution", {"compatibility": compatibility, "capabilities": asdict(capabilities),
                       "profile": config.hardware_profile.as_dict(), "requested_device": config.device,
                       "setup_allocation_limit_bytes": config.setup_allocation_limit_bytes,
                       "minimum_free_disk_mb": config.minimum_free_disk_mb, "max_seconds": float(config.max_seconds),
                       "batch_size": config.batch_size})


def identities(config, dataset, split, source, execution, *, components, model, task, optimizer):
    runtime = execution.payload()["compatibility"]
    provenance = source.payload()
    seed = config.seed
    loader = {"train_order": "torch_random_sampler_without_replacement_v1",
              "validation_order": "sequential_v1", "loader_seeds": [seed, seed],
              "workers": config.num_workers, "drop_last": False, "pin_memory": False}
    science = {"dataset": dataset.digest, "split": split.digest,
               "source": {"commit": provenance["commit"], "effective": provenance["effective"]},
               "components": components, "task": task, "model": model,
               "optimizer": optimizer, "scheduler": None, "rng": {"seed": seed, "policy_version": 1},
               "batch_size": config.batch_size, "epochs": config.epochs,
               "stopping": {"max_seconds": float(config.max_seconds), "boundary": "batch",
                            "early_stopping": None, "pruning": None},
               "loader": {k: v for k, v in loader.items() if k != "workers"},
               "versions": runtime["versions"], "numerics": runtime["numeric"]}
    transforms = dataset.payload().get("metadata", {}).get("preprocessing", {})
    if transforms.get("augmentation") is not None:
        science["loader"]["workers"] = config.num_workers
    spec = Record.make("experiment", science)
    resume = Record.make("resume", {"experiment": spec.digest, "dataset": dataset.digest,
                         "split": split.digest, "source": science["source"], "model": model,
                         "optimizer": optimizer, "scheduler": None, "rng": science["rng"], "loader": loader,
                         "runtime": runtime})
    return Identities(dataset, split, source, execution, spec, resume)
