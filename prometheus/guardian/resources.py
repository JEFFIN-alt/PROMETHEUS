import shutil
import subprocess
import time
import psutil
import torch


def resource_snapshot(path, device):
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(path)
    result = {"wsl_ram_total_bytes": memory.total, "wsl_ram_available_bytes": memory.available,
              "wsl_ram_used_bytes": memory.used,
              "process_rss_bytes": psutil.Process().memory_info().rss,
              "disk_free_bytes": disk.free, "logical_cpus": psutil.cpu_count(),
              "gpu": None}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        result["gpu"] = {
            "name": torch.cuda.get_device_name(device),
            "runtime_free_bytes": free, "runtime_total_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
        }
    return result


def nvidia_snapshot():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=5, check=True)
        return {"columns": ["name", "total_MiB", "used_MiB", "free_MiB", "temperature_C"],
                "raw": result.stdout.strip()}
    except (OSError, subprocess.SubprocessError) as error:
        return {"unavailable": str(error)}


class ResourceMonitor:
    """Samples at batch boundaries; sampled RSS is not an exact continuous peak."""
    def __init__(self, path, device):
        self.path, self.device = path, device
        self.started = time.perf_counter()
        self.last_sample = -float("inf")
        self.samples = 0
        self.peak_rss = 0
        self.peak_ram_used = 0
        self.minimum_ram_available = float("inf")
        self.minimum_gpu_free = None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        self.sample(force=True)

    def sample(self, force=False):
        now = time.perf_counter()
        if force or now - self.last_sample >= 0.25:
            snapshot = resource_snapshot(self.path, self.device)
            self.peak_rss = max(self.peak_rss, snapshot["process_rss_bytes"])
            self.peak_ram_used = max(self.peak_ram_used, snapshot["wsl_ram_used_bytes"])
            self.minimum_ram_available = min(self.minimum_ram_available, snapshot["wsl_ram_available_bytes"])
            if snapshot["gpu"]:
                free = snapshot["gpu"]["runtime_free_bytes"]
                self.minimum_gpu_free = free if self.minimum_gpu_free is None else min(self.minimum_gpu_free, free)
            self.last_sample = now
            self.samples += 1
        return now - self.started

    def finish(self):
        self.sample(force=True)
        return {
            "monitor_wall_seconds": time.perf_counter() - self.started,
            "samples": self.samples, "sampling": "batch boundaries, at most every 0.25 seconds",
            "peak_process_rss_bytes_sampled": self.peak_rss,
            "peak_wsl_ram_used_bytes_sampled": self.peak_ram_used,
            "minimum_wsl_ram_available_bytes_sampled": self.minimum_ram_available,
            "minimum_gpu_runtime_free_bytes_sampled": self.minimum_gpu_free,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else None,
        }
