import re
from .hardware import discover_hardware


def validate_device(requested):
    if not isinstance(requested, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", requested):
        raise ValueError("device must be auto, cpu, cuda, or cuda:<index>")


def select_device(requested: str, capabilities=None) -> "torch.device":
    import torch

    validate_device(requested)
    if requested == "cpu":
        return torch.device("cpu")
    capabilities = capabilities if capabilities is not None else discover_hardware()
    indices = {gpu.index for gpu in capabilities.gpus}
    if not indices and requested == "auto":
        return torch.device("cpu")
    index = int(requested.split(":")[1]) if ":" in requested else min(indices, default=0)
    if index not in indices:
        raise RuntimeError(f"CUDA was explicitly requested but is unavailable: {requested}; visible indices: {sorted(indices)}")
    return torch.device("cuda", index)
