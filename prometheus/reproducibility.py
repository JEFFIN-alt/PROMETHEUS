"""Seed control and canonical digests; full experiment identity is planned for M2."""
import hashlib
import json
import os
import random
import numpy as np
import torch
from .hardware import default_cpu_threads


def canonical_digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def seed_everything(seed: int, cpu_threads: int | None = None, *, cpu_only=False):
    if cpu_threads is None:
        cpu_threads = default_cpu_threads()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    if cpu_only:
        torch.default_generator.manual_seed(seed)
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    # This is a request for deterministic operations, not a cross-platform guarantee.


def random_state(loader_generator):
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"algorithm": state[0], "keys": state[1].tolist(),
                  "position": state[2], "has_gauss": state[3], "cached_gaussian": state[4]},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "training_loader": loader_generator.get_state(),
    }
