import os
import pytest
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    from prometheus.hardware import default_cpu_threads
    original = torch.get_num_threads()
    torch.set_num_threads(default_cpu_threads())
    yield
    torch.set_num_threads(original)



def pytest_configure(config):
    from pathlib import Path
    from uuid import uuid4
    root = Path(__file__).resolve().parents[1]
    artifact_root = root / "experiments"
    base = Path(config.option.basetemp).resolve() if config.option.basetemp else artifact_root / f"pytest-{uuid4().hex}"
    if not base.is_relative_to(artifact_root) or not base.name.startswith("pytest-"):
        raise pytest.UsageError("Use a disposable experiments/pytest-* directory for --basetemp")
    base.parent.mkdir(parents=True, exist_ok=True)
    config.option.basetemp = str(base)


@pytest.fixture(autouse=True)
def isolated_memory(tmp_path, monkeypatch):
    monkeypatch.setattr("prometheus.memory.session.default_memory_root", lambda: tmp_path / "memory")
