import json
import pytest
from prometheus.config import ExperimentConfig
from prometheus.device import select_device
from prometheus.hardware import HardwareProfile, default_cpu_threads, discover_hardware, effective_cpus


def test_defaults_are_conservative():
    config = ExperimentConfig()
    assert config.epochs == 1
    assert config.batch_size == 32
    assert config.cpu_threads == default_cpu_threads()
    assert 1 <= config.cpu_threads <= 4
    assert config.num_workers == 0
    assert config.download is False


@pytest.mark.parametrize("values", [
    {"batch_size": 0}, {"batch_size": True}, {"epochs": -1},
    {"seed": -1}, {"seed": 2**32}, {"seed": True},
    {"learning_rate": 0}, {"learning_rate": float("nan")},
    {"weight_decay": -1}, {"validation_fraction": 0},
    {"validation_fraction": 1}, {"validation_fraction": float("inf")},
    {"dataset": ""}, {"device": "tpu"}, {"channels": []},
    {"channels": [0]}, {"channels": [16, True]}, {"channels": "16"},
    {"image_size": 0}, {"num_classes": 1}, {"hidden_features": 0},
    {"image_width": 0},
    {"input_channels": -1},
    {"validation_fraction": 0.0},
    {"synthetic_samples": 0}, {"num_workers": -1},
    {"cpu_threads": 0}, {"max_seconds": 0}, {"download": "true"},
    {"output_dir": "/tmp/not-prometheus"},
    {"output_dir": "datasets/run"}, {"output_dir": ".venv/run"},
    {"data_dir": "prometheus/cache"}, {"output_dir": ".."},
    {"unexpected_option": 1},
])
def test_invalid_configuration(values):
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict(values)


def test_json_roundtrip(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(ExperimentConfig().as_dict()))
    assert ExperimentConfig.from_json(path) == ExperimentConfig()


def test_nonobject_json_rejected():
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict([])


def test_missing_cuda_never_silently_falls_back(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert select_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="explicitly requested"):
        select_device("cuda")


def test_cpu_thread_default_respects_host_and_cgroup_and_preserves_explicit(tmp_path, monkeypatch):
    from pathlib import Path
    from prometheus import hardware

    monkeypatch.setattr(hardware.os, "sched_getaffinity", lambda _pid: {0, 1})
    monkeypatch.setattr(hardware, "_cgroup_cpu_limit", lambda: None)
    assert effective_cpus() == 2
    assert default_cpu_threads() == 2
    assert ExperimentConfig().cpu_threads == 2
    assert discover_hardware(probe_gpu=False).logical_cpus == 2

    # Cgroup v2 cpu.max caps an 8-CPU host to 2 effective CPUs.
    monkeypatch.setattr(hardware.os, "sched_getaffinity", lambda _pid: set(range(8)))
    monkeypatch.undo()
    cg_root = tmp_path / "cgroup"
    leaf = cg_root / "worker"
    leaf.mkdir(parents=True)
    (cg_root / "cpu.max").write_text("max 100000\n")
    (leaf / "cpu.max").write_text("200000 100000\n")
    proc_files = {
        "/proc/self/cgroup": "0::/worker\n",
        "/proc/self/mountinfo": "10 1 0:2 / /sys/fs/cgroup ro - cgroup2 cgroup rw\n",
    }
    orig_read_text = Path.read_text
    orig_is_file = Path.is_file

    def fake_read(path, *args, **kwargs):
        s = str(path)
        if s in proc_files:
            return proc_files[s]
        if s.startswith("/sys/fs/cgroup"):
            return orig_read_text(cg_root / s.removeprefix("/sys/fs/cgroup").lstrip("/"), *args, **kwargs)
        return orig_read_text(path, *args, **kwargs)

    def fake_is_file(path):
        s = str(path)
        if s.startswith("/sys/fs/cgroup"):
            return orig_is_file(cg_root / s.removeprefix("/sys/fs/cgroup").lstrip("/"))
        return orig_is_file(path)

    monkeypatch.setattr(hardware.os, "sched_getaffinity", lambda _pid: set(range(8)))
    monkeypatch.setattr(Path, "read_text", fake_read)
    monkeypatch.setattr(Path, "is_file", fake_is_file)
    assert effective_cpus() == 2
    assert ExperimentConfig().cpu_threads == 2

    # Explicitly configured and historical thread counts are never silently overwritten.
    assert ExperimentConfig(cpu_threads=4).cpu_threads == 4
    historical = ExperimentConfig.from_dict({"cpu_threads": 4, "hardware_profile": {"cpu_threads": 4}})
    assert historical.cpu_threads == 4 and historical.hardware_profile.cpu_threads == 4
    assert HardwareProfile(cpu_threads=3).cpu_threads == 3
