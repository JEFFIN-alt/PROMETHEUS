import json
import pytest
from prometheus.config import ExperimentConfig
from prometheus.device import select_device


def test_defaults_are_conservative():
    config = ExperimentConfig()
    assert config.epochs == 1
    assert config.batch_size == 32
    assert config.cpu_threads == 4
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
