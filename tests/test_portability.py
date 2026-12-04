import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from test_engine import verified
from prometheus.config import ExperimentConfig
from prometheus.device import select_device
from prometheus.engine.checkpoint import load_checkpoint
from prometheus.engine.data import SyntheticAdapter, build_loaders
from prometheus.engine.model import ModelFamily, SmallCNN
from prometheus.engine.task import ImageClassification
from prometheus.engine.trainer import run_experiment
from prometheus.hardware import GPU, HardwareCapabilities
from prometheus.reproducibility import seed_everything


def small_run(tmp_path, **kwargs):
    return ExperimentConfig.from_dict({
        "device": "cpu", "output_dir": str(tmp_path / "run"), "synthetic_samples": 24,
        "batch_size": 8, "validation_fraction": 0.25, "channels": [4, 8],
        "hidden_features": 8, **kwargs,
    })


DEVICES = ["cpu", pytest.param("cuda:0", marks=[
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
])]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("channels,height,width,classes", [
    (1, 28, 28, 10), (3, 32, 32, 5), (3, 64, 64, 3), (1, 32, 48, 3), (3, 48, 32, 7),
])
def test_shape_training_matrix(tmp_path, device, channels, height, width, classes):
    config = small_run(tmp_path, device=device, input_channels=channels,
                       image_height=height, image_width=width, num_classes=classes)
    seed_everything(config.seed)
    initial = SmallCNN(config).state_dict()
    result = run_experiment(config)
    assert result["status"] == "completed" and result["device"] == device
    assert result["history"][0]["training"]["samples"] == 18
    assert result["history"][0]["validation"]["samples"] == 6
    path = Path(config.output_dir)
    dataset = json.loads((path / "dataset.json").read_text())
    split = json.loads((path / "split.json").read_text())
    assert dataset["input_shape"] == [channels, height, width]
    assert dataset["targets"]["num_classes"] == classes
    assert dataset["preprocessing"]["id"] == "uniform_float32"
    assert all(record["schema_version"] == 1 for record in
               (dataset, split, result, json.loads((path / "config.json").read_text())))
    train, val = split["sample_ids"]["training"], split["sample_ids"]["validation"]
    assert len(set(train + val)) == 24
    for kind in ("latest", "best"):
        payload = verified(result, tmp_path / "memory", kind, config.as_dict(), split["split_sha256"])
        assert payload["dataset_metadata"]["input_shape"] == (channels, height, width)
        assert payload["model_spec"] == {"family": "small_cnn", "version": 1}
        assert any(not torch.equal(initial[k], v) for k, v in payload["model"].items())
        restored = SmallCNN(config)
        restored.load_state_dict(payload["model"], strict=True)
        assert restored(torch.zeros(2, channels, height, width)).shape == (2, classes)
        assert result["checkpoint_validation"][kind]["passed"]


def test_registered_model_and_adapter_need_no_trainer_changes(tmp_path):
    class FixtureAdapter:
        def load(self, config):
            fixture = SyntheticAdapter().load(
                replace(config, input_channels=3, image_height=12, image_width=8, num_classes=3))
            metadata = replace(fixture.metadata, adapter_id=config.dataset, adapter_version=2)
            return replace(fixture, metadata=metadata)

    calls = []

    def fixture_model(config, inputs, targets):
        calls.append((inputs.shape, targets.num_classes))
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 12 * 8, targets.num_classes))

    config = small_run(tmp_path, dataset="fixture", model_family="fixture_model")
    result = run_experiment(config, adapters={"fixture": FixtureAdapter()},
                            models={"fixture_model": ModelFamily(3, fixture_model)})
    assert calls == [((3, 12, 8), 3)] * 3
    assert result["model"] == {"family": "fixture_model", "version": 3}
    assert result["dataset_metadata"]["adapter_version"] == 2
    assert result["checkpoint_validation"]["latest"]["passed"]


def test_builtin_linear_model(tmp_path):
    result = run_experiment(small_run(tmp_path, model_family="linear"))
    assert result["parameters"] == (28 * 28 + 1) * 10
    assert result["checkpoint_validation"]["latest"]["passed"]


@pytest.mark.parametrize("option,value,message", [
    ("image_width", 3, "requires height and width"),
    ("model_family", "missing", "Unknown model family"),
    ("task", "regression", "Unknown task"),
    ("dataset", "missing", "Unknown dataset adapter"),
])
def test_invalid_experiment(tmp_path, option, value, message):
    with pytest.raises(ValueError, match=message):
        run_experiment(small_run(tmp_path, **{option: value}))


def test_task_rejects_invalid_targets_and_outputs():
    data = build_loaders(ExperimentConfig())
    task = ImageClassification(data.metadata.inputs, data.metadata.targets)
    inputs = torch.zeros(2, 1, 28, 28)
    with pytest.raises(ValueError, match="int64"):
        task.validate_batch(inputs, torch.zeros(2))
    with pytest.raises(ValueError, match="Target indices"):
        task.validate_batch(inputs, torch.tensor([0, 10]))
    with pytest.raises(ValueError, match="sample shape"):
        task.validate_batch(inputs[..., :-1], torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="logit"):
        task.validate_output(torch.zeros(2, 9), torch.tensor([0, 1]))


def test_device_capabilities_without_extra_hardware():
    fixture = HardwareCapabilities(16, 64 * 1024**3, (GPU(0, "A", 10, (8, 6)), GPU(1, "B", 20, (9, 0))))
    assert str(select_device("cuda:1", fixture)) == "cuda:1"
    assert str(select_device("auto", fixture)) == "cuda:0"
    with pytest.raises(RuntimeError, match="unavailable"):
        select_device("cuda:2", fixture)
    with pytest.raises(RuntimeError, match="unavailable"):
        select_device("cuda:0", replace(fixture, gpus=()))


def test_alternate_profile_and_budget_reporting(tmp_path):
    alternate = ExperimentConfig.from_dict({"hardware_profile": {
        "name": "workstation-fixture", "cpu_threads": 12, "batch_size": 512, "num_workers": 2,
        "ram_budget_bytes": 16 * 1024**3, "gpu_memory_budget_bytes": 8 * 1024**3,
    }})
    assert (alternate.cpu_threads, alternate.batch_size, alternate.num_workers) == (12, 512, 2)
    assert ExperimentConfig.from_dict(alternate.as_dict()) == alternate
    with pytest.raises(ValueError, match="positive"):
        ExperimentConfig.from_dict({"hardware_profile": {"ram_budget_bytes": -1}})
    result = run_experiment(small_run(tmp_path, hardware_profile={
        "name": "advisory-check", "ram_budget_bytes": 1, "gpu_memory_budget_bytes": 123456,
    }))
    hw = result["hardware"]
    assert hw["advisory_budgets"] == {"ram_bytes": 1, "gpu_memory_bytes": 123456}
    assert hw["advisory_budget_comparison"]["sampled_process_rss_exceeded"] is True
    assert hw["advisory_budget_comparison"]["peak_cuda_allocated_exceeded"] is None


def test_legacy_checkpoint_roundtrip_without_relabeling(tmp_path):
    from prometheus.engine.checkpoint import save_checkpoint
    from prometheus.reproducibility import canonical_digest

    config = {"image_size": 28, "num_classes": 10}
    path = tmp_path / "legacy.pt"
    save_checkpoint(path, {
        "model": {}, "optimizer": {}, "epoch": 1, "best_validation_loss": 0.5, "history": [],
        "config": config, "config_sha256": canonical_digest(config), "split_sha256": "legacy",
        "random_state": {},
    })
    loaded = load_checkpoint(path, config, "legacy")
    assert loaded["schema_version"] == 1 and loaded["config"] == config
    assert "dataset_metadata" not in loaded and "model_spec" not in loaded
