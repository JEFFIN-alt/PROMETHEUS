from dataclasses import replace
import json
import math
from pathlib import Path
import pytest
import torch
from prometheus.config import ExperimentConfig
from prometheus.engine.checkpoint import atomic_json, load_checkpoint, save_checkpoint
from prometheus.engine.model import SmallCNN
from prometheus.engine.trainer import run_experiment
from prometheus.reproducibility import seed_everything


def small_config(tmp_path, device="cpu"):
    return ExperimentConfig(device=device, synthetic_samples=40, batch_size=16,
                            channels=(4, 8), hidden_features=8, validation_fraction=0.2,
                            output_dir=str(tmp_path / "run"), max_seconds=60)


def verified(result, memory, which="latest", config=None, split=None):
    from prometheus.engine.publication import Checkpoints
    from prometheus.memory.repository import SQLiteExperimentStore
    return Checkpoints(SQLiteExperimentStore(memory / "memory.sqlite3")).resolve(
        result["memory"]["run"], which, config, split)


def assert_success(result, config):
    assert result["status"] == "completed"
    assert result["training_samples"] == 32
    assert result["validation_samples"] == 8
    assert not result["official_test_used"]
    assert len(result["history"]) == 1
    for phase in ("training", "validation"):
        metrics = result["history"][0][phase]
        assert math.isfinite(metrics["loss"])
        assert 0 <= metrics["accuracy"] <= 1
    for kind in ("latest", "best"):
        assert result["checkpoint_validation"][kind]["passed"]
        payload = verified(result, Path(config.output_dir).parent / "memory", kind,
                           config.as_dict(), result["split_sha256"])
        assert payload["epoch"] == 1
        assert payload["optimizer"]["state"]
        assert payload["random_state"]["training_loader"].numel() > 0
        assert payload["random_state"]["validation_loader"].numel() > 0
        assert all(v.device.type == "cpu" for v in payload["model"].values())
        assert all(t.device.type == "cpu" for group in payload["optimizer"]["state"].values()
                   for t in group.values() if isinstance(t, torch.Tensor))
        gpu = payload["random_state"]["cuda"]
        if result["device"].startswith("cuda"):
            assert gpu["device"] == result["device"] and gpu["state"].numel() > 0
        else:
            assert gpu == {"status": "disabled"}
        assert payload["schema_version"] == 2 and payload["global_step"] == 2


def test_cpu_training_and_checkpoint_roundtrip(tmp_path):
    config = small_config(tmp_path)
    seed_everything(config.seed)
    initial = SmallCNN(config).state_dict()
    result = run_experiment(config)
    assert_success(result, config)
    payload = verified(result, tmp_path / "memory")
    assert any(not torch.equal(initial[key], value) for key, value in payload["model"].items())
    restored = SmallCNN(config)
    restored.load_state_dict(payload["model"], strict=True)
    optimizer = torch.optim.AdamW(restored.parameters())
    optimizer.load_state_dict(payload["optimizer"])
    assert optimizer.state_dict()["param_groups"] == payload["optimizer"]["param_groups"]
    assert json.loads((Path(config.output_dir) / "result.json").read_text())["status"] == "completed"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_training_and_checkpoint_roundtrip(tmp_path):
    config = small_config(tmp_path, "cuda")
    result = run_experiment(config)
    assert_success(result, config)
    assert result["device"] == "cuda:0"
    assert result["resource_monitor"]["peak_cuda_allocated_bytes"] > 0


def test_cpu_repeated_seed_reproduces_metrics_and_parameters(tmp_path):
    first = small_config(tmp_path / "first")
    second = small_config(tmp_path / "second")
    result1 = run_experiment(first)
    result2 = run_experiment(second, repetition="repeat", repetition_reason="verify seeded replay")
    assert result1["memory"]["experiment"] == result2["memory"]["experiment"]
    assert result1["memory"]["run"] != result2["memory"]["run"]
    for phase in ("training", "validation"):
        assert result1["history"][0][phase] == result2["history"][0][phase]
    state1 = verified(result1, tmp_path / "memory")["model"]
    state2 = verified(result2, tmp_path / "memory")["model"]
    assert all(torch.equal(state1[key], state2[key]) for key in state1)


def test_checkpoint_rejects_incompatible_config_split_and_schema(tmp_path):
    config = small_config(tmp_path)
    result = run_experiment(config)
    with pytest.raises(ValueError, match="configuration"):
        verified(result, tmp_path / "memory", config=replace(config, seed=18).as_dict())
    with pytest.raises(ValueError, match="split"):
        verified(result, tmp_path / "memory", split="wrong")
    bad = tmp_path / "bad.pt"
    torch.save({"schema_version": 999}, bad)
    with pytest.raises(ValueError, match="schema"):
        load_checkpoint(bad)


def test_atomic_write_failure_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    path.write_bytes(b"previous-valid-file")
    def failing_save(payload, handle):
        handle.write(b"partial")
        raise OSError("simulated disk write failure")
    monkeypatch.setattr(torch, "save", failing_save)
    with pytest.raises(OSError, match="simulated"):
        save_checkpoint(path, {
            "model": {}, "optimizer": {}, "epoch": 1, "best_validation_loss": 0.5,
            "history": [], "config": {}, "config_sha256": "fixture",
            "split_sha256": "fixture", "random_state": {},
        })
    assert path.read_bytes() == b"previous-valid-file"
    assert list(tmp_path.iterdir()) == [path]


def test_no_overwrite_of_existing_run(tmp_path):
    config = small_config(tmp_path)
    output = Path(config.output_dir)
    output.mkdir()
    sentinel = output / "user-data.txt"
    sentinel.write_text("preserve")
    with pytest.raises(FileExistsError):
        run_experiment(config)
    assert sentinel.read_text() == "preserve"


def test_time_budget_records_interrupted_without_partial_epoch(tmp_path):
    config = replace(small_config(tmp_path), max_seconds=1e-12)
    with pytest.raises(TimeoutError):
        run_experiment(config)
    output = Path(config.output_dir)
    result = json.loads((output / "result.json").read_text())
    assert result["status"] == "interrupted"
    assert result["termination_reason"] == "TimeoutError"
    assert result["history"] == []
    assert not (output / "latest.json").exists()
    assert not list(output.glob("*.pt"))


def test_training_failure_is_recorded(tmp_path, monkeypatch):
    config = small_config(tmp_path)
    def fail(config):
        raise RuntimeError("simulated unavailable data")
    monkeypatch.setattr("prometheus.engine.trainer.build_loaders", fail)
    with pytest.raises(RuntimeError, match="unavailable"):
        run_experiment(config)
    result = json.loads((Path(config.output_dir) / "result.json").read_text())
    assert result["status"] == "failed"
    assert result["termination_reason"] == "RuntimeError"


def test_best_checkpoint_tracks_minimum_validation_loss(tmp_path, monkeypatch):
    config = replace(small_config(tmp_path), epochs=2)
    values = iter([0.7, 0.9])
    def phase(model, loader, optimizer, device, deadline, monitor, task):
        return {"loss": 1.0 if optimizer is not None else next(values),
                "accuracy": 0.25, "samples": len(loader.dataset)}
    monkeypatch.setattr("prometheus.engine.trainer._phase", phase)
    result = run_experiment(config)
    assert verified(result, tmp_path / "memory", "latest")["epoch"] == 2
    assert verified(result, tmp_path / "memory", "best")["epoch"] == 1
