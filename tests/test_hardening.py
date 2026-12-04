"""Bounded regression tests for the M1-H security and integrity boundaries."""
from dataclasses import replace
import json
import logging
from pathlib import Path

import pytest
import torch

from prometheus.config import ExperimentConfig
from prometheus.engine.checkpoint import load_checkpoint, save_checkpoint
from prometheus.engine.data import SyntheticAdapter, build_loaders, synthetic_tensor_bytes
from prometheus.engine.store import LocalArtifactStore
from prometheus.engine.trainer import run_experiment


def adapter_with_roles(roles):
    class Adapter:
        def load(self, config):
            return replace(SyntheticAdapter().load(config), partition_roles=roles)
    return {"synthetic": Adapter()}


@pytest.mark.parametrize("eligible", [("train_pool",) * 6, ("training",) * 4 + ("validation",) * 2])
def test_held_out_and_official_test_never_reach_loaders(eligible):
    config = ExperimentConfig(synthetic_samples=8, validation_fraction=0.25)
    roles = eligible + ("held_out", "official_test")
    adapters = adapter_with_roles(roles)
    base = adapters["synthetic"]

    class GuardedAdapter:
        def load(self, config):
            source = base.load(config)
            dataset = source.dataset

            class GuardedDataset:
                def __len__(self):
                    return len(dataset)

                def __getitem__(self, index):
                    assert index < 6, "held-out sample was read"
                    return dataset[index]

            return replace(source, dataset=GuardedDataset())

    data = build_loaders(config, {"synthetic": GuardedAdapter()})
    assert set(data.training.dataset.indices + data.validation.dataset.indices) == set(range(6))
    for loader in (data.training, data.validation):
        list(loader)
    assert data.split["declared_partition_sample_ids"]["held_out"] == ["synthetic:6"]
    assert data.split["declared_partition_sample_ids"]["official_test"] == ["synthetic:7"]
    assert data.split["official_test_used"] is False


@pytest.mark.parametrize("roles", [
    (), ("test",) * 8, (("training", "official_test"),) * 8,
    ("train_pool",) * 7 + ("validation",), ("training",) * 8,
])
def test_missing_unknown_or_ambiguous_roles_fail(roles):
    with pytest.raises(ValueError, match="partition|role|train_pool"):
        build_loaders(ExperimentConfig(synthetic_samples=8), adapter_with_roles(roles))


@pytest.mark.parametrize("name", ["../escaped", "/absolute", "sub/file", "C:drive", "..", "sub" + chr(92) + "file"])
def test_store_rejects_non_leaf_artifact_names(tmp_path, name):
    store = LocalArtifactStore(tmp_path)
    with pytest.raises(ValueError, match="single relative filename"):
        store.write_record(name, {})


def test_store_rejects_symlink_artifacts_and_root(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    outside = tmp_path / "secret"
    outside.write_text("unchanged")
    (out / "result.json").symlink_to(outside)
    (out / "latest.pt").symlink_to(outside)
    store = LocalArtifactStore(out)
    for operation in (
        lambda: store.write_record("result", {}),
        lambda: store.save_checkpoint("latest", {}),
        lambda: store.load_checkpoint("latest", None, None),
        lambda: store.checkpoint_size("latest"),
    ):
        with pytest.raises(ValueError, match="symlinks"):
            operation()
    assert outside.read_text() == "unchanged"
    alias = tmp_path / "alias"
    alias.symlink_to(out, target_is_directory=True)
    with pytest.raises(ValueError, match="canonical"):
        LocalArtifactStore(alias)
    store.write_record("dataset", {"ok": True})
    assert json.loads((out / "dataset.json").read_text()) == {"ok": True}


@pytest.mark.parametrize("field,value", [
    ("schema_version", True), ("schema_version", 2), ("epoch", True),
    ("epoch", 0), ("history", {}), ("model", []), ("optimizer", None),
    ("config", []), ("split_sha256", 123), ("best_validation_loss", float("inf")),
])
def test_malformed_checkpoint_fields(tmp_path, field, value):
    path = tmp_path / "bad.pt"
    payload = {"schema_version": 1, "epoch": 1, "history": [], "model": {}, "optimizer": {},
               "config": {}, "config_sha256": "fixture", "split_sha256": "fixture",
               "best_validation_loss": 0.1, "random_state": {}}
    payload[field] = value
    torch.save(payload, path)
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(path)


@pytest.mark.parametrize("version", [1, 999])
def test_checkpoint_writer_rejects_reserved_version(tmp_path, version):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"prior artifact")
    with pytest.raises(ValueError, match="reserved"):
        save_checkpoint(path, {"schema_version": version})
    assert path.read_bytes() == b"prior artifact"


def test_synthetic_preflight_rejects_without_allocation(monkeypatch):
    config = ExperimentConfig(synthetic_samples=10**8, setup_allocation_limit_bytes=1024)
    assert synthetic_tensor_bytes(config) == 10**8 * (4 * 28 * 28 + 8)

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("tensor allocation occurred before preflight")

    monkeypatch.setattr(torch, "rand", unexpected_allocation)
    with pytest.raises(ValueError, match="exceeds the setup allocation limit"):
        SyntheticAdapter().load(config)


def run_config(tmp_path):
    return ExperimentConfig(device="cpu", output_dir=str(tmp_path / "run"),
                            synthetic_samples=8, validation_fraction=0.25, batch_size=4)


def test_log_setup_failure_records_failed_run(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("log setup failed")

    config = run_config(tmp_path)
    monkeypatch.setattr("prometheus.engine.trainer.logging.FileHandler", fail)
    with pytest.raises(OSError, match="log setup failed"):
        run_experiment(config)
    result = json.loads((Path(config.output_dir) / "result.json").read_text())
    assert result["status"] == "failed" and result["phase"] == "setup"
    assert result["official_test_used"] is None


@pytest.mark.parametrize("primary_error", [True, False])
def test_final_record_failure_uses_fallback_and_releases_log(tmp_path, monkeypatch, primary_error):
    class FaultStore(LocalArtifactStore):
        def write_record(self, name, value):
            if name == "result" and value["status"] in ("completed", "failed"):
                raise OSError("final record write failed")
            super().write_record(name, value)

    if primary_error:
        def fail(config):
            raise ValueError("original data error")
        monkeypatch.setattr("prometheus.engine.trainer.build_loaders", fail)

    config = run_config(tmp_path)
    engine_logger = logging.getLogger("prometheus")
    handlers, level = list(engine_logger.handlers), engine_logger.level
    if primary_error:
        with pytest.raises(ValueError, match="original data error"):
            run_experiment(config, store_factory=FaultStore)
    else:
        from prometheus.memory.repository import SQLiteExperimentStore
        result = run_experiment(config, store_factory=FaultStore)
        assert result["status"] == "completed" and result["view_errors"] == ["final record write failed"]
        repo = SQLiteExperimentStore(tmp_path / "memory" / "memory.sqlite3")
        with repo.connection() as conn:
            assert conn.execute("SELECT state FROM runs").fetchone()[0] == "COMPLETED"
    failure = json.loads((Path(config.output_dir) / "failure.json").read_text())
    assert failure["status"] == ("failed" if primary_error else "completed")
    assert failure["primary"]["type"] == ("ValueError" if primary_error else "OSError")
    assert failure["reporting_error"]["type"] == "OSError"
    assert engine_logger.handlers == handlers and engine_logger.level == level
