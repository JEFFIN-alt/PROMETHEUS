import json
from dataclasses import replace

import pytest
import torch

from prometheus.config import ExperimentConfig
from prometheus.engine import trainer
from prometheus.engine.data import FashionMNISTAdapter, build_loaders
from prometheus.memory.dataset import dataset_record
from prometheus.memory.repository import SQLiteExperimentStore


def small_config(tmp_path):
    return ExperimentConfig(device="cpu", synthetic_samples=10, batch_size=4, cpu_threads=1,
                            image_size=8, channels=(2,), hidden_features=2,
                            validation_fraction=0.2, output_dir=str(tmp_path / "first"))


def test_worker_denies_duplicate_and_retains_result(tmp_path, monkeypatch):
    cfg = small_config(tmp_path)
    result = trainer.run_experiment(cfg)
    def unexpected(*args, **kwargs):
        pytest.fail("Duplicate ran a training phase")
    monkeypatch.setattr(trainer, "_phase", unexpected)
    with pytest.raises(ValueError, match="automatic result reuse is disabled"):
        trainer.run_experiment(replace(cfg, output_dir=str(tmp_path / "second")))
    repo = SQLiteExperimentStore(tmp_path / "memory" / "memory.sqlite3")
    with repo.connection() as conn:
        attempt, = conn.execute("SELECT state,result,artifact_key FROM attempts").fetchall()
        assert attempt["state"] == "COMPLETED" and json.loads(attempt["result"])["history"] == result["history"]
        assert not attempt["artifact_key"].startswith("/")
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


@pytest.mark.parametrize("mutation", ["source", "dataset"])
def test_worker_detects_mutation_and_preserves_failure(tmp_path, monkeypatch, mutation):
    from prometheus.memory import session
    if mutation == "source":
        real = session.source_record
        calls = 0
        def observe(*args):
            nonlocal calls
            calls += 1
            record = real(*args)
            if calls > 1:
                return type(record).make("source", dict(record.payload(), effective="changed"))
            return record
        monkeypatch.setattr(session, "source_record", observe)
    else:
        real = trainer.build_loaders
        def capture(cfg):
            data = real(cfg)
            phase = trainer._phase
            def change(*args):
                result = phase(*args)
                data.source.raw_tensors[0][0,0,0,0] += 1
                return result
            monkeypatch.setattr(trainer, "_phase", change)
            return data
        monkeypatch.setattr(trainer, "build_loaders", capture)
    with pytest.raises(ValueError, match="changed during execution"):
        trainer.run_experiment(small_config(tmp_path))
    repo = SQLiteExperimentStore(tmp_path / "memory" / "memory.sqlite3")
    with repo.connection() as conn:
        assert tuple(conn.execute("SELECT state,generation FROM runs").fetchone()) == ("FAILED", 1)
        assert conn.execute("SELECT reason FROM events ORDER BY id DESC").fetchone()[0] == "ValueError"


def test_fashion_identity_uses_training_source_pixels_and_labels(monkeypatch, tmp_path):
    class LocalFashion:
        data = torch.zeros(10, 28, 28, dtype=torch.uint8)
        targets = torch.arange(10)
        def __init__(self, *, train, download, root, transform):
            assert train is True and download is False
        def __len__(self):
            return len(self.targets)
        def __getitem__(self, index):
            pytest.fail("Identity requested a transformed sample")
    monkeypatch.setattr("torchvision.datasets.FashionMNIST", LocalFashion)
    cfg = ExperimentConfig(dataset="fashion_mnist")
    bundle = build_loaders(cfg)
    assert not bundle.split["official_test_used"]
    before = dataset_record(bundle.source)
    LocalFashion.data[0,0,0] = 1
    changed = dataset_record(FashionMNISTAdapter().load(cfg))
    assert changed != before
    LocalFashion.targets[0] = 5
    assert dataset_record(FashionMNISTAdapter().load(cfg)) != changed
