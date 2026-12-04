from dataclasses import replace
import pytest
import torch
from torch.utils.data import TensorDataset
from prometheus.config import ExperimentConfig
from prometheus.engine.data import build_loaders, split_indices


def test_split_reproducible_disjoint_and_complete():
    train, validation = split_indices(101, 0.2, 17)
    assert (train, validation) == split_indices(101, 0.2, 17)
    assert (train, validation) != split_indices(101, 0.2, 18)
    assert set(train).isdisjoint(validation)
    assert sorted(train + validation) == list(range(101))
    assert len(validation) == 20


def test_split_rejects_empty_partition():
    with pytest.raises(ValueError):
        split_indices(2, 0.1, 17)


def test_synthetic_data_does_not_use_global_rng():
    config = ExperimentConfig(synthetic_samples=64)
    first = build_loaders(config)
    torch.manual_seed(999)
    second = build_loaders(config)
    assert first.split == second.split
    images1, labels1 = next(iter(first.training))
    images2, labels2 = next(iter(second.training))
    assert torch.equal(images1, images2)
    assert torch.equal(labels1, labels2)
    assert not first.split["official_test_used"]


def test_split_fingerprint_changes_with_seed():
    config = ExperimentConfig(synthetic_samples=64)
    assert build_loaders(config).split["split_sha256"] != build_loaders(replace(config, seed=18)).split["split_sha256"]


def test_fashion_loader_only_constructs_training_dataset(monkeypatch):
    calls = []
    def fake_fashion(**kwargs):
        calls.append(kwargs)
        return TensorDataset(torch.zeros(100, 1, 28, 28), torch.arange(100) % 10)
    monkeypatch.setattr("torchvision.datasets.FashionMNIST", fake_fashion)
    bundle = build_loaders(ExperimentConfig(dataset="fashion_mnist"))
    assert len(calls) == 1
    assert calls[0]["train"] is True
    assert calls[0]["download"] is False
    assert len(bundle.training.dataset) == 90
    assert len(bundle.validation.dataset) == 10
