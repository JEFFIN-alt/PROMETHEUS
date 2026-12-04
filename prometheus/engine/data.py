"""Resolve dataset adapters into disjoint, reproducible training/validation loaders."""
from dataclasses import dataclass
from math import prod
from typing import Protocol
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from ..config import ExperimentConfig, project_path
from ..reproducibility import canonical_digest
from .metadata import DatasetMetadata, InputSpec, TargetSpec

CLASSIFICATION = "image_classification"
PARTITION_ROLES = frozenset({"train_pool", "training", "validation", "held_out", "official_test"})


def split_indices(size: int, validation_fraction: float, seed: int):
    count = int(size * validation_fraction)
    if size < 2 or not 0 < validation_fraction < 1 or not 1 <= count < size:
        raise ValueError("Training and validation partitions must both be nonempty")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[count:], order[:count]


@dataclass(frozen=True)
class DatasetSource:
    dataset: Dataset
    metadata: DatasetMetadata
    sample_ids: tuple[str, ...]
    partition_roles: tuple[str, ...]
    raw_tensors: tuple[torch.Tensor, torch.Tensor] | None = None


class DatasetAdapter(Protocol):
    def load(self, config: ExperimentConfig) -> DatasetSource: ...


def configured_input(config):
    return InputSpec(config.input_channels, config.image_height or config.image_size,
                     config.image_width or config.image_size)


def numeric_targets(config):
    return TargetSpec(CLASSIFICATION, tuple(str(i) for i in range(config.num_classes)))


def synthetic_tensor_bytes(config):
    return config.synthetic_samples * (4 * prod(configured_input(config).shape) + 8)


class SyntheticAdapter:
    def load(self, config):
        estimated = synthetic_tensor_bytes(config)
        if estimated > config.setup_allocation_limit_bytes:
            raise ValueError(f"Estimated synthetic tensor allocation ({estimated} bytes) exceeds "
                             f"the setup allocation limit ({config.setup_allocation_limit_bytes} bytes)")
        inputs, targets = configured_input(config), numeric_targets(config)
        generator = torch.Generator().manual_seed(config.seed)
        images = torch.rand(config.synthetic_samples, *inputs.shape, generator=generator, dtype=torch.float32)
        labels = torch.randint(targets.num_classes, (config.synthetic_samples,), generator=generator, dtype=torch.int64)
        metadata = DatasetMetadata(
            "synthetic", 1, {"name": "synthetic", "generator_version": 1, "seed": config.seed,
                             "samples": len(images), "shape": inputs.shape, "estimated_tensor_bytes": estimated},
            inputs, targets, len(images), "generated",
            {"id": "uniform_float32", "range": [0, 1], "augmentation": None})
        return DatasetSource(TensorDataset(images, labels), metadata,
                             tuple(f"synthetic:{i}" for i in range(len(images))),
                             ("train_pool",) * len(images), (images, labels))


class FashionMNISTAdapter:
    CLASSES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
               "Shirt", "Sneaker", "Bag", "Ankle boot")

    def load(self, config):
        from torchvision.datasets import FashionMNIST
        from torchvision.transforms import ToTensor

        inputs = InputSpec(1, 28, 28)
        if configured_input(config) != inputs or config.num_classes != len(self.CLASSES):
            raise ValueError("Fashion-MNIST requires 28 × 28 grayscale input and 10 classes")
        try:
            dataset = FashionMNIST(root=str(project_path(config.data_dir)), train=True,
                                   download=config.download, transform=ToTensor())
        except RuntimeError as error:
            raise RuntimeError("Fashion-MNIST is unavailable locally or could not be loaded") from error
        metadata = DatasetMetadata(
            "fashion_mnist", 1, {"name": "FashionMNIST", "partition": "official_training",
                                 "samples": len(dataset)},
            inputs, TargetSpec(CLASSIFICATION, self.CLASSES), len(dataset), "official_training",
            {"id": "torchvision.ToTensor", "range": [0, 1], "augmentation": None})
        return DatasetSource(dataset, metadata,
                             tuple(f"fashion_mnist:train:{i}" for i in range(len(dataset))),
                             ("train_pool",) * len(dataset),
                             (dataset.data, dataset.targets) if hasattr(dataset, "data") else None)


DATASET_ADAPTERS = {"synthetic": SyntheticAdapter(), "fashion_mnist": FashionMNISTAdapter()}


@dataclass
class DataBundle:
    training: DataLoader
    validation: DataLoader
    generator: torch.Generator
    split: dict
    metadata: DatasetMetadata
    source: DatasetSource


def build_loaders(config: ExperimentConfig, adapters=None) -> DataBundle:
    registry = DATASET_ADAPTERS if adapters is None else adapters
    if config.dataset not in registry:
        raise ValueError(f"Unknown dataset adapter: {config.dataset}")
    source = registry[config.dataset].load(config)
    dataset, metadata, sample_ids = source.dataset, source.metadata, source.sample_ids
    if metadata.adapter_id != config.dataset:
        raise ValueError("Dataset metadata adapter ID does not match its registry ID")
    if any(type(key) is not str or not key for key in sample_ids):
        raise ValueError("Stable sample IDs must be nonempty strings")
    if metadata.sample_count != len(dataset) or len(sample_ids) != len(dataset) or len(set(sample_ids)) != len(dataset):
        raise ValueError("Adapter must provide one unique stable sample ID per sample")
    if metadata.targets.task != config.task:
        raise ValueError(f"Dataset requires task {metadata.targets.task}, got {config.task}")
    roles = source.partition_roles
    if not isinstance(roles, tuple) or len(roles) != len(dataset):
        raise ValueError("Adapter must declare exactly one partition role per sample")
    members = {role: [] for role in sorted(PARTITION_ROLES)}
    for index, role in enumerate(roles):
        if not isinstance(role, str) or role not in PARTITION_ROLES:
            raise ValueError(f"Unknown or ambiguous dataset partition role at index {index}")
        members[role].append(index)
    pool = members["train_pool"]
    if pool:
        if members["training"] or members["validation"]:
            raise ValueError("Cannot mix a train_pool with explicit training or validation roles")
        tr, va = split_indices(len(pool), config.validation_fraction, config.seed)
        training, validation = [pool[i] for i in tr], [pool[i] for i in va]
        strategy = "torch_randperm_v1"
    else:
        training, validation = members["training"], members["validation"]
        if not training or not validation:
            raise ValueError("Explicit partitions require both training and validation samples")
        strategy = "adapter_declared_v1"
    generator = torch.Generator().manual_seed(config.seed)
    evaluation_generator = torch.Generator().manual_seed(config.seed)
    common = {"batch_size": config.batch_size, "num_workers": config.num_workers, "pin_memory": False}
    indices = {"training": training, "validation": validation}
    assignments = {role: [sample_ids[i] for i in values] for role, values in indices.items()}
    return DataBundle(
        DataLoader(Subset(dataset, training), shuffle=True, generator=generator, **common),
        DataLoader(Subset(dataset, validation), shuffle=False, generator=evaluation_generator, **common),
        generator,
        {"schema_version": 1, "dataset": metadata.identity, "seed": config.seed,
         "strategy": strategy, "source_partition": metadata.source_partition,
         "declared_partition_sample_ids": {role: [sample_ids[i] for i in ids]
                                           for role, ids in members.items()}, "training_indices": training,
         "validation_indices": validation, "sample_ids": assignments,
         "split_sha256": canonical_digest(indices), "assignments_sha256": canonical_digest(assignments),
         "official_test_used": any(roles[i] == "official_test" for i in training + validation),
         "preprocessing": metadata.preprocessing},
        metadata, source,
    )
