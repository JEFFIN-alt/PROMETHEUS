"""Strict, dependency-light experiment configuration."""
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path

from .publication_policy import PublicationPolicy
from .hardware import HardwareProfile
from .device import validate_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Paths must be nonempty strings")
    path = (PROJECT_ROOT / value).resolve()
    if not path.is_relative_to(PROJECT_ROOT) or path == PROJECT_ROOT:
        raise ValueError("Data and output paths must be inside the project directory")
    return path


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "synthetic"
    device: str = "auto"
    seed: int = 17
    epochs: int = 1
    batch_size: int | None = None
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    validation_fraction: float = 0.1
    channels: tuple[int, ...] = (16, 32)
    hidden_features: int = 64
    image_size: int = 28
    num_classes: int = 10
    input_channels: int = 1
    image_height: int | None = None
    image_width: int | None = None
    synthetic_samples: int = 256
    cpu_threads: int | None = None
    num_workers: int | None = None
    max_seconds: float = 300.0
    minimum_free_disk_mb: int = 256
    setup_allocation_limit_bytes: int = 256 * 1024**2
    data_dir: str = "datasets"
    output_dir: str = "experiments/synthetic"
    download: bool = False

    model_family: str = "small_cnn"
    task: str = "image_classification"
    hardware_profile: HardwareProfile = field(default_factory=HardwareProfile)
    publication_policy: PublicationPolicy = field(default_factory=PublicationPolicy)
    schema_version: int = 1

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported configuration schema")
        for name in ("dataset", "model_family", "task"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty registry identifier")
        if isinstance(self.hardware_profile, dict):
            try:
                object.__setattr__(self, "hardware_profile", HardwareProfile(**self.hardware_profile))
            except TypeError as error:
                raise ValueError(f"Invalid hardware profile: {error}") from error
        if not isinstance(self.hardware_profile, HardwareProfile):
            raise ValueError("hardware_profile must be a profile object")
        for name in ("batch_size", "cpu_threads", "num_workers"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(self.hardware_profile, name))
        if isinstance(self.publication_policy, dict):
            try:
                object.__setattr__(self, "publication_policy", PublicationPolicy(**self.publication_policy))
            except TypeError as error:
                raise ValueError("Invalid checkpoint publication policy") from error
        if not isinstance(self.publication_policy, PublicationPolicy):
            raise ValueError("Expected checkpoint publication policy")
        validate_device(self.device)
        for name in ("epochs", "batch_size", "hidden_features", "image_size",
                     "num_classes", "synthetic_samples", "cpu_threads", "minimum_free_disk_mb",
                     "input_channels", "setup_allocation_limit_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")
        for name in ("image_height", "image_width"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if type(self.download) is not bool:
            raise ValueError("download must be a boolean")
        for name in ("learning_rate", "weight_decay", "validation_fraction", "max_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.max_seconds <= 0:
            raise ValueError("learning_rate/max_seconds must be > 0; weight_decay must be >= 0")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be strictly between 0 and 1")
        if not isinstance(self.channels, (tuple, list)) or not self.channels:
            raise ValueError("channels must contain convolution widths")
        if any(type(c) is not int or c <= 0 for c in self.channels):
            raise ValueError("channel widths must be positive integers")
        object.__setattr__(self, "channels", tuple(self.channels))
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least two")
        data, output = project_path(self.data_dir), project_path(self.output_dir)
        protected = (".git", ".venv", "prometheus", "tests", "docs", "configs", "scripts")
        for path in (data, output):
            if path.relative_to(PROJECT_ROOT).parts[0] in protected:
                raise ValueError("Data/output paths cannot target source or environment directories")
        if data == output or data.is_relative_to(output) or output.is_relative_to(data):
            raise ValueError("Data and output directories must not overlap")

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a JSON object")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        return cls(**values)

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
