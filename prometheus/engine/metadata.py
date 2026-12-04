"""Versioned image dataset and classification target descriptions."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class InputSpec:
    channels: int
    height: int
    width: int

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.channels, self.height, self.width)):
            raise ValueError("Input channels, height and width must be positive integers")

    @property
    def shape(self):
        return self.channels, self.height, self.width


@dataclass(frozen=True)
class TargetSpec:
    task: str
    classes: tuple[str, ...]

    def __post_init__(self):
        if len(self.classes) < 2 or any(not isinstance(c, str) or not c for c in self.classes):
            raise ValueError("Target schema requires at least two class names")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("Target class names must be unique")

    @property
    def num_classes(self):
        return len(self.classes)

    def as_dict(self):
        return {"task": self.task, "encoding": "zero_based_class_index",
                "num_classes": self.num_classes,
                "class_to_index": {name: i for i, name in enumerate(self.classes)}}


@dataclass(frozen=True)
class DatasetMetadata:
    adapter_id: str
    adapter_version: int
    identity: dict
    inputs: InputSpec
    targets: TargetSpec
    sample_count: int
    source_partition: str
    preprocessing: dict
    schema_version: int = 1

    def __post_init__(self):
        if not self.adapter_id or type(self.adapter_version) is not int or self.adapter_version < 1:
            raise ValueError("Dataset metadata requires an adapter ID and positive version")
        if not isinstance(self.inputs, InputSpec) or not isinstance(self.targets, TargetSpec):
            raise ValueError("Dataset metadata requires validated input and target schemas")
        if type(self.sample_count) is not int or self.sample_count < 2:
            raise ValueError("Dataset must contain at least two samples")
        if not self.source_partition or self.schema_version != 1:
            raise ValueError("Invalid dataset partition or metadata schema version")

    def as_dict(self):
        return {**asdict(self), "input_shape": self.inputs.shape, "targets": self.targets.as_dict()}
