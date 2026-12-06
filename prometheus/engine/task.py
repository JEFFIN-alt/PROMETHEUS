"""Task-specific batch validation, loss, metrics and checkpoint selection."""
from dataclasses import dataclass
from typing import Protocol
import torch
from torch import nn
from .metadata import InputSpec, TargetSpec


class Task(Protocol):
    version: int
    selection_metric: str
    selection_direction: str

    def scientific_spec(self): ...
    def publication_metrics(self, namespace, training, validation): ...
    def new_metrics(self): ...
    def move_batch(self, inputs, targets, device): ...
    def validate_batch(self, inputs, targets) -> None: ...
    def validate_output(self, logits, targets) -> None: ...
    def loss(self, logits, targets): ...
    def accumulate(self, metrics, logits, targets, loss) -> None: ...
    def finalize(self, metrics) -> dict: ...
    def improved(self, value, best) -> bool: ...


@dataclass
class ClassificationMetrics:
    loss_sum: float = 0.0
    correct: int = 0
    count: int = 0


class ImageClassification:
    version = 1
    selection_metric = "loss"
    selection_direction = "min"

    def __init__(self, inputs: InputSpec, targets: TargetSpec):
        self.inputs = inputs
        self.targets = targets
        self.criterion = nn.CrossEntropyLoss()

    def scientific_spec(self):
        return {"id": self.targets.task, "version": self.version,
                "loss": {"id": "cross_entropy", "reduction": self.criterion.reduction,
                         "ignore_index": self.criterion.ignore_index, "weight": None,
                         "label_smoothing": self.criterion.label_smoothing},
                "metrics": ["sample_weighted_mean_loss", "top1_accuracy"],
                "selection": [self.selection_metric, self.selection_direction, "keep_first_tie"]}

    def validate_batch(self, inputs, targets):
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 4 or tuple(inputs.shape[1:]) != self.inputs.shape:
            raise ValueError(f"Expected image batch with sample shape {self.inputs.shape}")
        if not inputs.is_floating_point() or inputs.shape[0] == 0:
            raise ValueError("Expected a nonempty floating-point image batch")
        if (not isinstance(targets, torch.Tensor) or targets.dtype != torch.long
                or targets.shape != (inputs.shape[0],)):
            raise ValueError("Expected one int64 target index per image")
        low, high = torch.aminmax(targets)
        if low.item() < 0 or high.item() >= self.targets.num_classes:
            raise ValueError(f"Target indices must be in [0, {self.targets.num_classes})")

    def move_batch(self, inputs, targets, device):
        return inputs.to(device), targets.to(device)

    def validate_output(self, logits, targets):
        if (not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
                or logits.shape != (targets.shape[0], self.targets.num_classes)):
            raise ValueError(f"Expected one floating-point logit per class ({self.targets.num_classes})")

    def loss(self, logits, targets):
        return self.criterion(logits, targets)

    def new_metrics(self):
        return ClassificationMetrics()

    def accumulate(self, metrics, logits, targets, loss):
        count = targets.numel()
        metrics.count += count
        metrics.loss_sum += loss.item() * count
        metrics.correct += (logits.argmax(dim=1) == targets).sum().item()

    def finalize(self, metrics):
        if not metrics.count:
            raise RuntimeError("Cannot compute metrics for an empty loader")
        return {"loss": metrics.loss_sum / metrics.count, "accuracy": metrics.correct / metrics.count,
                "samples": metrics.count}

    def publication_metrics(self, namespace, training, validation):
        records = []
        units = {"loss": "nats", "accuracy": "fraction", "samples": "samples"}
        for partition, values in (("training", training), ("validation", validation)):
            for key, unit in units.items():
                records.append(dict(partition=partition, metric=f"{namespace}.{key}", version=self.version,
                                    value=values[key], unit=unit, count=values["samples"], seconds=None))
        return records

    def improved(self, value, best):
        return best is None or value < best


class AccuracyClassification(ImageClassification):
    selection_metric = "accuracy"
    selection_direction = "max"

    def improved(self, value, best):
        return best is None or value > best


TASKS = {"image_classification": ImageClassification, "classification_accuracy": AccuracyClassification}
