"""Versioned, explicitly registered model factories."""
from dataclasses import dataclass
from typing import Callable
from torch import nn
from .data import configured_input, numeric_targets
from .metadata import InputSpec, TargetSpec
from ..config import ExperimentConfig


class SmallCNN(nn.Module):
    def __init__(self, config, inputs=None, targets=None):
        super().__init__()
        inputs = configured_input(config) if inputs is None else inputs
        targets = numeric_targets(config) if targets is None else targets
        factor = 2 ** len(config.channels)
        if min(inputs.height, inputs.width) < factor:
            raise ValueError(f"SmallCNN requires height and width >= {factor} for {len(config.channels)} pooling stages")
        layers = []
        incoming = inputs.channels
        for channels in config.channels:
            layers.extend([nn.Conv2d(incoming, channels, kernel_size=3, padding=1),
                           nn.ReLU(), nn.MaxPool2d(2)])
            incoming = channels
        height, width = inputs.height // factor, inputs.width // factor
        pooled_h, pooled_w = min(4, height), min(4, width)
        # Fixed-window pooling preserves deterministic CUDA backward and legacy square math.
        self.features = nn.Sequential(*layers, nn.AvgPool2d(
            (height - pooled_h + 1, width - pooled_w + 1), stride=1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(incoming * pooled_h * pooled_w, config.hidden_features),
            nn.ReLU(), nn.Linear(config.hidden_features, targets.num_classes))

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


def linear_classifier(config, inputs, targets):
    return nn.Sequential(nn.Flatten(), nn.Linear(
        inputs.channels * inputs.height * inputs.width, targets.num_classes))


def cnn_parameters(config):
    return {"channels": config.channels, "hidden_features": config.hidden_features}


def no_parameters(config):
    return {}


@dataclass(frozen=True)
class ModelFamily:
    version: int
    factory: Callable[[ExperimentConfig, InputSpec, TargetSpec], nn.Module]
    parameters: Callable[[ExperimentConfig], dict] = no_parameters


MODEL_FAMILIES = {"small_cnn": ModelFamily(1, SmallCNN, cnn_parameters), "linear": ModelFamily(1, linear_classifier)}


def resolve_model(name, registry=None):
    registry = MODEL_FAMILIES if registry is None else registry
    if name not in registry:
        raise ValueError(f"Unknown model family: {name}")
    return registry[name]


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())
