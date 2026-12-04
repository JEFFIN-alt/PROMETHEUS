import pytest
import torch
from prometheus.config import ExperimentConfig
from prometheus.engine.model import SmallCNN, parameter_count


@pytest.mark.parametrize("channels,size,classes", [((8,), 28, 10), ((16, 32), 28, 10), ((4, 8, 16), 32, 3)])
def test_valid_classification_logits(channels, size, classes):
    model = SmallCNN(ExperimentConfig(channels=channels, image_size=size, num_classes=classes))
    logits = model(torch.zeros(2, 1, size, size))
    assert logits.shape == (2, classes)
    assert torch.isfinite(logits).all()


def test_parameter_count_matches_manual_calculation():
    # Conv1 160; Conv2 4640; FC1 32832; FC2 650.
    assert parameter_count(SmallCNN(ExperimentConfig())) == 38282
