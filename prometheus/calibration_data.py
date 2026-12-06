"""Experiment A's two training-only Fashion-MNIST views."""
import hashlib
from math import prod
import os
import random
import struct

import torch

from .engine.data import CLASSIFICATION, DatasetSource, FashionMNISTAdapter
from .engine.metadata import DatasetMetadata, InputSpec, TargetSpec
from .reproducibility import canonical_digest


FILES = (
    ("train-images-idx3-ubyte", (2051, 60000, 28, 28), "c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888"),
    ("train-labels-idx1-ubyte", (2049, 60000), "bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9"),
)


def partitions(labels):
    full, quarter, validation = [], [], []
    split, subset = random.Random(101), random.Random(103)
    groups = [[] for _ in range(10)]
    for i, label in enumerate(labels):
        if type(label) is not int or not 0 <= label < 10:
            raise ValueError("Invalid training class")
        groups[label].append(i)
    for members in groups:
        if not members or len(members) % 40:
            raise ValueError("Expected class counts divisible by 40")
        split.shuffle(members)
        boundary = len(members) // 10
        validation.extend(members[:boundary])
        train = members[boundary:]
        full.extend(train)
        subset.shuffle(train)
        quarter.extend(train[:len(train)//4])
    return sorted(full), sorted(quarter), sorted(validation)


class Images:
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index].unsqueeze(0).float().div_(255), int(self.labels[index])


class CalibrationFashion:
    def load(self, config):
        from .config import project_path
        if config.dataset not in ("a_full", "a_quarter") or config.download:
            raise ValueError("Unsupported calibration data configuration")
        root = project_path(config.data_dir) / "FashionMNIST/raw"
        if root.resolve() != root:
            raise ValueError("Unexpected training data path")
        arrays = []
        for name, header, digest in FILES:
            path = root / name
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                raw = stream.read(4*len(header) + prod(header[1:]) + 1)
            if hashlib.sha256(raw).hexdigest() != digest or not raw.startswith(struct.pack(">"+"I"*len(header), *header)):
                raise ValueError(f"Training input failed identity check: {name}")
            arrays.append(torch.frombuffer(bytearray(raw[4*len(header):]), dtype=torch.uint8))
        images, labels = arrays[0].view(-1,28,28), arrays[1]
        full, quarter, val = partitions(labels.tolist())
        train = full if config.dataset == "a_full" else quarter
        ids = train + val
        pixels, targets = images[ids], labels[ids]
        meta = DatasetMetadata(config.dataset, 1, {"training_ids": canonical_digest(train),
            "validation_ids": canonical_digest(val), "source": [f[2] for f in FILES]}, InputSpec(1,28,28),
            TargetSpec("classification_accuracy" if config.task == "classification_accuracy" else CLASSIFICATION,
                       FashionMNISTAdapter.CLASSES), len(ids), "official_training",
            {"id":"uint8_to_unit_float32", "augmentation":None})
        return DatasetSource(Images(pixels, targets), meta, tuple(str(i) for i in ids),
                             ("training",)*len(train) + ("validation",)*len(val), (pixels, targets))
