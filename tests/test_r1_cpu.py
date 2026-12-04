"""Two training processes and an independent CPU reader, all on synthetic data."""
import json
import multiprocessing
import os
import random
from dataclasses import replace
import struct
import time
from unittest.mock import patch

import pytest
import numpy as np
import torch
from torch.utils.data import RandomSampler

from prometheus.engine import trainer
from prometheus.engine.data import build_loaders
from prometheus.engine.model import MODEL_FAMILIES, SmallCNN
from prometheus.engine.publication import Checkpoints, capture_state
from prometheus.engine.restoration import restore_cpu_latest
from prometheus.engine.task import TASKS
from prometheus.memory.repository import SQLiteExperimentStore
from prometheus.reproducibility import seed_everything
from test_memory_engine import small_config


class BufferedCNN(SmallCNN):
    def __init__(self, *args):
        super().__init__(*args)
        self.register_buffer("training_batches", torch.zeros((), dtype=torch.int64))

    def forward(self, inputs):
        if self.training:
            self.training_batches.add_(1)
            inputs = inputs + 0.01 * (torch.rand_like(inputs) + random.random() + np.random.random())
        return super().forward(inputs)


def train_fixture(root, interrupt, pause=None, output=None, resume=False):
    cfg = replace(small_config(root), epochs=4)
    if output:
        cfg = replace(cfg, output_dir=str(root / output))
    original = Checkpoints.publish
    order = []
    sampler_iter = RandomSampler.__iter__

    def trace(sampler):
        for index in sampler_iter(sampler):
            order.append(index)
            yield index

    def publish(self, owner, request, state, verify_final=None):
        result = original(self, owner, request, state, verify_final)
        (root / "run").write_text(owner.run_id)
        (root / f"order-{request['epoch']}").write_text(json.dumps(order))
        order.clear()
        if interrupt and request["epoch"] == 2:
            os._exit(73)
        return result

    models = dict(MODEL_FAMILIES)
    models["small_cnn"] = replace(models["small_cnn"], factory=BufferedCNN)
    with patch.object(Checkpoints, "publish", publish), patch.object(RandomSampler, "__iter__", trace):
        trainer.run_experiment(cfg, memory_root=root / "memory", models=models,
                               repetition=root.name, repetition_reason="CPU restoration fixture",
                               pause_after_epoch=pause, resume_run=(root / "run").read_text() if resume else None)


def test_two_pauses_and_fenced_successor_publication(tmp_path):
    reference, resumed = tmp_path / "reference", tmp_path / "resumed"
    reference.mkdir()
    resumed.mkdir()
    for root, pause, output, resume in ((reference, None, "all", False), (resumed, 1, "one", False),
                                       (resumed, 2, "two", True), (resumed, None, "three", True)):
        proc = multiprocessing.get_context("spawn").Process(
            target=train_fixture, args=(root, False, pause, output, resume))
        proc.start()
        try:
            proc.join(90)
            assert proc.exitcode == 0
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()
        result = json.loads((root / output / "result.json").read_bytes())
        assert result["status"] == ("interrupted" if pause else "completed")

    def chain(root):
        ck = Checkpoints(SQLiteExperimentStore(root / "memory/memory.sqlite3"))
        current = ck.records.progress((root / "run").read_text())["latest"]
        result = []
        while current:
            envelope = ck.open(current)
            result.append(envelope)
            current = envelope["publication"]["parent"]
            assert len(result) <= 4
        return list(reversed(result))

    baseline, recovered = chain(reference), chain(resumed)
    assert len(baseline) == len(recovered) == 4
    assert [p["publication"]["identity"]["fence"] for p in recovered] == [1, 2, 3, 3]
    for epoch, (a, b) in enumerate(zip(baseline, recovered), 1):
        assert (reference / f"order-{epoch}").read_bytes() == (resumed / f"order-{epoch}").read_bytes()
        for key in ("model", "optimizer", "random_state"):
            exact(a[key], b[key])
        for key in ("metrics", "selection", "best_value"):
            exact(a["publication"][key], b["publication"][key])


def exact(left, right):
    assert type(left) is type(right)
    if isinstance(left, torch.Tensor):
        assert left.shape == right.shape and left.dtype == right.dtype
        assert left.contiguous().numpy().tobytes() == right.contiguous().numpy().tobytes()
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            exact(a, b)
    elif isinstance(left, float):
        assert struct.pack("!d", left) == struct.pack("!d", right)
    else:
        assert left == right


def test_four_epoch_committed_cpu_restoration(tmp_path):
    reference, interrupted = [tmp_path / name for name in ("reference", "interrupted")]
    for root in (reference, interrupted):
        root.mkdir()
        proc = multiprocessing.get_context("spawn").Process(
            target=train_fixture, args=(root, root == interrupted))
        proc.start()
        try:
            proc.join(90)
            assert proc.exitcode == (73 if root == interrupted else 0)
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join()

    def reader(root):
        return Checkpoints(SQLiteExperimentStore(root / "memory/memory.sqlite3"))

    ck = reader(interrupted)
    run = (interrupted / "run").read_text()
    ref = reader(reference)
    fourth = ref.resolve((reference / "run").read_text(), "latest")
    third = ref.open(fourth["publication"]["parent"])
    cfg = replace(small_config(interrupted), epochs=4)
    seed_everything(cfg.seed, cfg.cpu_threads)
    data = build_loaders(cfg)
    model = BufferedCNN(cfg, data.metadata.inputs, data.metadata.targets)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    task = TASKS[cfg.task](data.metadata.inputs, data.metadata.targets)
    # Runtime/source/scientific resume identity is shared across repetitions.
    progress = restore_cpu_latest(ck, run, fourth["publication"]["identity"]["resume"],
                                  cfg, model, optimizer, data)
    assert progress["epoch"] == 2
    scientific = ck.records.contracts(ck.records.record(progress["latest"]))["experiment"]
    monitor = type("Monitor", (), {"sample": lambda self: None})()
    sampler_iter = RandomSampler.__iter__
    for epoch, expected in [(3, third), (4, fourth)]:
        order = []
        def trace(sampler):
            for index in sampler_iter(sampler):
                order.append(index)
                yield index
        with patch.object(RandomSampler, "__iter__", trace):
            training = trainer._phase(model, data.training, optimizer, torch.device("cpu"),
                                      time.perf_counter() + 30, monitor, task)
        validation = trainer._phase(model, data.validation, None, torch.device("cpu"),
                                    time.perf_counter() + 30, monitor, task)
        assert order == json.loads((reference / f"order-{epoch}").read_text())
        state = capture_state(model, optimizer, data, torch.device("cpu"), cfg, scientific)
        for key in ("model", "optimizer", "random_state"):
            exact(state[key], expected[key])
        rows = sorted(task.publication_metrics(cfg.task, training, validation),
                      key=lambda m: (m["partition"], m["metric"], m["version"]))
        exact(rows, expected["publication"]["metrics"])
    data.training.generator.manual_seed(12345)
    with pytest.raises(AssertionError):
        exact(data.training.generator.get_state(), fourth["random_state"]["training_loader"])
