from dataclasses import replace
import hashlib
import json
import os
import subprocess
import sys

import pytest

from prometheus import search, search_cuda as cuda
from prometheus.config import ExperimentConfig
from prometheus.memory import search_history
from prometheus.memory.search_history import SearchHistory, SearchHold
from prometheus.search_trainer import TrainerObjective
from test_r2_search import PLAN, SPACE, Synthetic, inline


def test_phase_identity_and_reserve(tmp_path, monkeypatch):
    plan = replace(PLAN, candidate_limit=1, validation_epochs=4, validation_trial_seconds=50)
    captured = []

    def evaluate(objective, request, deadline):
        cuda.check_dispatch(request, root)
        with pytest.raises(SearchHold, match="frozen ledger grant"):
            cuda.check_dispatch(dict(request, epochs=9), root)
        captured.append((request["phase"], request["epochs"], request["evaluation"], deadline))
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", evaluate)
    with pytest.raises(ValueError, match="shared time budget"):
        replace(plan, validation_trial_seconds=61)
    root = tmp_path / "phase"
    report = search.run_search(root, SPACE, plan, Synthetic())
    assert [(phase, epochs) for phase, epochs, _, _ in captured] == [("search", 1), ("validation", 4)]
    assert captured[0][2] != captured[1][2]
    assert [row["deadline"] - row["started"] > 40 * 10**9 for row in report["evaluations"]] == [False, True]
    assert search.run_search(root, SPACE, plan, Synthetic(), resume=True) == report
    assert len(captured) == 2


def test_resume_remaining_validation_inside_reserve(tmp_path, monkeypatch):
    now = [10**9]
    monkeypatch.setattr(search, "clock", lambda: now[0])
    monkeypatch.setattr(search_history, "clock", lambda: now[0])
    monkeypatch.setattr(search, "supervise", inline)
    plan = replace(PLAN, candidate_limit=1, validation_epochs=4, validation_seeds=(9, 10),
                   validation_trial_seconds=40, reserve_seconds=90)
    original = SearchHistory.issue

    def pause_before_last(self, evaluation, phase, candidate, seed, deadline):
        if phase == "validation" and seed == 10:
            raise KeyboardInterrupt
        return original(self, evaluation, phase, candidate, seed, deadline)

    root = tmp_path / "validate"
    with monkeypatch.context() as pause:
        pause.setattr(SearchHistory, "issue", pause_before_last)
        with pytest.raises(KeyboardInterrupt):
            search.run_search(root, SPACE, plan, Synthetic())
    now[0] += 160 * 10**9
    report = search.run_search(root, SPACE, plan, Synthetic(), resume=True)
    assert [row["seed"] for row in report["evaluations"]] == [3, 9, 10]
    assert report["validation_mean"] is not None


@pytest.mark.parametrize("task,metric,direction", [
    ("image_classification", "loss", "min"), ("classification_accuracy", "accuracy", "max")])
def test_calibrated_phases_publish_verified_cpu_checkpoints(tmp_path, monkeypatch, task, metric, direction):
    import torch
    from prometheus.engine.data import DatasetSource
    from prometheus.engine.metadata import DatasetMetadata, InputSpec, TargetSpec
    from prometheus import search_trainer

    class LocalPool:
        def load(self, cfg):
            count = {"a_quarter": 4, "a_full": 16}[cfg.dataset]
            ids = list(range(count)) + [16, 17, 18, 19]
            images = torch.arange(20, dtype=torch.float32).view(20, 1, 1, 1).expand(-1, 1, 8, 8)[ids] / 20
            labels = torch.arange(20)[ids] % 2
            metadata = DatasetMetadata(cfg.dataset, 1, {}, InputSpec(1, 8, 8),
                TargetSpec(cfg.task, ("zero", "one")), len(ids), "official_training", {})
            return DatasetSource(torch.utils.data.TensorDataset(images, labels), metadata, tuple(map(str, ids)),
                                 ("training",)*count + ("validation",)*4, (images, labels))

    monkeypatch.setattr(search_trainer, "CalibrationFashion", LocalPool)
    monkeypatch.setattr(search, "supervise", inline)
    plan = replace(PLAN, candidate_limit=1, validation_epochs=4, direction=direction)
    space = replace(SPACE, families=("linear",))
    objective = TrainerObjective(ExperimentConfig(dataset="a_quarter", device="cpu", image_size=8,
        num_classes=2, num_workers=0, cpu_threads=1, batch_size=4, task=task), 101, metric)
    root = tmp_path / "phase"
    report = search.run_search(root, space, plan, objective)
    screening, validation = report["evaluations"]
    first, final = (row["outcome"]["evidence"] for row in (screening, validation))
    if metric == "accuracy":
        assert first["loss"] >= 0 and final["loss"] >= 0
        assert all(0 <= row["outcome"]["score"] <= 1 for row in (screening, validation))
    assert first["dataset"] != final["dataset"] and first["split"] != final["split"]
    assert first["checkpoint"] != final["checkpoint"]
    assert search.run_search(root, space, plan, objective, resume=True) == report


def test_torch_free_supervisor_import():
    code = """
import sys
from prometheus import search, search_cuda, experiment_a
from prometheus.startup_probe import check_container
from scripts.kaggle_bounded_training import admit_resources
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=20,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))


def test_calibrated_adapter_rejects_unapproved_input_before_open(monkeypatch):
    from prometheus import calibration_data

    def unexpected_open(*args, **kwargs):
        pytest.fail("An unapproved dataset reached the filesystem")

    monkeypatch.setattr(calibration_data.os, "open", unexpected_open)
    adapter = calibration_data.CalibrationFashion()
    for cfg in (ExperimentConfig(dataset="a_quarter", download=True),
                ExperimentConfig(dataset="fashion_mnist")):
        with pytest.raises(ValueError, match="Unsupported calibration data"):
            adapter.load(cfg)


def test_watchdog_rejects_events_and_marks_gaps(monkeypatch):
    from types import SimpleNamespace

    telemetry = dict(available=2 << 30, events={"oom": 0}, limits={}, disk_free=3 << 30)
    expected = dict(events={"oom": 0}, limits={})
    now = 0
    monkeypatch.setattr(cuda, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(cuda.runtime, "contract", lambda: expected)
    monkeypatch.setattr(cuda.runtime, "host_sample", lambda: telemetry)
    monitor = cuda.watchdog(SimpleNamespace(native_memory=lambda: None))
    assert monitor() == 2 << 30
    now = 0.3
    telemetry["events"] = {"oom": 1}
    with pytest.raises(RuntimeError, match="pressure"):
        monitor()
    telemetry["events"] = expected["events"]
    now = 1
    assert monitor() == 2 << 30
    now = 2.01
    with pytest.raises(SearchHold, match="telemetry gap"):
        monitor()


def test_closeout_rejects_tampering_and_budget_overrun(tmp_path, monkeypatch):
    monkeypatch.setattr(cuda, "EXPERIMENTS", tmp_path)
    root = tmp_path / "search"
    root.mkdir()
    dest = {"boot": "fixture"}
    request = dict(root=str(root), evaluation="a"*64, token="b"*32, deadline=100,
                   context={"execution": {"destination": dest}})
    outcome = dict(state="COMPLETE", score=1, evidence={})
    measured = cuda.outcome_path(request)
    measured.write_text(json.dumps(dict(token=request["token"], evaluation=request["evaluation"],
                                        destination=dest, outcome=outcome)))
    receipt = cuda.scope.receipt_path(tmp_path, request["token"], "closeout")
    proof = dict(status=0, scope="linux_subreaper_echild_v1", reservation=request["token"],
                 boot_id="fixture", start_ns=1, end_ns=90, upper_ns=89,
                 measurement_sha256=hashlib.sha256(measured.read_bytes()).hexdigest())
    receipt.write_text(json.dumps(proof))
    assert cuda.closed_outcome(request) == outcome
    with pytest.raises(SearchHold, match="bounded closeout"):
        cuda.closed_outcome(dict(request, deadline=89))
    measured.write_text(measured.read_text() + " ")
    with pytest.raises(SearchHold, match="bounded closeout"):
        cuda.closed_outcome(request)
