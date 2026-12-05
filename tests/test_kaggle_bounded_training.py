from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import kaggle_bounded_training as policy


@pytest.fixture
def bounded(monkeypatch,tmp_path):
    runtime=policy.runtime
    monkeypatch.setenv("PROMETHEUS_PROFILE","kaggle-t4")
    monkeypatch.setenv("PROMETHEUS_CAMPAIGN_ID","0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("PROMETHEUS_NATIVE_OPERATION","bounded-training")
    monkeypatch.setattr(policy.gpu_scope,"clock",lambda:100)
    monkeypatch.setattr(runtime,"validate_contract",lambda:None)
    monkeypatch.setattr(runtime,"group_location",lambda:(tmp_path,tmp_path))
    sample=dict(available=3<<30,events={"oom":0,"memory_full_stall_us":0},
                limits={f"{tmp_path}:cpu.max":["400000","100000"],f"{tmp_path}:memory.max":str(30<<30)})
    monkeypatch.setattr(runtime,"host_sample",lambda:sample)
    return sample


def test_receipt_required(bounded,tmp_path):
    receipt=tmp_path/"profile"
    receipt.touch()
    def reject(path):
        assert path==receipt
        raise RuntimeError("invalid receipt")
    with pytest.raises(RuntimeError,match="invalid receipt"):
        policy.admit(SimpleNamespace(probe_profile=lambda:receipt,admit_profile=reject),1,90)


@pytest.mark.parametrize("op,start,seconds",[("probe",1,90),("run",1,90),
                                            ("bounded-training",101,90),("bounded-training",1,91)])
def test_wrong_grant(bounded,monkeypatch,op,start,seconds):
    monkeypatch.setenv("PROMETHEUS_NATIVE_OPERATION",op)
    with pytest.raises(RuntimeError,match="grant"):
        policy.admit(None,start,seconds)


def test_unbounded_container(bounded,tmp_path):
    bounded["limits"][f"{tmp_path}:memory.max"]="max"
    with pytest.raises(RuntimeError,match="finite"):
        policy.admit(None,1,90)


def test_pressure_stops_training(bounded):
    expected=dict(bounded,events=dict(bounded["events"]))
    bounded["events"]["memory_full_stall_us"]+=1
    with pytest.raises(RuntimeError,match="pressure"):
        policy.check_training_sample(expected,policy.time.monotonic())


def test_legacy_receipt_rejects_unreviewed_source(tmp_path):
    (tmp_path/"prometheus").mkdir()
    (tmp_path/"prometheus/native_runtime.py").write_text("changed")
    with pytest.raises(RuntimeError,match="compatibility"):
        policy.qualified_profile(SimpleNamespace(PROJECT=tmp_path,probe_profile=lambda:tmp_path/"absent"))
