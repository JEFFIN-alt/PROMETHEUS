from types import SimpleNamespace

import pytest

from scripts import kaggle_bounded_training as policy


@pytest.fixture
def campaign(tmp_path,monkeypatch):
    a = SimpleNamespace(ROOT=tmp_path,DURATION=10800,CAP=1<<30,size=lambda _:0)
    state = dict(grant=dict(operation="experiment-a",elapsed_seconds=10800,bytes=1<<30),
                 campaign_id=tmp_path.name,boot="same",destination={},start_ns=1,wall_ns=1)
    monkeypatch.setenv("PROMETHEUS_NATIVE_OPERATION","experiment-a")
    monkeypatch.setenv("PROMETHEUS_PROFILE","kaggle-t4")
    monkeypatch.setattr(policy.runtime,"contract",lambda:{})
    monkeypatch.setattr(policy.gpu_scope,"boot",lambda:"same")
    monkeypatch.setattr(policy.gpu_scope,"clock",lambda:100*10**9)
    monkeypatch.setattr(policy.time,"time_ns",lambda:100*10**9)
    return a,state


def test_campaign_uses_measured_admission_beyond_synthetic_window(campaign,monkeypatch):
    a,state=campaign
    monkeypatch.setattr(policy,"admit_resources",lambda _: "measured")
    assert policy.admit_campaign(a,state)=="measured"
    assert not policy.runtime.bounded_training() and not policy.runtime.kaggle_probe()


@pytest.mark.parametrize("fault",["probe","bounded-training","boot","campaign_id","destination",
                                  "grant","wall","monotonic","storage"])
def test_campaign_denies_invalid_authority_or_budget(campaign,monkeypatch,fault):
    a,state=campaign
    if fault in ("probe","bounded-training"):
        monkeypatch.setenv("PROMETHEUS_NATIVE_OPERATION",fault)
    elif fault=="wall":
        monkeypatch.setattr(policy.time,"time_ns",lambda:10800*10**9)
    elif fault=="monotonic":
        monkeypatch.setattr(policy.gpu_scope,"clock",lambda:10800*10**9)
    elif fault=="storage":
        a.size=lambda _:a.CAP
    else:
        state[fault]="wrong"
    monkeypatch.setattr(policy,"admit_resources",lambda _:pytest.fail("unexpected admission"))
    with pytest.raises(RuntimeError,match="HOLD"):
        policy.admit_campaign(a,state)
