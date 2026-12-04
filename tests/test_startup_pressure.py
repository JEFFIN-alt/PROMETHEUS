import json

import pytest

from prometheus import experiment_a as a, startup_probe


@pytest.mark.parametrize("utc,amount,reason",[
    (99,1023,"below runtime reserve"), (90,2048,"stale"), (103,2048,"future-dated")])
def test_trigger(tmp_path,monkeypatch,utc,amount,reason):
    sample = dict(utc=utc,available=amount*a.MIB,on_ac=True,thermal=3)
    (tmp_path/".experiment-a-host.json").write_text(json.dumps(sample))
    monkeypatch.setattr(a.time,"time",lambda:100)
    with pytest.raises(a.HostPressure,match=reason) as caught:
        a.host_memory(directory=tmp_path)
    assert caught.value.evidence == dict(reason=str(caught.value),telemetry=sample,
        observed_utc=100,age_seconds=100-utc,required_bytes=1<<30)


@pytest.mark.parametrize("drop,rss",[(800,700),(700,800)])
def test_startup_headroom(tmp_path,monkeypatch,drop,rss):
    monkeypatch.setattr(a,"EXPERIMENTS",tmp_path)
    monkeypatch.setattr(a,"probe_profile",lambda:tmp_path/"profile")
    monkeypatch.setattr(a.time,"time",lambda:100)
    token="a"*32
    (tmp_path/"profile").write_text(json.dumps(dict(token=token,baseline_bytes=3000*a.MIB,
        minimum_bytes=(3000-drop)*a.MIB,rss_peak_bytes=rss*a.MIB)))
    a.gpu_scope.receipt_path(tmp_path,token,"closeout").write_text(json.dumps(dict(
        status=0,boot_id=a.gpu_scope.boot(),reservation=token,scope="linux_subreaper_echild_v1")))
    required=(1024+800+256)*a.MIB
    sample=dict(utc=100,available=required-1,on_ac=True,thermal=3)
    path=tmp_path/".experiment-a-host.json"
    path.write_text(json.dumps(sample))
    with pytest.raises(a.HostPressure,match="startup headroom") as caught:
        a.startup_admission()
    assert caught.value.evidence["required_bytes"]==required
    sample["available"]=required
    path.write_text(json.dumps(sample))
    assert a.startup_admission()==required


def test_probe_respects_reservation(tmp_path,monkeypatch):
    monkeypatch.setattr(a,"EXPERIMENTS",tmp_path)
    slot=tmp_path/".gpu-training.lock"
    slot.write_bytes(b"retained")
    with pytest.raises(RuntimeError,match="existing GPU reservation"):
        startup_probe.probe(tmp_path)
    assert list(tmp_path.iterdir())==[slot] and slot.read_bytes()==b"retained"
