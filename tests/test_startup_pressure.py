import hashlib
import json
import os
import subprocess
import sys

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
        minimum_bytes=(3000-drop)*a.MIB,rss_peak_bytes=rss*a.MIB,
        worker_tree_rss_peak_sampled_bytes=rss*a.MIB)))
    a.gpu_scope.receipt_path(tmp_path,token,"closeout").write_text(json.dumps(dict(
        status=0,boot_id=a.gpu_scope.boot(),reservation=token,scope="linux_subreaper_echild_v1",
        measurement_sha256=hashlib.sha256((tmp_path/"profile").read_bytes()).hexdigest())))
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


@pytest.mark.parametrize("field",["baseline_bytes","minimum_bytes","rss_peak_bytes",
                                  "worker_tree_rss_peak_sampled_bytes"])
def test_changed_or_missing_measurement(field):
    original = dict(baseline_bytes=3<<30,minimum_bytes=2<<30,rss_peak_bytes=100,
                    worker_tree_rss_peak_sampled_bytes=150)
    receipt = {"measurement_sha256":hashlib.sha256(json.dumps(original).encode()).hexdigest()}
    for modified in (dict(original,**{field:1}),{k:v for k,v in original.items() if k!=field}):
        with pytest.raises(RuntimeError,match="unauthenticated"):
            a.measured_headroom(modified,receipt,json.dumps(modified).encode())
    for bad in ({k:v for k,v in original.items() if k!=field}, dict(original,baseline_bytes=1)):
        raw = json.dumps(bad).encode()
        with pytest.raises(RuntimeError,match="Invalid"):
            a.measured_headroom(bad,{"measurement_sha256":hashlib.sha256(raw).hexdigest()},raw)


def test_probe_entry_admits_and_monitors_before_import(tmp_path):
    code = r"""
import io,json,runpy,sys,threading
events = []
class StopAtTorch:
    def find_spec(self, fullname, *args):
        if fullname == "torch":
            assert events[:2] == ["admit","sample"], events
            raise SystemExit(42)
sys.meta_path.insert(0,StopAtTorch())
from prometheus import experiment_a as a, native_runtime, gpu_scope
native_runtime.validate_host = lambda *args: None
gpu_scope.inherited_slot = lambda *_: {"reservation":"test"}
def memory(headroom=0, **kwargs):
    if headroom:
        assert headroom == 1024*a.MIB
        events.append("admit")
    else:
        assert threading.current_thread() is not threading.main_thread()
        events.append("sample")
    return 4<<30
a.host_memory = memory
sys.stdin = io.StringIO(json.dumps([sys.argv[1],"test",4<<30]))
sys.argv = ["prometheus.startup_probe","measure"]
runpy.run_module("prometheus.startup_probe",run_name="__main__")
"""
    result = subprocess.run([sys.executable,"-B","-c",code,str(tmp_path)],timeout=20,
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",PROMETHEUS_PROFILE="victus-wsl2"))
    assert result.returncode==42


def test_probe_respects_reservation(tmp_path,monkeypatch):
    monkeypatch.setattr(a,"EXPERIMENTS",tmp_path)
    slot=tmp_path/".gpu-training.lock"
    slot.write_bytes(b"retained")
    with pytest.raises(RuntimeError,match="existing GPU reservation"):
        startup_probe.probe(tmp_path)
    assert list(tmp_path.iterdir())==[slot] and slot.read_bytes()==b"retained"
