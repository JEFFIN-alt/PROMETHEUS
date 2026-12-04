import base64
import hashlib
import json
import os
from pathlib import Path

import pytest

from prometheus import retirement as r


@pytest.fixture
def case(tmp_path,monkeypatch):
    directory=tmp_path/"experiments"
    root=directory/r.ROOT
    root.mkdir(parents=True)
    monkeypatch.setattr(r,"PROJECT_ROOT",tmp_path)
    record=dict(reservation=r.TOKEN,start_ns=110,boot_id="previous",pid=31)
    slot=directory/r.SLOT
    slot.write_text(json.dumps(record))
    proof=dict(reservation=r.TOKEN,reservation_sha256=hashlib.sha256(slot.read_bytes()).hexdigest(),
               status=74,start_ns=110,end_ns=120,upper_ns=10,worker_pid=32,
               boot_id="previous",scope="linux_subreaper_echild_v1")
    data={r.CLOSEOUT:proof,r.HOST:dict(available=90),
          "experiment-a/campaign.json":dict(start_ns=100,wall_ns=123,boot="previous",schedule=[["pilot"]]),
          "experiment-a/candidate-00.intent.json":dict(spec=["pilot"],start_ns=110,deadline=200,token=r.TOKEN),
          "experiment-a/candidate-00.failure.json":dict(candidate=["pilot"],decision="HOLD",elapsed_ns=22,
                                                        receipt=r.CLOSEOUT),
          "experiment-a/candidate-00.pressure.json":dict(reason="pressure")}
    for name,value in data.items():
        (directory/name).write_text(json.dumps(value))
    (root/"candidate-00.dispatched").write_text(r.TOKEN)
    (root/"campaign.lock").touch()
    pins={key:hashlib.sha256((directory/key).read_bytes()).hexdigest() for key in r.PINS}
    monkeypatch.setattr(r,"PINS",pins)
    return directory


def test_retire_archive_and_replay(case,monkeypatch):
    slot=case/r.SLOT
    original={name:(case/name).read_bytes() for name in r.PINS}
    assert r.retire("operator")=="eligible for retirement (read-only)"
    assert not (case/r.RECEIPT).exists() and slot.read_bytes()==original[r.SLOT]
    assert r.retire("operator",apply=True)=="retired"
    audit=(case/r.RECEIPT).read_bytes()
    receipt=json.loads(audit)
    assert receipt["registration"]=="unresolved" and receipt["elapsed_at_failure_ns"]==22
    for name,data in original.items():
        assert base64.b64decode(receipt["files"][name])==data
        assert (case/name).read_bytes()==(b"" if name==r.SLOT else data)
    assert r.retire("operator",apply=True)=="retired" and (case/r.RECEIPT).read_bytes()==audit
    from prometheus import experiment_a as campaign
    monkeypatch.setattr(campaign,"EXPERIMENTS",case)
    monkeypatch.setattr(campaign,"ROOT",case/r.ROOT)
    for action in (campaign.campaign,campaign.run):
        with pytest.raises(ValueError,match="retired"):
            action()
    with pytest.raises(ValueError,match="retired"):
        campaign.dispatch({})
    with pytest.raises(ValueError,match="retired"):
        r.guard(case,case/r.ROOT/"memory")
    r.guard(case,case/"independent-store")


def test_interrupted_publication(case,monkeypatch):
    persist=r.gpu_scope.persist
    def interrupt(path,payload):
        persist(path,payload)
        raise InterruptedError
    monkeypatch.setattr(r.gpu_scope,"persist",interrupt)
    with pytest.raises(InterruptedError):
        r.retire("approved",apply=True)
    assert (case/r.RECEIPT).exists() and (case/r.SLOT).stat().st_size
    monkeypatch.setattr(r.gpu_scope,"persist",persist)
    assert r.retire("approved",apply=True)=="retired"


@pytest.mark.parametrize("name",list(r.PINS))
def test_tampered_evidence(case,name):
    with (case/name).open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError,match="hash mismatch"):
        r.retire("operator",apply=True)
    assert (case/r.SLOT).stat().st_size and not (case/r.RECEIPT).exists()


@pytest.mark.parametrize("name",[r.SLOT,"experiment-a/campaign.lock"])
def test_active_owner(case,name):
    with r.locked(case/name),pytest.raises(BlockingIOError):
        r.retire("operator",apply=True)
    assert not (case/r.RECEIPT).exists()


def test_ambiguous_charge(case):
    path=case/"experiment-a/candidate-00.failure.json"
    obj=json.loads(path.read_bytes())
    obj["elapsed_ns"]=1
    path.write_text(json.dumps(obj))
    r.PINS["experiment-a/"+path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="ambiguous accounting"):
        r.retire("approved",apply=True)


def test_additional_store_evidence(case):
    (case/r.ROOT/"memory").mkdir()
    with pytest.raises(ValueError,match="unexpected or missing"):
        r.retire("operator",apply=True)


def test_live_process(case,monkeypatch):
    monkeypatch.setattr(r.gpu_scope,"boot",lambda:"previous")
    slot=case/r.SLOT
    record=json.loads(slot.read_bytes())
    record.update(pid_namespace=Path("/proc/self/ns/pid").stat().st_ino,pid=os.getpid())
    slot.write_text(json.dumps(record))
    r.PINS[r.SLOT]=hashlib.sha256(slot.read_bytes()).hexdigest()
    path=case/r.CLOSEOUT
    proof=json.loads(path.read_bytes())
    proof["reservation_sha256"]=r.PINS[r.SLOT]
    path.write_text(json.dumps(proof))
    r.PINS[r.CLOSEOUT]=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="PID still present"):
        r.retire("approved",apply=True)
