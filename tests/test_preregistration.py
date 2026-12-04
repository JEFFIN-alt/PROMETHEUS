import hashlib
import json
import os
import multiprocessing
from pathlib import Path
import sys

import pytest

from prometheus import experiment_a as campaign, preregistration as recovery


@pytest.fixture
def case(tmp_path,monkeypatch):
    monkeypatch.setattr(recovery,"PROJECT_ROOT",tmp_path)
    directory=tmp_path/"experiments"
    root=directory/"experiment-a"
    root.mkdir(parents=True)
    monkeypatch.setattr(campaign,"ROOT",root)
    monkeypatch.setattr(campaign,"EXPERIMENTS",directory)
    monkeypatch.setattr(campaign.gpu_scope,"clock",lambda:25)
    token="1"*32
    spec=[17,"full","linear-0.0005",4]
    name="candidate-00"
    def put(path,value):
        path.write_text(json.dumps(value))
    slot=directory/".gpu-training.lock"
    boot=campaign.gpu_scope.boot()
    put(slot,dict(device="cuda",output="experiments/experiment-a/"+name,boot_id=boot,
                  memory_root="experiments/experiment-a/memory",reservation=token,start_ns=20,startup_protocol=1,
                  pid=os.getpid(),start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                  pid_namespace=Path("/proc/self/ns/pid").stat().st_ino))
    (root/"campaign.lock").touch()
    put(root/"campaign.json",dict(start_ns=10,wall_ns=100,boot=boot,schedule=[spec]))
    intent=dict(name=name,start_ns=20,token=token,spec=spec,limit=1,deadline=10+10770*10**9,
                wall_deadline=100+10770*10**9)
    put(root/(name+".intent.json"),intent)
    (root/(name+".dispatched")).write_text(token)
    import time
    put(directory/".experiment-a-host.json",dict(utc=time.time(),available=5,on_ac=True,thermal=3))
    worker=multiprocessing.get_context("fork").Process(target=campaign.check_before_trainer,args=(intent,))
    worker.start()
    worker.join(5)
    assert worker.exitcode==75
    receipt=directory/f".gpu-{token}.closeout.json"
    put(receipt,dict(scope="linux_subreaper_echild_v1",reservation=token,boot_id=boot,
                     reservation_sha256=hashlib.sha256(slot.read_bytes()).hexdigest(),
                     start_ns=20,end_ns=30,upper_ns=10,status=75,worker_pid=worker.pid))
    put(root/(name+".failure.json"),dict(candidate=spec,decision="HOLD",supervisor_exit=1,
                                         receipt=receipt.name,elapsed_ns=21))
    return root,slot,receipt,token


def test_audited_release_and_retry(case):
    root,slot,receipt,token=case
    original={p:p.read_bytes() for p in root.iterdir()}
    evidence=recovery.review(token,"operator review")
    assert slot.stat().st_size and evidence["upper_ns"]==10
    assert recovery.review(token,"operator review",release=True)==evidence
    assert slot.stat().st_size==0
    assert recovery.review(token,"operator review",release=True)==evidence
    assert {p:p.read_bytes() for p in root.iterdir()}==original and receipt.is_file()


def test_interrupted_audit_retry(case,monkeypatch):
    root,slot,receipt,token=case
    persist=campaign.gpu_scope.persist
    def interrupt(path,data):
        persist(path,data)
        raise InterruptedError
    monkeypatch.setattr(campaign.gpu_scope,"persist",interrupt)
    with pytest.raises(InterruptedError):
        recovery.review(token,"approved",release=True)
    assert slot.stat().st_size
    monkeypatch.setattr(campaign.gpu_scope,"persist",persist)
    recovery.review(token,"approved",release=True)
    assert slot.stat().st_size==0


def test_subreaper_with_surviving_descendant(case):
    root,slot,receipt,token=case
    receipt.unlink()
    # Run the real child-subreaper in an isolated process; no GPU initialization.
    def supervise():
        child = "import time; time.sleep(0.8)"
        worker = f"import subprocess,sys; subprocess.Popen([sys.executable,'-c',{child!r}]); sys.exit(75)"
        with slot.open("rb") as handle:
            try:
                campaign.gpu_scope.supervise(root.parent,handle,[sys.executable,"-c",worker],b"",10)
            except RuntimeError as error:
                assert "surviving GPU descendant" in str(error)
            else:
                raise AssertionError("scope accepted surviving child")
        os.waitpid(-1,0)
    process=multiprocessing.get_context("fork").Process(target=supervise)
    process.start()
    process.join(5)
    assert process.exitcode==0 and not receipt.exists()
    with pytest.raises(ValueError,match="quiescence"):
        recovery.review(token,"operator review",release=True)


@pytest.mark.parametrize("fault",["receipt_hash","unreaped","pending_descendant","pid","legacy_exit",
                                  "cost","account","intent","store","output","missing_phase","active_slot"])
def test_refuses_ambiguous(case,fault):
    root,slot,receipt,token=case
    previous=slot.read_bytes()
    def change(path,**fields):
        path.write_text(json.dumps({**json.loads(path.read_bytes()),**fields}))
    if fault=="receipt_hash":
        change(receipt,reservation_sha256="0"*64)
    elif fault=="unreaped":
        change(receipt,scope="unknown")
    elif fault=="pending_descendant":
        receipt.unlink()  # The subreaper withholds closeout while a child survives.
    elif fault=="pid":
        change(receipt,worker_pid=os.getpid())
    elif fault=="legacy_exit":
        change(receipt,status=74)
    elif fault=="cost":
        change(receipt,upper_ns=0)
    elif fault=="account":
        change(root/"candidate-00.failure.json",elapsed_ns=1)
    elif fault=="intent":
        change(root/"candidate-00.intent.json",token="0"*32)
    elif fault=="store":
        (root/"memory").mkdir()
        (root/"memory/memory.sqlite3-journal").touch()
    elif fault=="output":
        (root/"candidate-00").mkdir()
    elif fault=="missing_phase":
        (root/"candidate-00.preregistration.json").unlink()
    else:
        with recovery.locked(slot):
            with pytest.raises(BlockingIOError):
                recovery.review(token,"operator review",release=True)
        assert slot.read_bytes()==previous
        return
    with pytest.raises((ValueError,OSError)):
        recovery.review(token,"operator review",release=True)
    assert slot.read_bytes()==previous
    assert not list(slot.parent.glob("*.prereg-clearance.json"))
