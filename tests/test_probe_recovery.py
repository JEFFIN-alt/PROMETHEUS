import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from prometheus import gpu_scope as scope, startup_probe as probe
from prometheus.preregistration import locked


TOKEN = "a"*32


@pytest.fixture
def closed(tmp_path):
    directory = tmp_path/"experiments"
    root = directory/("startup-"+"b"*32)
    root.mkdir(parents=True)
    end = scope.clock()
    record = dict(reservation=TOKEN,start_ns=end-1000,device="cuda",runtime="0"*64,
                  pid=2147483647,start_ticks=10,boot_id=scope.boot(),
                  pid_namespace=Path("/proc/self/ns/pid").stat().st_ino,
                  output="experiments/"+root.name,memory_root="experiments/"+root.name+"/memory")
    slot = directory/".gpu-training.lock"
    slot.write_text(json.dumps(record))
    proof = dict(reservation=TOKEN,start_ns=record["start_ns"],end_ns=end,upper_ns=1000,
                 status=74,worker_pid=2147483646,scope="linux_subreaper_echild_v1",
                 boot_id=scope.boot(),reservation_sha256=hashlib.sha256(slot.read_bytes()).hexdigest())
    closeout = scope.receipt_path(directory,TOKEN,"closeout")
    scope.persist(closeout,proof)
    scope.persist(root/"container-rejection.json",dict(reason=probe.GAP))
    return directory,slot,closeout,root


def test_closed_gap_recovery_is_durable_and_idempotent(closed):
    directory,slot,closeout,root = closed
    original = slot.read_bytes()
    evidence = closeout.read_bytes()
    with locked(slot):
        with pytest.raises(BlockingIOError):
            probe.recover_gap(directory,TOKEN)
    result = probe.recover_gap(directory,TOKEN)
    assert slot.read_bytes()==b"" and bytes.fromhex(result["reservation_hex"])==original
    assert closeout.read_bytes()==evidence and result["upper_ns"]==1000
    assert result==probe.recover_gap(directory,TOKEN)


@pytest.mark.parametrize("defect",["charge","hash","live","scope","training","extra","reason"])
def test_uncertain_gap_preserves_reservation(closed,defect):
    directory,slot,closeout,root = closed
    proof = json.loads(closeout.read_bytes())
    if defect=="training":
        record = json.loads(slot.read_bytes())
        record["output"]="experiments/candidate-00"
        slot.write_text(json.dumps(record))
        proof["reservation_sha256"]=hashlib.sha256(slot.read_bytes()).hexdigest()
    elif defect=="extra":
        (root/"measurement.json").write_text("{}")
    elif defect=="reason":
        (root/"container-rejection.json").write_text('{"reason":"OOM"}')
    else:
        key,value = {"charge":("upper_ns",0),"hash":("reservation_sha256","x"),
                     "live":("worker_pid",os.getpid()),"scope":("scope","unknown")}[defect]
        proof[key]=value
    closeout.write_text(json.dumps(proof))
    original = slot.read_bytes()
    with pytest.raises(ValueError):
        probe.recover_gap(directory,TOKEN)
    assert slot.read_bytes()==original


def test_watchdog_retains_one_second_limit(tmp_path,monkeypatch):
    ticks = iter([0,.2,1.1])
    monkeypatch.setattr(probe.time,"monotonic",lambda:next(ticks))
    monkeypatch.setattr(probe.native_runtime,"contract",lambda:{})
    monkeypatch.setattr(probe.native_runtime,"host_sample",lambda:{})
    with pytest.raises(RuntimeError,match="gap"):
        probe.pressure_watchdog(tmp_path)()
    evidence = json.loads((tmp_path/"supervisor-rejection.json").read_bytes())
    assert evidence["gap_seconds"]==1.1
    assert evidence["read_seconds"]==pytest.approx(.9)


def test_supervisor_samples_during_worker_gil_stall(tmp_path):
    # PyDLL retains the worker GIL throughout usleep, like a blocking extension import.
    code = """
import sys,time
from pathlib import Path
from prometheus import gpu_scope as scope
d=Path(sys.argv[1])
ticks=[]
def sample():
    ticks.append(time.monotonic())
    return 2**31
with scope.reservation(d,"cuda",dict(reservation="a"*32,start_ns=scope.clock())) as handle:
    scope.supervise(d,handle,[sys.executable,"-c","import ctypes; ctypes.PyDLL(None).usleep(1300000)"],
                    b"",10,watchdog=sample)
assert len(ticks)>=5 and max(b-a for a,b in zip(ticks,ticks[1:]))<1
"""
    subprocess.run([sys.executable,"-B","-c",code,str(tmp_path)],check=True,timeout=15)
