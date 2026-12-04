"""Offline calibration checks using generated pixels and simulated candidate results."""
from dataclasses import replace
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from prometheus import calibration_data as data
from prometheus import experiment_a as campaign
from prometheus.calibration_scores import PANEL, compare, evaluate, nominate, schedule
from prometheus.engine.data import build_loaders
from prometheus.engine.trainer import run_experiment
from test_memory_engine import small_config


def training_fixture(tmp_path):
    directory = tmp_path/"data/FashionMNIST/raw"
    directory.mkdir(parents=True)
    files = []
    for entry, header, body in [
            (data.FILES[0], (2051,400,28,28), bytes(range(245))*1280),
            (data.FILES[1], (2049,400), bytes(range(10))*40)]:
        raw = struct.pack(">"+"I"*len(header),*header)+body
        (directory/entry[0]).write_bytes(raw)
        files.append((entry[0],header,hashlib.sha256(raw).hexdigest()))
    return directory,files


def test_training_only_and_seed_independent(tmp_path, monkeypatch):
    directory,files = training_fixture(tmp_path)
    monkeypatch.setattr(data,"FILES",files)
    opened = set()
    real_open = data.os.open
    def audit_open(path, *args, **kwargs):
        if isinstance(path, (str,Path)) and Path(path).parent == directory:
            assert Path(path).name in {entry[0] for entry in files}
            opened.add(Path(path).name)
        return real_open(path,*args,**kwargs)
    monkeypatch.setattr(data.os,"open",audit_open)
    cfg = replace(small_config(tmp_path),dataset="a_full",image_size=28,data_dir=str(tmp_path/"data"),
                  validation_fraction=0.1,model_family="linear",batch_size=32)
    registry = {pool:data.CalibrationFashion() for pool in ("a_full","a_quarter")}
    full = build_loaders(cfg,registry)
    quarter = build_loaders(replace(cfg,dataset="a_quarter",seed=43),registry)
    assert full.split["sample_ids"]["validation"] == quarter.split["sample_ids"]["validation"]
    large = set(full.split["sample_ids"]["training"])
    small = set(quarter.split["sample_ids"]["training"])
    assert len(large)==360 and len(small)==90 and small < large
    assert len(quarter.validation.dataset)==40 and small.isdisjoint(quarter.split["sample_ids"]["validation"])
    for c in range(10):
        assert sum(int(s)%10==c for s in small)==9
    assert build_loaders(replace(cfg,seed=29),registry).split["sample_ids"]==full.split["sample_ids"]
    result = run_experiment(cfg,adapters=registry)
    assert result["status"]=="completed" and result["official_test_used"] is False
    assert opened=={entry[0] for entry in files}
    assert result["checkpoint_validation"]["latest"]["passed"]
    (directory/files[1][0]).write_bytes(b"damaged")
    with pytest.raises(ValueError,match="identity"):
        data.CalibrationFashion().load(cfg)


def test_matrix_and_proxy_decisions():
    jobs = schedule()
    assert len(set(jobs))==len(jobs)==48 and len(PANEL)==8
    assert all(s!=43 for s,*_ in jobs[:32]) and all(s==43 for s,*_ in jobs[32:])
    rows = []
    for s,p,k,_ in jobs:
        score = list(PANEL).index(k)/10
        t = 2 if p=="full" else 1
        rows.append(dict(seed=s,pool=p,candidate=k,scores=[score]*4,epoch_seconds=[t]*4,elapsed=4*t+1))
    choice = nominate(rows[:32])
    assert choice["proxy"]==["quarter",1]
    extra = [dict(candidate=k,scores=[list(PANEL).index(k)/10],elapsed=2) for k in
             ("linear-0.0005","cnn8-0.0005","cnn16x32-0.0005")]
    assert evaluate(rows,choice,extra)["accepted_proxy"]==choice["proxy"]
    slow = [dict(r,elapsed=9) for r in extra]
    assert evaluate(rows,choice,slow)["accepted_proxy"] is None
    holdout = [dict(r,scores=[1-r["scores"][0]]*4)
               if r["pool"]=="quarter" and r["seed"]==43 else r for r in rows]
    assert evaluate(holdout,choice,extra)["holdout_comparisons"]["quarter-1"]["rho"] < 0
    assert evaluate(holdout,choice,extra)["accepted_proxy"] is None
    extra[0]["scores"]=[1]
    assert evaluate(rows,choice,extra)["accepted_proxy"] is None
    vals = dict.fromkeys(PANEL,1)
    tied = compare(vals,vals)
    assert tied["rho"] is None and tied["top_two"][0]==sorted(PANEL)[:2]
    assert set(tied["boundary_ties"][0])==set(PANEL)
    with pytest.raises(ValueError,match="Incomplete"):
        compare({},vals)


def test_admission_conserves_budget():
    state={"start_ns":1,"boot":"same"}
    args=("same",1,0,4<<30,100)
    assert campaign.admission(state,*args)==10770
    for invalid in [("new",1,0,4<<30,1),("same",0,0,4<<30,1),
                    ("same",10800*10**9,0,4<<30,1),("same",1,campaign.CAP,4<<30,1),
                    ("same",1,0,2<<30,1)]:
        with pytest.raises(RuntimeError):
            campaign.admission(state,*invalid)


def test_interrupted_candidate_never_relaunches(tmp_path,monkeypatch):
    root=tmp_path/"experiment-a"
    root.mkdir()
    monkeypatch.setattr(campaign,"ROOT",root)
    monkeypatch.setattr(campaign,"EXPERIMENTS",tmp_path)
    monkeypatch.setattr(campaign,"startup_admission",lambda: 4<<30)
    monkeypatch.setattr(campaign.shutil,"disk_usage",lambda _: SimpleNamespace(free=4<<30))
    monkeypatch.setattr(campaign.subprocess,"check_output",lambda *args,**kwargs:"test-head")
    def crash(*args,**kwargs):
        raise RuntimeError("injected process loss")
    monkeypatch.setattr(campaign.subprocess,"run",crash)
    with pytest.raises(RuntimeError,match="injected"):
        campaign.campaign()
    original=(root/"campaign.json").read_bytes()
    with pytest.raises(RuntimeError,match="unresolved"):
        campaign.campaign()
    assert original==(root/"campaign.json").read_bytes()


def test_latency_uses_fixed_batches_and_synchronization():
    import torch
    calls, fences = [], []
    def forward(batch):
        assert torch.is_inference_mode_enabled()
        calls.append(batch.shape[0])
    measured = campaign.inference_latency(forward,list(torch.zeros(32,1,28,28)),"cpu",
                                          lambda: fences.append(True))
    assert calls == [1]*60 + [32]*60 and len(fences)==106
    assert all(v["p95_ms"]>=v["median_ms"]>=0 and v["transfer_ms"]>=0 for v in measured.values())


def test_restart_aggregates_once_after_proven_closeout(tmp_path,monkeypatch):
    root = tmp_path/"experiment-a"
    root.mkdir()
    clock = [1000*10**9]
    calls, paused = [], []
    monkeypatch.setattr(campaign,"ROOT",root)
    monkeypatch.setattr(campaign,"EXPERIMENTS",tmp_path)
    monkeypatch.setattr(campaign,"startup_admission",lambda: 4<<30)
    monkeypatch.setattr(campaign.shutil,"disk_usage",lambda _: SimpleNamespace(free=4<<30))
    monkeypatch.setattr(campaign.gpu_scope,"clock",lambda: clock[0])
    monkeypatch.setattr(campaign.gpu_scope,"boot",lambda: "same")
    monkeypatch.setattr(campaign.time,"time_ns",lambda: clock[0])
    monkeypatch.setattr(campaign.subprocess,"check_output",lambda *a,**k:"fixed-head")

    def conduct(cmd, *, input, **kwargs):
        job = json.loads(input)
        calls.append(job["name"])
        seed,pool,key,epochs = job["spec"]
        if seed==43:
            assert (root/"nomination.json").exists()
        epoch_cost = 2 if pool=="full" else 1
        duration = (epochs*epoch_cost+1)*10**9
        clock[0] += duration
        directory = root/job["name"]
        directory.mkdir()
        campaign.gpu_scope.persist(directory/"measurement.json",{
            "candidate":key,"pool":pool,"seed":seed,"epoch_seconds":[epoch_cost]*epochs,
            "scores":[list(PANEL).index(key)/10]*epochs,"split":{"training_ids":pool,"validation_ids":"fixed"}})
        receipt = campaign.gpu_scope.receipt_path(tmp_path,job["token"],"closeout")
        campaign.gpu_scope.persist(receipt,{"reservation":job["token"],"status":0,
            "scope":"linux_subreaper_echild_v1","start_ns":job["start_ns"],"end_ns":clock[0],
            "upper_ns":duration,"boot_id":"same"})
        if len(calls)==1:
            paused.append(True)

    monkeypatch.setattr(campaign.subprocess,"run",conduct)
    with pytest.raises(RuntimeError,match="paused"):
        campaign.campaign(paused)
    origin = (root/"campaign.json").read_bytes()
    clock[0] += 50*10**9
    campaign.campaign()
    result = campaign.read(root/"summary.json")
    assert result["completed"]==len(set(calls))==len(calls)==51
    assert result["accepted_proxy"]==["quarter",1]
    assert result["elapsed_seconds"]==(clock[0]-json.loads(origin)["start_ns"])/1e9
    campaign.campaign()
    assert len(calls)==51 and (root/"campaign.json").read_bytes()==origin


# Exercise A's worker in the same fresh, subreaper-owned process used for calibration.
# Only pixels, output location and the Windows-side telemetry feed are test fixtures.
def synthetic_gpu_process(stage):
    request = json.load(sys.stdin)
    campaign.ROOT = Path(request["root"])
    campaign.MEMORY = campaign.ROOT/"memory"
    job = request["job"]
    if stage=="worker":
        data.FILES = request["files"]
        campaign.host_memory = lambda: 4<<30
        campaign.worker(job,data_dir=str(campaign.ROOT/"data"))
        return
    real_supervise = campaign.gpu_scope.supervise
    def supervise(directory,handle,command,payload,limit):
        return real_supervise(directory,handle,synthetic_command("worker"),json.dumps(request).encode(),limit)
    campaign.gpu_scope.supervise = supervise
    campaign.dispatch(job)


def synthetic_command(stage):
    return [sys.executable,"-B","-c",
            "import sys;sys.path.insert(0,'tests');from test_experiment_a import synthetic_gpu_process;"
            "synthetic_gpu_process(sys.argv[1])",stage]


@pytest.mark.cuda
def test_supervised_synthetic_calibration_worker(tmp_path):
    import torch
    import time
    if not torch.cuda.is_available() or "RTX 2050" not in torch.cuda.get_device_name():
        pytest.skip("Victus calibration GPU unavailable")
    _,files = training_fixture(tmp_path)
    start = campaign.gpu_scope.clock()
    job = {"token":uuid4().hex,"spec":[17,"quarter","linear-0.0005",1],"name":"candidate-00",
           "start_ns":start,"deadline":start+90*10**9,"wall_deadline":time.time_ns()+90*10**9,"limit":90}
    window = (campaign.DURATION-30)*10**9
    campaign.gpu_scope.persist(tmp_path/"campaign.json",{"boot":campaign.gpu_scope.boot(),
        "source":campaign.source_signature(),"start_ns":job["deadline"]-window,"wall_ns":job["wall_deadline"]-window})
    campaign.gpu_scope.persist(tmp_path/"candidate-00.intent.json",job)
    subprocess.run(synthetic_command("supervise"),cwd=campaign.PROJECT,check=True,text=True,
                   input=json.dumps({"root":str(tmp_path),"files":files,"job":job}),timeout=105)
    observed = campaign.read(tmp_path/"candidate-00/measurement.json")
    assert observed["verified_checkpoints"]["latest"]["passed"] and observed["verified_checkpoints"]["best"]["passed"]
    assert set(observed["latency"])=={"1","32"} and len(observed["scores"])==1
    assert observed["host"]["count"]>0 and observed["resources"]["peak_cuda_allocated_bytes"]>0
    proof = campaign.read(campaign.gpu_scope.receipt_path(campaign.EXPERIMENTS,job["token"],"closeout"))
    assert proof["status"]==0 and 0 < proof["upper_ns"] <= 90*10**9
