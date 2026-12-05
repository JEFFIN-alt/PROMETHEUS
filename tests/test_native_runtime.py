"""Destination qualification uses generated /proc, cgroup and GPU telemetry."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from prometheus import experiment_a as campaign, native_runtime as native, startup_probe

GPU = "GPU-01234567-89ab-cdef-0123-456789abcdef"
GIB = 1 << 30


@pytest.fixture
def hierarchy(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "meminfo").write_text("MemAvailable: 12582912 kB\n")
    (proc / "vmstat").write_text("oom_kill 4\n")
    root = tmp_path / "cgroup"
    leaf = root / "container" / "worker"
    leaf.mkdir(parents=True)
    (root / "cgroup.controllers").write_text("memory cpu io")
    (root / "cgroup.subtree_control").touch()
    for group in (leaf, leaf.parent):
        for name, value in {"memory.max":str(8*GIB), "memory.high":"max",
                            "memory.current":str(GIB), "cpu.max":"max 100000",
                            "memory.events":"oom 2\noom_kill 1\n"}.items():
            (group/name).write_text(value)
    (leaf/"memory.pressure").write_text("full avg10=0.00 total=0")
    return dict(root=root, leaf=leaf, proc=proc, affinity=6)


def test_hierarchy_limits(tmp_path, hierarchy):
    parent = hierarchy["leaf"].parent
    (parent/"memory.high").write_text(str(6*GIB))
    (parent/"memory.current").write_text(str(3*GIB))
    (parent/"cpu.max").write_text("250000 100000")
    result = native.linux_sample(tmp_path, **hierarchy)
    assert result["available"] == 3*GIB and result["cpu_threads"] == 2
    assert result["disk_free"] > 0 and result["events"][f"{parent}:oom"] == 2
    (parent/"memory.max").write_text(str(2*GIB))
    assert native.linux_sample(tmp_path, **hierarchy)["available"] == 0
    hierarchy["affinity"] = 1
    assert native.linux_sample(tmp_path, **hierarchy)["cpu_threads"] == 1


@pytest.mark.parametrize("file", ["memory.current","memory.high","memory.events","cpu.max","memory.pressure"])
def test_missing_telemetry(tmp_path, hierarchy, file):
    (hierarchy["leaf"]/file).unlink()
    with pytest.raises(FileNotFoundError):
        native.linux_sample(tmp_path, **hierarchy)


def test_hidden_cgroup_ancestors_block_qualification(monkeypatch):
    files = {"/proc/self/cgroup":"0::/worker\n",
             "/proc/self/mountinfo":"10 1 0:2 /other /sys/fs/cgroup ro - cgroup2 cgroup rw\n"}
    monkeypatch.setattr(Path,"read_text",lambda path:files[str(path)])
    with pytest.raises(RuntimeError,match="ancestor"):
        native.group_location()


@pytest.mark.parametrize("visible", ["memory.max","cpu.max"])
def test_kaggle_root_limits_do_not_prove_ancestor_headroom(monkeypatch,visible):
    files = {"/proc/self/cgroup":"0::/\n",
             "/proc/self/mountinfo":"10 1 0:2 / /sys/fs/cgroup ro - cgroup2 cgroup rw,nsdelegate\n"}
    monkeypatch.setattr(Path,"read_text",lambda path:files[str(path)])
    monkeypatch.setattr(Path,"exists",lambda path:path.name==visible)
    with pytest.raises(RuntimeError,match="ancestor"):
        native.group_location()


def test_kaggle_cpu_launcher_independent_of_resource_admission(tmp_path):
    # Run the real preflight, replacing only host detection and the recursive pytest call.
    (tmp_path/"sitecustomize.py").write_text(
        "import os\nfrom prometheus import native_runtime as n\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'\n"
        "n.validate_host=lambda *args: None\n"
        "def unavailable(): raise RuntimeError('hidden ancestors')\n"
        "n.host_sample=unavailable\n")
    wrapper = tmp_path/"python"
    wrapper.write_text('#!/bin/bash\nif [[ "$*" == "-B -m pytest -q -p no:cacheprovider -m not cuda tests" ]]; then '
                       'echo CPU_SUITE_SELECTED; exit 0; fi\nexec "$TEST_PYTHON" "$@"\n')
    wrapper.chmod(0o700)
    env = dict(os.environ,TEST_PYTHON=sys.executable,PATH=str(tmp_path)+":"+os.environ["PATH"],
               PYTHONPATH=os.pathsep.join((str(tmp_path),str(native.PROJECT))))
    result = subprocess.run(["bash","scripts/qualify_kaggle.sh","cpu"],cwd=native.PROJECT,
                            env=env,text=True,capture_output=True,timeout=60,check=True)
    assert '"gpu_admission": "unevaluated"' in result.stdout
    assert "CPU_SUITE_SELECTED" in result.stdout


@pytest.mark.parametrize("name,release,kaggle", [
    ("victus-wsl2","microsoft-standard-WSL2",False), ("native-linux","6.18",False),
    ("kaggle-t4","6.18",True)])
def test_destination_profiles(name, release, kaggle):
    canonical = Path("/kaggle/working/prometheus")
    native.validate_host(name, release, kaggle, canonical)
    with pytest.raises(RuntimeError, match="profile"):
        native.validate_host(name, release, not kaggle, canonical)
    if kaggle:
        with pytest.raises(RuntimeError, match="canonical"):
            native.validate_host(name, release, kaggle, canonical.parent/"other")


def test_uuid_binding_before_import():
    code = ("import os,sys; from prometheus.native_runtime import select_uuid; "
            "select_uuid(sys.argv[1]); assert os.environ['CUDA_VISIBLE_DEVICES']==sys.argv[1]; "
            "assert 'torch' not in sys.modules")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU)
    subprocess.run([sys.executable,"-B","-c",code,GPU],check=True,env=env)
    # The test process already imported torch. A later visibility change is unsafe.
    with pytest.raises(RuntimeError,match="before importing"):
        native.select_uuid(GPU)
    for mask in ("-1", "0", "GPU-bad,"+GPU):
        result = subprocess.run([sys.executable,"-B","-c",code,GPU],capture_output=True,
                                env=dict(env,CUDA_VISIBLE_DEVICES=mask))
        assert result.returncode and b"visibility" in result.stderr


def gpu():
    return dict(uuid=GPU,model="Tesla T4",driver="580.1",total=15*GIB,free=12*GIB,temperature=45)


@pytest.fixture
def destination(monkeypatch):
    expected = dict(profile="kaggle-t4",gpu={k:gpu()[k] for k in ("uuid","model","driver","total")},
                    cpu_threads=3,events={"oom":2},limits={"affinity_cpus":3})
    monkeypatch.setenv("PROMETHEUS_PROFILE","kaggle-t4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES",GPU)
    monkeypatch.setenv("PROMETHEUS_NATIVE_CONTRACT",json.dumps(expected))
    monkeypatch.setattr(native,"gpu_sample",lambda *_:gpu())
    return expected


@pytest.mark.parametrize("profile,op,allowed",[
    ("kaggle-t4","probe",True),("kaggle-t4","run",False),("native-linux","probe",False)])
def test_kaggle_probe_namespace_scope(monkeypatch,profile,op,allowed):
    monkeypatch.setenv("PROMETHEUS_PROFILE",profile)
    monkeypatch.setenv("PROMETHEUS_NATIVE_OPERATION",op)
    files={"/proc/self/cgroup":"0::/","/proc/self/mountinfo":
           "10 1 0:2 / /sys/fs/cgroup ro - cgroup2 cgroup rw,nsdelegate",
           "/sys/fs/cgroup/cgroup.procs":str(os.getpid())}
    monkeypatch.setattr(Path,"read_text",lambda path:files[str(path)])
    monkeypatch.setattr(Path,"exists",lambda path:path.name=="memory.max")
    if allowed:
        assert native.group_location()==(Path("/sys/fs/cgroup"),)*2
    else:
        with pytest.raises(RuntimeError,match="ancestor"):
            native.group_location()


def test_kaggle_probe_container_pressure(hierarchy,tmp_path,monkeypatch):
    monkeypatch.setenv("PROMETHEUS_PROFILE","kaggle-t4")
    monkeypatch.setenv("PROMETHEUS_NATIVE_OPERATION","probe")
    root=hierarchy["leaf"]
    hierarchy["root"]=root
    (root/"cpu.max").write_text("400000 100000")
    sample=lambda: native.linux_sample(tmp_path,**hierarchy)
    expected=sample()
    assert expected["available"]==7*GIB and expected["limits"]["ancestor_limits"]=="unverified"
    startup_probe.check_container(sample(),expected)
    (root/"memory.pressure").write_text("full avg10=0.0 total=1")
    with pytest.raises(RuntimeError,match="pressure"):
        startup_probe.check_container(sample(),expected)
    (root/"memory.max").write_text("max")
    with pytest.raises(ValueError,match="Finite"):
        sample()
    (root/"memory.max").write_text(str(8*GIB))
    (root/"cpu.max").write_text("max 100000")
    with pytest.raises(ValueError,match="Finite"):
        sample()


def test_logical_device_verification(destination):
    props = SimpleNamespace(uuid=GPU[4:], major=7, minor=5)
    cuda = SimpleNamespace(get_device_properties=lambda _:props,device_count=lambda:1)
    native.verify_cuda(cuda)
    props.uuid = "other-device"
    with pytest.raises(RuntimeError,match="logical device"):
        native.verify_cuda(cuda)
    props.uuid = GPU[4:]
    cuda.device_count = lambda:2
    with pytest.raises(RuntimeError,match="logical device"):
        native.verify_cuda(cuda)


def test_native_admission_requires_reserve_and_oom_continuity(monkeypatch,destination):
    sample = dict(available=GIB+256*native.MIB, events={"oom":2}, cpu_threads=3,
                  limits=destination["limits"],disk_free=3*GIB)
    monkeypatch.setattr(native,"host_sample",lambda:dict(sample))
    assert campaign.host_memory(256*native.MIB)==sample["available"]
    sample["available"] -= 1
    with pytest.raises(campaign.HostPressure,match="effective Linux memory") as rejected:
        campaign.host_memory(256*native.MIB)
    assert rejected.value.evidence["telemetry"]["available"]==sample["available"]
    sample["events"]["oom"] += 1
    with pytest.raises(campaign.HostPressure,match="OOM"):
        campaign.host_memory()
    sample.update(events={"oom":2},disk_free=GIB)
    with pytest.raises(campaign.HostPressure,match="disk"):
        campaign.host_memory()


def test_invalid_gpu_telemetry(monkeypatch):
    for model,temp,free in (("Tesla T4","N/A","15000"),("other","40","15000"),
                            ("Tesla T4","85","15000"),("Tesla T4","40","17000")):
        row = f"{GPU}, {model}, 580.1, 16000, {free}, {temp}"
        monkeypatch.setattr(subprocess,"check_output",lambda *a,**k:row)
        with pytest.raises((ValueError,RuntimeError)):
            native.gpu_sample(GPU,"kaggle-t4")


def test_probe_receipt_bound_to_destination_and_reservation(tmp_path,monkeypatch,destination):
    monkeypatch.setattr(campaign,"EXPERIMENTS",tmp_path)
    path = tmp_path/"profile"
    monkeypatch.setattr(campaign,"probe_profile",lambda:path)
    monkeypatch.setattr(campaign,"host_memory",lambda headroom:headroom)
    token = "b"*32
    profile = dict(token=token,destination=destination,reservation_sha256="1"*64,
                   baseline_bytes=4*GIB,minimum_bytes=3*GIB,rss_peak_bytes=GIB,
                   worker_tree_rss_peak_sampled_bytes=2*GIB)
    path.write_text(json.dumps(profile))
    receipt = campaign.gpu_scope.receipt_path(tmp_path,token,"closeout")
    proof = dict(status=0,boot_id=campaign.gpu_scope.boot(),reservation=token,
                 reservation_sha256="2"*64,scope="linux_subreaper_echild_v1")
    receipt.write_text(json.dumps(proof))
    with pytest.raises(RuntimeError,match="reservation"):
        campaign.startup_admission()
    proof["reservation_sha256"]=profile["reservation_sha256"]
    proof["measurement_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(proof))
    assert campaign.startup_admission()==2*GIB+256*native.MIB
    profile["destination"]=dict(destination,boot="other")
    path.write_text(json.dumps(profile))
    with pytest.raises(RuntimeError,match="destination"):
        campaign.startup_admission()


def test_native_scope_and_registration(tmp_path,monkeypatch,destination):
    monkeypatch.setattr(campaign,"EXPERIMENTS",tmp_path)
    monkeypatch.setenv("PROMETHEUS_CAMPAIGN_ID","../experiment-a")
    with pytest.raises(ValueError,match="identifier"):
        native.campaign_path(tmp_path)
    monkeypatch.setenv("PROMETHEUS_CAMPAIGN_ID","a"*32)
    root = native.campaign_path(tmp_path)
    monkeypatch.setattr(campaign,"ROOT",root)
    monkeypatch.setattr(native,"destination",lambda:destination)
    # Pause at first admission, after durable registration but before probe or dispatch.
    monkeypatch.setattr(campaign,"schedule",lambda:[(17,"full","linear-0.0005",4)])
    monkeypatch.setattr(campaign,"source_signature",lambda:"test-source")
    monkeypatch.setattr(campaign.subprocess,"check_output",lambda *a,**k:"test-head")
    root.mkdir()
    with pytest.raises(RuntimeError,match="paused"):
        campaign.campaign([True])
    origin = (root/"campaign.json").read_bytes()
    assert json.loads(origin)["destination"]==destination
    with pytest.raises(FileExistsError):
        campaign.run()
    monkeypatch.setattr(native,"destination",lambda:dict(destination,pid_ns=-1))
    with pytest.raises(RuntimeError,match="identity"):
        campaign.campaign([True])
    assert (root/"campaign.json").read_bytes()==origin
    slot = tmp_path/".gpu-training.lock"
    slot.write_bytes(b"unresolved")
    with pytest.raises(RuntimeError,match="reservation"):
        startup_probe.probe(tmp_path)
    assert slot.read_bytes()==b"unresolved"
