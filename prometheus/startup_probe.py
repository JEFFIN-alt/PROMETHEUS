"""One bounded, training-free startup measurement under the real R1 GPU slot."""
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import re
import sys
import threading
import time
from uuid import uuid4

from . import experiment_a as a, gpu_scope, native_runtime


def check_container(sample, expected):
    if (sample["available"] < 1<<30 or sample["events"] != expected["events"]
            or sample["limits"] != expected["limits"]):
        raise RuntimeError("HOLD: container reserve, pressure, OOM counters or limits changed")


GAP = "HOLD: container telemetry gap exceeded one second"


def pressure_watchdog(directory):
    expected = native_runtime.contract()
    previous = time.monotonic()

    def sample():
        nonlocal previous
        started = time.monotonic()
        reading = native_runtime.host_sample()
        finished = time.monotonic()
        if finished-previous > 1:
            gpu_scope.persist(directory/"supervisor-rejection.json",dict(
                reason=GAP,gap_seconds=finished-previous,read_seconds=finished-started))
            raise RuntimeError(GAP)
        check_container(reading,expected)
        previous = finished
        return reading["available"]

    return sample


def measure(directory, token, baseline):
    scope = gpu_scope.inherited_slot(a.EXPERIMENTS)
    if scope["reservation"] != token:
        raise RuntimeError("Probe reservation mismatch")
    native = native_runtime.profile() != "victus-wsl2"
    binding = {}
    if native:
        native_runtime.validate_contract()
        if scope.get("runtime") != native_runtime.signature():
            raise RuntimeError("HOLD: probe reservation destination mismatch")
        raw = gpu_scope.read_bytes(a.EXPERIMENTS/".gpu-training.lock")
        binding = dict(destination=native_runtime.contract(),
                       reservation_sha256=hashlib.sha256(raw).hexdigest())
    a.host_memory(1024*a.MIB,directory=directory)
    minimum = baseline
    import psutil
    worker = psutil.Process()
    tree_peak = 0
    stop = threading.Event()
    ready = threading.Event()
    pressure_ready = threading.Event()
    pressure_minimum = baseline

    def watch_pressure():
        nonlocal pressure_minimum
        expected = native_runtime.contract()
        while not stop.is_set():
            try:
                sample = native_runtime.host_sample()
                check_container(sample,expected)
                pressure_minimum = min(pressure_minimum,sample["available"])
                pressure_ready.set()
            except Exception as error:
                try:
                    gpu_scope.persist(directory/"container-rejection.json",{"reason":str(error)})
                finally:
                    os._exit(74)
            stop.wait(0.2)

    pressure_thread = None
    if native_runtime.kaggle_probe():
        pressure_thread = threading.Thread(target=watch_pressure,daemon=True)
        pressure_thread.start()

    def monitor():
        nonlocal minimum, tree_peak
        while not stop.is_set():
            try:
                minimum = min(minimum,a.host_memory(directory=directory))
                rss = worker.memory_info().rss
                for child in worker.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                tree_peak = max(tree_peak,rss)
                ready.set()
            except Exception as error:
                try:
                    gpu_scope.persist(directory/"rejection.json",
                                      getattr(error,"evidence",{"reason":str(error)}))
                finally:
                    os._exit(74)
            stop.wait(0.2)

    thread = threading.Thread(target=monitor,daemon=True)
    thread.start()
    try:
        if not ready.wait(8) or (pressure_thread and not pressure_ready.wait(1)):
            raise RuntimeError("HOLD: startup monitor unavailable")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch
        if native:
            torch.set_num_threads(native_runtime.contract()["cpu_threads"])
        torch.cuda.init()
        native_runtime.verify_cuda(torch.cuda)
        # Match the real worker's imports and exercise the two full-pool pilot models.
        from .engine import trainer
        from .calibration_data import CalibrationFashion
        from .config import ExperimentConfig
        from .engine.model import resolve_model
        from .engine.data import configured_input, numeric_targets
        with torch.inference_mode():
            x = torch.zeros(1,1,28,28,device="cuda")
            for family in ("linear","small_cnn"):
                cfg = ExperimentConfig(model_family=family,channels=(16,32),hidden_features=32)
                model = resolve_model(family).factory(cfg,configured_input(cfg),numeric_targets(cfg)).cuda().eval()
                model(x)
                torch.cuda.synchronize()
                if native and torch.cuda.max_memory_reserved() > 3584*a.MIB:
                    raise RuntimeError("HOLD: startup probe exceeded GPU memory ceiling")
        # Await a host update taken after GPU initialization while allocations are live.
        completed = time.time()
        for _ in range(40):
            if native or a.read(directory/".experiment-a-host.json")["utc"] > completed:
                final_available = a.host_memory(directory=directory)
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("Missing post-startup telemetry")
    except a.HostPressure as error:
        gpu_scope.persist(directory/"foreground-rejection.json",error.evidence)
        raise
    finally:
        stop.set()
        thread.join()
        if pressure_thread:
            pressure_thread.join()
    gpu_scope.persist(directory/"measurement.json",dict(token=token,baseline_bytes=baseline,
        minimum_bytes=min(minimum,pressure_minimum,final_available),
        worker_tree_rss_peak_sampled_bytes=tree_peak,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        rss_peak_bytes=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **binding, **({"final_telemetry":a.native_memory()} if native else {})))


def probe(directory):
    slot = a.EXPERIMENTS/".gpu-training.lock"
    if slot.exists() and gpu_scope.read_bytes(slot):
        raise RuntimeError("HOLD: existing GPU reservation blocks startup probe")
    native = native_runtime.profile() != "victus-wsl2"
    if native:
        native_runtime.validate_contract()
    profile = a.probe_profile()
    if profile.exists():
        raw = gpu_scope.read_bytes(profile)
        cached = json.loads(raw)
        proof = a.read(gpu_scope.receipt_path(a.EXPERIMENTS,cached["token"],"closeout"))
        a.measured_headroom(cached,proof,raw)
        if native:
            a.startup_admission()
        print(profile.read_text())
        return
    try:
        baseline = a.host_memory(1024*a.MIB,directory=directory)
    except a.HostPressure as error:
        gpu_scope.persist(directory/"rejection.json",error.evidence)
        raise
    token = uuid4().hex
    record = dict(reservation=token,start_ns=gpu_scope.clock(),
                  output=str(directory.relative_to(a.PROJECT)),
                  memory_root=str((directory/"memory").relative_to(a.PROJECT)))
    if native:
        record["runtime"] = native_runtime.signature()
    watchdog = pressure_watchdog(directory) if native_runtime.kaggle_probe() else None
    if watchdog:
        watchdog()
    with gpu_scope.reservation(a.EXPERIMENTS,"cuda",record) as handle:
        gpu_scope.supervise(a.EXPERIMENTS,handle,[sys.executable,"-B","-m",__spec__.name,"measure"],
                            json.dumps([str(directory),token,baseline]).encode(),90,
                            measurement=directory/"measurement.json",
                            watchdog=watchdog)
    raw = gpu_scope.read_bytes(directory/"measurement.json")
    result = json.loads(raw)
    proof = a.read(gpu_scope.receipt_path(a.EXPERIMENTS,token,"closeout"))
    a.measured_headroom(result,proof,raw)
    if native and (result.get("destination")!=native_runtime.contract() or
                   result["reservation_sha256"]!=proof["reservation_sha256"]):
        raise RuntimeError("HOLD: probe receipt differs from worker destination or reservation")
    if (proof["reservation"]!=token or proof["status"]!=0 or
            proof["scope"]!="linux_subreaper_echild_v1" or gpu_scope.read_bytes(slot)):
        raise RuntimeError("Cannot confirm successful startup closeout and empty slot")
    gpu_scope.persist(profile,result)
    print(json.dumps(result))
    print("Worker exited; descendants reaped; GPU slot released.")
    drop = baseline-min(result["minimum_bytes"],proof.get("supervisor_minimum_bytes",baseline))
    headroom = 256+max(result["rss_peak_bytes"],result["worker_tree_rss_peak_sampled_bytes"],drop)/a.MIB
    print("Observed available RAM drop MiB:",drop/a.MIB)
    print("Admission headroom above 1 GiB reserve (MiB):",headroom)
    print("Required admission MiB:",1024+headroom)


def recover_gap(directory,token):
    """Explicitly release only a closed, time-accounted startup telemetry failure."""
    from .preregistration import locked, require
    audit = gpu_scope.receipt_path(directory,token,"probe-clearance")
    require(directory==directory.resolve(strict=True),"noncanonical experiments directory")
    with locked(directory/".gpu-training.lock",True) as slot:
        current = slot.read(16385)
        prior = json.loads(gpu_scope.read_bytes(audit)) if audit.exists() else None
        require(current or prior,"reservation unavailable")
        raw = current or bytes.fromhex(prior["reservation_hex"])
        decision = gpu_scope.inspect_reservation(directory,io.BytesIO(raw))
        require(decision.get("reservation")==token and decision["state"]=="quiescent"
                and 0<decision["upper_ns"]<=95*10**9,"missing bounded scope closure")
        record = json.loads(raw)
        require(set(record)==set("pid pid_namespace boot_id start_ticks device reservation start_ns output memory_root runtime".split())
                and record["device"]=="cuda" and re.fullmatch("experiments/startup-[0-9a-f]{32}",record["output"])
                and record["memory_root"]==record["output"]+"/memory"
                and re.fullmatch("[0-9a-f]{64}",record["runtime"]),"unexpected probe binding")
        root = directory.parent/record["output"]
        require(root.parent==directory and root==root.resolve(strict=True),"unexpected evidence directory")
        closeout = gpu_scope.read_bytes(gpu_scope.receipt_path(directory,token,"closeout"))
        proof = json.loads(closeout)
        legacy = proof["status"]==74 and "watchdog_error" not in proof
        require(legacy or proof.get("watchdog_error")==GAP,"unexpected worker outcome")
        name = "container-rejection.json" if legacy else "supervisor-rejection.json"
        require({p.name for p in root.iterdir()}=={name},"unexpected probe artifacts")
        rejection = gpu_scope.read_bytes(root/name)
        require(json.loads(rejection)["reason"]==GAP and "measurement_sha256" not in proof,
                "missing telemetry-gap evidence")
        require(record["boot_id"]==gpu_scope.boot() and proof["end_ns"]<=gpu_scope.clock()
                and record["pid_namespace"]==Path("/proc/self/ns/pid").stat().st_ino,"different process scope")
        require(record["pid"]!=proof["worker_pid"],"ambiguous worker identity")
        for pid in (record["pid"],proof["worker_pid"]):
            require(type(pid) is int and pid>1,"invalid process identity")
            try:
                (Path("/proc")/str(pid)).stat()
            except FileNotFoundError:
                continue
            raise ValueError("HOLD: process identity still present")
        receipt = dict(reservation_hex=raw.hex(),upper_ns=proof["upper_ns"],
                       closeout_sha256=hashlib.sha256(closeout).hexdigest(),
                       rejection_sha256=hashlib.sha256(rejection).hexdigest(),uid=os.getuid())
        gpu_scope.persist(audit,receipt)
        if current:
            slot.truncate(0)
            os.fsync(slot.fileno())
        return receipt


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="recover-gap":
        print(json.dumps(recover_gap(a.EXPERIMENTS,sys.argv[2])))
        sys.exit(0)
    native_runtime.validate_host(native_runtime.profile(),os.uname().release,
                                 Path("/kaggle/working").is_dir(),a.PROJECT)
    if sys.argv[1:]==["measure"]:
        directory,token,baseline = json.load(sys.stdin)
        measure(Path(directory),token,baseline)
    elif len(sys.argv)==2:
        probe(Path(sys.argv[1]).resolve(strict=True))
    else:
        raise SystemExit("Expected telemetry evidence directory")
