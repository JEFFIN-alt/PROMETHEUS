"""One bounded, training-free startup measurement under the real R1 GPU slot."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
from uuid import uuid4

from . import experiment_a as a, gpu_scope, native_runtime


def check_container(sample, expected):
    if (sample["available"] < 1<<30 or sample["events"] != expected["events"]
            or sample["limits"] != expected["limits"]):
        raise RuntimeError("HOLD: container reserve, pressure, OOM counters or limits changed")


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
        previous = time.monotonic()
        while not stop.is_set():
            try:
                sample = native_runtime.host_sample()
                check_container(sample,expected)
                pressure_minimum = min(pressure_minimum,sample["available"])
                now = time.monotonic()
                if now-previous > 1:
                    raise RuntimeError("HOLD: container telemetry gap exceeded one second")
                previous = now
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
    with gpu_scope.reservation(a.EXPERIMENTS,"cuda",record) as handle:
        gpu_scope.supervise(a.EXPERIMENTS,handle,[sys.executable,"-B","-m",__spec__.name,"measure"],
                            json.dumps([str(directory),token,baseline]).encode(),90,
                            measurement=directory/"measurement.json")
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
    drop = baseline-result["minimum_bytes"]
    headroom = 256+max(result["rss_peak_bytes"],result["worker_tree_rss_peak_sampled_bytes"],drop)/a.MIB
    print("Observed available RAM drop MiB:",drop/a.MIB)
    print("Admission headroom above 1 GiB reserve (MiB):",headroom)
    print("Required admission MiB:",1024+headroom)


if __name__ == "__main__":
    native_runtime.validate_host(native_runtime.profile(),os.uname().release,
                                 Path("/kaggle/working").is_dir(),a.PROJECT)
    if sys.argv[1:]==["measure"]:
        directory,token,baseline = json.load(sys.stdin)
        measure(Path(directory),token,baseline)
    elif len(sys.argv)==2:
        probe(Path(sys.argv[1]).resolve(strict=True))
    else:
        raise SystemExit("Expected telemetry evidence directory")
