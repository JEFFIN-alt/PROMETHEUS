"""One bounded, training-free startup measurement under the real R1 GPU slot."""
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
from uuid import uuid4

from . import experiment_a as a, gpu_scope


def measure(directory, token, baseline):
    if gpu_scope.inherited_slot(a.EXPERIMENTS)["reservation"] != token:
        raise RuntimeError("Probe reservation mismatch")
    minimum = baseline
    import psutil
    worker = psutil.Process()
    tree_peak = 0
    stop = threading.Event()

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
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        import torch
        torch.cuda.init()
        if "RTX 2050" not in torch.cuda.get_device_name():
            raise RuntimeError("Unexpected probe device")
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
        # Await a host update taken after GPU initialization while allocations are live.
        completed = time.time()
        for _ in range(40):
            if a.read(directory/".experiment-a-host.json")["utc"] > completed:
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
    gpu_scope.persist(directory/"measurement.json",dict(token=token,baseline_bytes=baseline,
        minimum_bytes=min(minimum,final_available),
        worker_tree_rss_peak_sampled_bytes=tree_peak,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        rss_peak_bytes=1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def probe(directory):
    slot = a.EXPERIMENTS/".gpu-training.lock"
    if slot.exists() and gpu_scope.read_bytes(slot):
        raise RuntimeError("HOLD: existing GPU reservation blocks startup probe")
    profile = a.probe_profile()
    if profile.exists():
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
    with gpu_scope.reservation(a.EXPERIMENTS,"cuda",record) as handle:
        gpu_scope.supervise(a.EXPERIMENTS,handle,[sys.executable,"-B","-m",__spec__.name,"measure"],
                            json.dumps([str(directory),token,baseline]).encode(),90)
    result = a.read(directory/"measurement.json")
    proof = a.read(gpu_scope.receipt_path(a.EXPERIMENTS,token,"closeout"))
    if (proof["reservation"]!=token or proof["status"]!=0 or
            proof["scope"]!="linux_subreaper_echild_v1" or gpu_scope.read_bytes(slot)):
        raise RuntimeError("Cannot confirm successful startup closeout and empty slot")
    gpu_scope.persist(profile,result)
    print(json.dumps(result))
    print("Worker exited; descendants reaped; GPU slot released.")
    print("Observed Windows RAM drop MiB:",(baseline-result["minimum_bytes"])/a.MIB)
    print("Admission headroom above 1 GiB reserve (MiB):",256+max(result["rss_peak_bytes"],
          baseline-result["minimum_bytes"])/a.MIB)
    print("Required admission MiB:",1024+256+max(result["rss_peak_bytes"],
          baseline-result["minimum_bytes"])/a.MIB)


if __name__ == "__main__":
    if sys.argv[1:]==["measure"]:
        directory,token,baseline = json.load(sys.stdin)
        measure(Path(directory),token,baseline)
    elif len(sys.argv)==2:
        probe(Path(sys.argv[1]).resolve(strict=True))
    else:
        raise SystemExit("Expected telemetry evidence directory")
