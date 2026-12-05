"""One receipt-gated synthetic CUDA trial, using the qualified checkout unchanged."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
from uuid import uuid4

from prometheus import gpu_scope as scope, native_runtime as runtime
from kaggle_bounded_training import admit, check_training_sample


def worker(a, directory, token):
    record = scope.inherited_slot(a.EXPERIMENTS)
    if (record["reservation"] != token or record["runtime"] != runtime.signature()
            or record["script"] != script_hash() or record["output"] != str((directory/"output").relative_to(a.PROJECT))
            or record["memory_root"] != str((directory/"memory").relative_to(a.PROJECT))):
        raise RuntimeError("HOLD: synthetic worker identity mismatch")
    if record.get("operation")!="bounded-training" or record.get("purpose")!="synthetic-qualification":
        raise RuntimeError("HOLD: wrong training reservation")
    admit(a,record["start_ns"],record["grant_seconds"])
    stop = threading.Event()
    ready = threading.Event()
    cuda_ready = threading.Event()

    def monitor():
        previous = time.monotonic()
        expected = runtime.contract()
        while not stop.is_set():
            try:
                previous = check_training_sample(expected,previous)
                if a.size(directory) >= 128*a.MIB:
                    raise RuntimeError("Synthetic storage limit")
                if cuda_ready.is_set() and torch.cuda.max_memory_reserved() > 3584*a.MIB:
                    raise RuntimeError("GPU memory ceiling")
                ready.set()
            except Exception as error:
                try:
                    scope.persist(directory/"pressure.json",{"reason":str(error)})
                finally:
                    os._exit(74)
            stop.wait(0.2)

    def device_monitor():
        while not stop.is_set():
            try:
                a.native_memory()
            except Exception as error:
                try:
                    scope.persist(directory/"device-pressure.json",{"reason":str(error)})
                finally:
                    os._exit(74)
            stop.wait(0.2)

    threads = [threading.Thread(target=f,daemon=True) for f in (monitor,device_monitor)]
    for thread in threads:
        thread.start()
    try:
        if not ready.wait(1):
            raise RuntimeError("HOLD: monitor unavailable")
        import torch
        runtime.verify_cuda(torch.cuda)
        cuda_ready.set()
        from prometheus.config import ExperimentConfig
        from prometheus.engine.trainer import run_experiment
        from prometheus.execution import LocalExecutionBackend
        from prometheus.engine.publication import Checkpoints
        from prometheus.memory.repository import SQLiteExperimentStore
        cfg = ExperimentConfig(dataset="synthetic",device="cuda",epochs=1,synthetic_samples=64,
            batch_size=8,model_family="linear",cpu_threads=1,num_workers=0,max_seconds=60,
            output_dir=str((directory/"output").relative_to(a.PROJECT)))
        backend = LocalExecutionBackend()
        backend.supervised_worker = True
        memory = directory/"memory"
        result = run_experiment(cfg,backend=backend,memory_root=memory)
        if result["status"]!="completed" or result["official_test_used"] is not False:
            raise RuntimeError("HOLD: synthetic trial incomplete")
        checkpoints = Checkpoints(SQLiteExperimentStore(memory/"memory.sqlite3"),cfg.publication_policy)
        for role in ("latest","best"):
            payload = checkpoints.resolve(result["memory"]["run"],role,cfg.as_dict(),result["split_sha256"])
            check = result["checkpoint_validation"][role]
            if not check["passed"] or check["checkpoint"]!=payload["publication"]["id"]:
                raise RuntimeError("HOLD: checkpoint readback mismatch")
        scope.persist(directory/"verification.json",result["checkpoint_validation"])
    finally:
        stop.set()
        for thread in threads:
            thread.join()


def script_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main():
    if sys.argv[1:]==["worker"]:
        from prometheus import experiment_a as a
        directory, token = json.load(sys.stdin)
        worker(a,Path(directory),token)
        return
    identifier, = sys.argv[1:]
    start = scope.clock()
    os.environ.update(PROMETHEUS_PROFILE="kaggle-t4",PROMETHEUS_NATIVE_OPERATION="bounded-training",
                      PROMETHEUS_CAMPAIGN_ID=uuid4().hex,CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    runtime.select_uuid(identifier)
    os.environ["PROMETHEUS_NATIVE_CONTRACT"]=json.dumps(runtime.destination(),sort_keys=True)
    from prometheus import experiment_a as a
    admit(a,start,90)
    token = uuid4().hex
    directory = a.EXPERIMENTS/("synthetic-qualification-"+token)
    directory.mkdir(mode=0o700)
    resource.setrlimit(resource.RLIMIT_FSIZE,(16*a.MIB,16*a.MIB))
    metadata = dict(reservation=token,start_ns=start,runtime=runtime.signature(),script=script_hash(),
                    output=str((directory/"output").relative_to(a.PROJECT)),purpose="synthetic-qualification",
                    memory_root=str((directory/"memory").relative_to(a.PROJECT)),
                    operation="bounded-training",grant_seconds=90)
    with scope.reservation(a.EXPERIMENTS,"cuda",metadata) as handle:
        scope.supervise(a.EXPERIMENTS,handle,[sys.executable,"-B",__file__,"worker"],
                        json.dumps([str(directory),token]).encode(),90)
    print(directory, (directory/"verification.json").read_text())


if __name__=="__main__":
    main()
