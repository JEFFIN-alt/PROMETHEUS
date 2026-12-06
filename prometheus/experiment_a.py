"""Sequential Fashion-MNIST calibration. Entry point: scripts/run_experiment_a.ps1."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from importlib.metadata import version as package_version
import resource
import shutil
import signal
from statistics import median
import subprocess
import sys
import time
from uuid import uuid4

from . import gpu_scope, native_runtime
from .retirement import guard as guard_retired
from .calibration_scores import PANEL, evaluate, nominate, schedule

PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT / "experiments"
ROOT = native_runtime.campaign_path(EXPERIMENTS)
MEMORY = ROOT / "memory"
MIB = 1 << 20
CAP = 1024*MIB
DURATION = 10800
FILE_LIMIT = 16*MIB
# At most four epoch pairs, seven trainer JSON views/log, one atomic replacement,
# DB + rollback journal, source manifest + temp, run/migration locks, worker
# measurement, job receipts and control metadata. Reserve 40 maximal files per job.
JOB_BYTES = 40*(FILE_LIMIT+4096)


def read(path):
    return json.loads(path.read_bytes())


def size(root):
    total = 0
    for path in (root,*root.rglob("*")):
        try:
            record = path.lstat()
        except FileNotFoundError:
            continue  # Atomic replacement or SQLite journal removal during a live sample.
        total += max(record.st_size,record.st_blocks*512)
    return total


def admission(state, boot, now, used, free, estimate):
    if boot != state["boot"] or now < state["start_ns"]:
        raise RuntimeError("HOLD: campaign clock continuity lost")
    left = DURATION - (now-state["start_ns"])/1e9
    if left < estimate + 30 or used + JOB_BYTES > CAP or free < (2<<30)+JOB_BYTES:
        raise RuntimeError("Campaign budget exhausted at admission")
    return left-30


class HostPressure(RuntimeError):
    def __init__(self, reason, sample, observed, age, required):
        super().__init__(reason)
        self.evidence = dict(reason=reason, telemetry=sample, observed_utc=observed,
                             age_seconds=age, required_bytes=required)


def host_memory(headroom=0, *, directory=None):
    if native_runtime.profile() != "victus-wsl2":
        return native_memory(headroom)["available"]
    sample = read((directory or EXPERIMENTS) / ".experiment-a-host.json")
    observed = time.time()
    age = observed-sample["utc"]
    required = (1<<30)+headroom
    if not -2 <= age <= 8:
        reason = "stale or future-dated Windows telemetry"
    elif sample["available"] < 1<<30:
        reason = "Windows memory below runtime reserve"
    elif sample["available"] < required:
        reason = "insufficient Windows startup headroom"
    elif sample["on_ac"] is not True or sample["thermal"] in (4,5,6):
        reason = "AC power unavailable or host reports thermal distress"
    else:
        return sample["available"]
    raise HostPressure(reason,sample,observed,age,required)


def native_memory(headroom=0):
    started = time.monotonic()
    sample = {}
    required = (1<<30) + headroom
    try:
        sample = native_runtime.runtime_sample()
        expected = native_runtime.contract()
        if (expected["profile"] != native_runtime.profile()
                or any(sample["gpu"][k] != v for k,v in expected["gpu"].items())
                or sample["events"] != expected["events"]
                or sample["limits"] != expected["limits"]
                or sample["cpu_threads"] != expected["cpu_threads"]):
            raise ValueError("HOLD: device, OOM counters or resource limits changed")
        if time.monotonic()-started > 8:
            raise ValueError("stale Linux telemetry")
        if sample["available"] < required:
            raise ValueError("insufficient effective Linux memory")
        if sample["disk_free"] < 2<<30:
            raise ValueError("insufficient destination disk")
        if headroom and sample["gpu"]["free"] < 3584*MIB:
            raise ValueError("insufficient free GPU memory for worker admission")
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        raise HostPressure(str(error),sample,time.time(),time.monotonic()-started,required) from error
    return sample


def probe_profile():
    suffix = "" if native_runtime.profile()=="victus-wsl2" else "-"+native_runtime.signature()
    return EXPERIMENTS / f".startup-{gpu_scope.boot()}-{source_signature()}{suffix}.json"


def startup_admission():
    if native_runtime.kaggle_campaign():
        from scripts.kaggle_bounded_training import admit_campaign
        return admit_campaign(sys.modules[__name__],read(ROOT/"campaign.json"))
    return admit_profile(probe_profile())


def admit_profile(path):
    if not path.is_file():
        raise RuntimeError("Verified CUDA startup measurement required")
    raw = gpu_scope.read_bytes(path)
    profile = json.loads(raw)
    if native_runtime.profile()!="victus-wsl2" and profile.get("destination")!=native_runtime.contract():
        raise RuntimeError("HOLD: probe belongs to another destination")
    receipt = read(gpu_scope.receipt_path(EXPERIMENTS,profile["token"],"closeout"))
    if native_runtime.profile()!="victus-wsl2" and (
            not profile.get("reservation_sha256") or
            profile["reservation_sha256"]!=receipt.get("reservation_sha256")):
        raise RuntimeError("HOLD: startup receipt differs from measured reservation")
    if (receipt["status"]!=0 or receipt["boot_id"]!=gpu_scope.boot()
            or receipt["reservation"]!=profile["token"] or receipt["scope"]!="linux_subreaper_echild_v1"):
        raise RuntimeError("Invalid startup measurement closeout")
    headroom = measured_headroom(profile,receipt,raw)
    return host_memory(headroom)


def measured_headroom(profile,receipt,raw):
    if receipt.get("measurement_sha256") != hashlib.sha256(raw).hexdigest():
        raise RuntimeError("HOLD: unauthenticated startup measurement")
    fields = ("baseline_bytes","minimum_bytes","rss_peak_bytes","worker_tree_rss_peak_sampled_bytes")
    if any(type(profile.get(k)) is not int or profile[k]<=0 for k in fields):
        raise RuntimeError("Invalid startup memory measurement")
    peak = max(profile["rss_peak_bytes"],profile["worker_tree_rss_peak_sampled_bytes"])
    supervisor_minimum = receipt.get("supervisor_minimum_bytes",profile["minimum_bytes"])
    if type(supervisor_minimum) is not int or supervisor_minimum < 1<<30:
        raise RuntimeError("Invalid supervisor memory measurement")
    drop = profile["baseline_bytes"]-min(profile["minimum_bytes"],supervisor_minimum)
    if profile["minimum_bytes"]>profile["baseline_bytes"] or profile["minimum_bytes"] < 1<<30:
        raise RuntimeError("Invalid startup memory measurement")
    return max(peak,drop)+256*MIB


def inference_latency(model, validation_inputs, device, synchronize):
    import torch
    if len(validation_inputs)!=32:
        raise ValueError("Latency probes require 32 fixed validation samples")
    latency = {}
    with torch.inference_mode():
        for count in (1,32):
            batch = torch.stack(validation_inputs[:count])
            synchronize()
            start = time.perf_counter()
            batch = batch.to(device)
            synchronize()
            transfer = time.perf_counter()-start
            for _ in range(10):
                model(batch)
            synchronize()
            timings = []
            for _ in range(50):
                start = time.perf_counter()
                model(batch)
                synchronize()
                timings.append((time.perf_counter()-start)*1000)
            latency[count] = {"median_ms":median(timings),"p95_ms":sorted(timings)[47],
                              "transfer_ms":1000*transfer}
    return latency


def check_before_trainer(job):
    # This terminal path runs before both the monitor thread and trainer entry.
    try:
        host_memory()
    except HostPressure as error:
        gpu_scope.persist(ROOT/(job["name"]+".preregistration.json"),{
            "phase":"before_trainer","token":job["token"],"pid":os.getpid(),
            "supervisor_pid":os.getppid(),"pid_namespace":Path("/proc/self/ns/pid").stat().st_ino,
            "start_ticks":int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
            "start_ns":job["start_ns"],"clock_ns":gpu_scope.clock(),"trigger":error.evidence})
        raise SystemExit(75) from error


def worker(job, *, data_dir="datasets"):
    if native_runtime.kaggle_campaign():
        import threading
        from scripts.kaggle_bounded_training import check_training_sample
        scope = gpu_scope.inherited_slot(EXPERIMENTS)
        if (scope.get("operation")!="experiment-a" or scope.get("reservation")!=job["token"]
                or scope.get("campaign_id")!=ROOT.name or job!=read(ROOT/(job["name"]+".intent.json"))):
            raise RuntimeError("HOLD: campaign scope mismatch")
        stop,ready = threading.Event(),threading.Event()
        def watch():
            previous = time.monotonic()
            while not stop.is_set():
                try:
                    previous = check_training_sample(native_runtime.contract(),previous)
                    ready.set()
                except Exception as error:
                    try:
                        gpu_scope.persist(ROOT/(job["name"]+".container-rejection.json"),{"reason":str(error)})
                    finally:
                        os._exit(74)
                stop.wait(0.2)
        monitor = threading.Thread(target=watch,daemon=True)
        monitor.start()
        try:
            if not ready.wait(1):
                raise RuntimeError("HOLD: campaign monitor unavailable")
            return _worker(job,data_dir=data_dir)
        finally:
            stop.set()
            monitor.join()
    return _worker(job,data_dir=data_dir)


def _worker(job, *, data_dir):
    guard_retired(EXPERIMENTS,ROOT)
    start = time.perf_counter()
    scope = gpu_scope.inherited_slot(EXPERIMENTS)
    if scope["reservation"] != job["token"]:
        raise RuntimeError("HOLD: worker reservation differs from campaign intent")
    native = native_runtime.profile() != "victus-wsl2"
    if native:
        native_runtime.validate_contract()
        if (scope.get("runtime") != native_runtime.signature() or
                read(ROOT/"campaign.json").get("destination") != native_runtime.contract()):
            raise RuntimeError("HOLD: worker destination differs from reservation or campaign")
        startup_admission()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import threading
    import psutil
    import torch
    imported = time.perf_counter()
    torch.cuda.init()
    native_runtime.verify_cuda(torch.cuda)
    first = torch.zeros(1,device="cuda")
    torch.cuda.synchronize()
    startup = time.perf_counter()-imported
    del first
    from .calibration_data import CalibrationFashion
    from .config import ExperimentConfig
    from .execution import LocalExecutionBackend
    from .engine.trainer import run_experiment
    from .engine.model import resolve_model
    from .engine.publication import Checkpoints
    from .memory.repository import SQLiteExperimentStore
    seed,pool,candidate,epochs = job["spec"]
    channels,rate = PANEL[candidate]
    output = ROOT / job["name"]
    cfg = ExperimentConfig(dataset="a_"+pool, model_family="small_cnn" if channels else "linear",
        channels=channels or (8,), hidden_features=32, learning_rate=rate, epochs=epochs,
        validation_fraction=0.1, seed=seed, batch_size=32, num_workers=0, device="cuda",
        max_seconds=DURATION, data_dir=data_dir, output_dir=str(output.relative_to(PROJECT)),
        publication_policy={"checkpoint_bytes":2*MIB,"manifest_bytes":65536},
        **({"hardware_profile":{"name":native_runtime.profile(),
                                "cpu_threads":native_runtime.contract()["cpu_threads"]}} if native else {}))
    adapter = CalibrationFashion()
    backend = LocalExecutionBackend()
    backend.supervised_worker = True
    stop = threading.Event()
    samples = {"rss_peak":0,"windows_available_min":2**63,"wsl_available_min":2**63,"count":0,
               "max_sample_gap_seconds":0.0,"campaign_bytes_peak_sampled":0}
    if native:
        del samples["windows_available_min"],samples["wsl_available_min"]
        samples["effective_available_min"] = 2**63
    def sample():
        proc = psutil.Process()
        previous = time.monotonic()
        while not stop.is_set():
            try:
                children = [proc,*proc.children(recursive=True)]
                rss = sum(p.memory_info().rss for p in children if p.is_running())
                samples["rss_peak"] = max(samples["rss_peak"],rss)
                if native:
                    telemetry = native_memory()
                    samples["linux"] = telemetry
                    samples["effective_available_min"] = min(samples["effective_available_min"],telemetry["available"])
                else:
                    samples["windows_available_min"] = min(samples["windows_available_min"],host_memory())
                    samples["wsl_available_min"] = min(samples["wsl_available_min"],psutil.virtual_memory().available)
                samples["count"] += 1
                usage = size(ROOT)
                samples["campaign_bytes_peak_sampled"] = max(samples["campaign_bytes_peak_sampled"],usage)
                now = time.monotonic()
                samples["max_sample_gap_seconds"] = max(samples["max_sample_gap_seconds"],now-previous)
                previous = now
                if (torch.cuda.max_memory_reserved() > 3.5*(1<<30) or
                        samples.get("wsl_available_min",1<<30) < 1<<30 or usage+32*MIB >= CAP or
                        shutil.disk_usage(ROOT).free < 2<<30 or
                        gpu_scope.clock() >= job["deadline"] or time.time_ns() >= job["wall_deadline"]):
                    raise RuntimeError("Resource threshold reached")
            except psutil.NoSuchProcess:
                pass
            except Exception as error:
                try:
                    gpu_scope.persist(ROOT/(job["name"]+".pressure.json"),{
                        "reason":str(error),"sample":dict(samples),"clock_ns":gpu_scope.clock(),
                        "trigger":getattr(error,"evidence",None)})
                finally:
                    os._exit(74)
            stop.wait(1)
    thread = threading.Thread(target=sample,daemon=True)
    check_before_trainer(job)
    thread.start()
    try:
        # Isolated warm-up model. The trainer resets seeds before constructing its model.
        from .engine.data import configured_input, numeric_targets
        model = resolve_model(cfg.model_family).factory(cfg,configured_input(cfg),numeric_targets(cfg)).cuda().eval()
        x = torch.zeros(1,1,28,28,device="cuda")
        torch.cuda.synchronize()
        first_start = time.perf_counter()
        with torch.inference_mode():
            model(x)
        torch.cuda.synchronize()
        first_forward = time.perf_counter()-first_start
        del model,x
        result = run_experiment(cfg, adapters={cfg.dataset:adapter}, backend=backend, memory_root=MEMORY,
                                repetition=job["name"], repetition_reason="Experiment A calibration")
        if result["status"]!="completed" or result["official_test_used"]:
            raise RuntimeError("Ineligible candidate result")
        readback_started = time.perf_counter()
        ck = Checkpoints(SQLiteExperimentStore(MEMORY/"memory.sqlite3"),cfg.publication_policy)
        run = result["memory"]["run"]
        latest = ck.resolve(run,"latest",cfg.as_dict(),result["split_sha256"])
        best = ck.resolve(run,"best",cfg.as_dict(),result["split_sha256"])
        for role, payload in (("latest",latest), ("best",best)):
            probe = result["checkpoint_validation"][role]
            if not probe["passed"] or probe["checkpoint"] != payload["publication"]["id"]:
                raise RuntimeError("HOLD: authoritative checkpoint differs from prediction probe")
        readback_seconds = time.perf_counter()-readback_started
        source = adapter.load(cfg)
        model = resolve_model(cfg.model_family).factory(cfg,source.metadata.inputs,source.metadata.targets)
        model.load_state_dict(latest["model"],strict=True)
        model.cuda().eval()
        val = source.partition_roles.index("validation")
        latency = inference_latency(model,[source.dataset[val+i][0] for i in range(32)],
                                    "cuda",torch.cuda.synchronize)
        epochs_time = [h["training_validation_seconds"]+p["publication_seconds"]
                       for h,p in zip(result["history"],result["publications"],strict=True)]
        measured = {"candidate":candidate,"seed":seed,"pool":pool,"scores":[
            h["validation"]["accuracy"] for h in result["history"]], "epoch_seconds":epochs_time,
            "latency":latency,"import_seconds":imported-start,"cuda_init_seconds":startup,
            "first_forward_seconds":first_forward,"split":source.metadata.identity,
            "run":run,"resources":result["resource_monitor"],"host":dict(samples),
            "setup_seconds":result["setup_seconds"],"readback_seconds":readback_seconds,
            "publications":result["publications"],
            "verified_checkpoints":result["checkpoint_validation"]}
        gpu_scope.persist(output/"measurement.json",measured)
    finally:
        stop.set()
        thread.join(3)


def supervise_job(job):
    guard_retired(EXPERIMENTS,ROOT)
    resource.setrlimit(resource.RLIMIT_FSIZE,(FILE_LIMIT,FILE_LIMIT))
    metadata = {"reservation":job["token"],"start_ns":job["start_ns"],
        "memory_root":str(MEMORY.relative_to(PROJECT)),"output":str((ROOT/job["name"]).relative_to(PROJECT))}
    if native_runtime.profile() != "victus-wsl2":
        native_runtime.validate_contract()
        metadata["runtime"] = native_runtime.signature()
        if native_runtime.kaggle_campaign():
            metadata.update(operation="experiment-a",campaign_id=ROOT.name)
    if native_runtime.profile()=="victus-wsl2" and job["name"]=="candidate-00" and {p.name for p in ROOT.iterdir()}=={
            "campaign.lock","campaign.json","candidate-00.intent.json","candidate-00.dispatched"}:
        metadata["startup_protocol"] = 1
    with gpu_scope.reservation(EXPERIMENTS,"cuda",metadata) as handle:
        gpu_scope.supervise(EXPERIMENTS,handle,[sys.executable,"-B","-m",__spec__.name,"worker"],
                            json.dumps(job).encode(),job["limit"])


def source_signature():
    digest = hashlib.sha256()
    for path in [*sorted((PROJECT/"prometheus").rglob("*.py")),PROJECT/"scripts/run_experiment_a.ps1"]:
        digest.update(str(path.relative_to(PROJECT)).encode()+b"\0"+path.read_bytes())
    return digest.hexdigest()


def dispatch(job):
    guard_retired(EXPERIMENTS,ROOT)
    name = job["name"]
    if name not in {f"candidate-{i:02}" for i in range(51)}:
        raise ValueError("Unknown calibration candidate")
    if job!=read(ROOT/(name+".intent.json")):
        raise RuntimeError("HOLD: dispatch differs from recorded intent")
    state = read(ROOT/"campaign.json")
    if native_runtime.profile() != "victus-wsl2" and state.get("destination") != native_runtime.contract():
        raise RuntimeError("HOLD: dispatch destination differs from registration")
    remaining = min(job["deadline"]-gpu_scope.clock(),job["wall_deadline"]-time.time_ns())
    if (state["boot"]!=gpu_scope.boot() or state["source"]!=source_signature()
            or job["deadline"]!=state["start_ns"]+(DURATION-30)*10**9
            or job["wall_deadline"]!=state["wall_ns"]+(DURATION-30)*10**9 or remaining<=0
            or not 0 < job["limit"] <= (job["deadline"]-job["start_ns"])/1e9):
        raise RuntimeError("HOLD: invalid job deadline")
    # An interrupted admission cannot start another supervisor for the same intent.
    with (ROOT/(name+".dispatched")).open("xb") as marker:
        marker.write(job["token"].encode("ascii"))
        marker.flush()
        os.fsync(marker.fileno())
    directory = os.open(ROOT,os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    supervise_job(job)


def run():
    guard_retired(EXPERIMENTS,ROOT)
    if ROOT.resolve()!=ROOT:
        raise ValueError("Noncanonical experiment directory")
    ROOT.mkdir(mode=0o700,exist_ok=native_runtime.profile()=="victus-wsl2")
    with (ROOT/"campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        paused = []
        for sig in (signal.SIGTERM,signal.SIGINT):
            signal.signal(sig,lambda *_: paused.append(True))
        campaign(paused)


def campaign(paused=None):
    guard_retired(EXPERIMENTS,ROOT)
    entry = gpu_scope.clock()
    wall_entry = time.time_ns()
    launch_ms = os.environ.get("PROMETHEUS_A_LAUNCH_MS")
    if launch_ms:
        launch_ns = int(launch_ms)*1_000_000
        if not 0 <= wall_entry-launch_ns < 30*10**9:
            raise RuntimeError("HOLD: cannot bound host launcher startup")
        entry -= wall_entry-launch_ns
        wall_entry = launch_ns
    if paused is None:
        paused = []
    statefile = ROOT/"campaign.json"
    jobs = schedule()
    version = source_signature()
    versions = {name:package_version(name) for name in ("torch","torchvision","numpy","psutil")}
    head = subprocess.check_output(["git","-C",str(PROJECT),"rev-parse","HEAD"],text=True,timeout=10).strip()
    destination = {}
    if native_runtime.profile() != "victus-wsl2":
        native_runtime.validate_contract()
        destination = {"destination":native_runtime.contract(),"campaign_id":ROOT.name}
        if native_runtime.kaggle_campaign():
            destination["grant"] = {"operation":"experiment-a","elapsed_seconds":DURATION,"bytes":CAP}
    if not statefile.exists():
        if any(p.name!="campaign.lock" for p in ROOT.iterdir()):
            raise RuntimeError("HOLD: missing campaign origin")
        gpu_scope.persist(statefile,{"start_ns":entry,"wall_ns":wall_entry,
                                    "boot":gpu_scope.boot(),"source":version,
                                    "schedule":jobs,"panel":PANEL,"head":head,"versions":versions,**destination})
    state = read(statefile)
    if (state["source"]!=version or state["head"]!=head or state["versions"]!=versions
            or any(state.get(k)!=v for k,v in destination.items())):
        raise RuntimeError("HOLD: campaign source or runtime changed")
    if (ROOT/"summary.json").exists():
        print((ROOT/"summary.json").read_text())
        return
    rows, extra = [], []
    def elapsed_ns():
        elapsed = gpu_scope.clock()-state["start_ns"]
        wall = time.time_ns()-state["wall_ns"]
        if gpu_scope.boot()!=state["boot"] or min(elapsed,wall)<0:
            raise RuntimeError("HOLD: campaign clock continuity lost")
        return max(elapsed,wall)

    def execute(spec, index):
        name = f"candidate-{index:02}"
        intent = ROOT/(name+".intent.json")
        done = ROOT/(name+".done.json")
        if intent.exists():
            job = read(intent)
            if list(spec)!=job["spec"] or job["name"]!=name:
                raise RuntimeError("HOLD: job schedule mismatch")
        else:
            if any(ROOT.glob(name+"*")) or any(p.name>name for p in ROOT.glob("candidate-*.intent.json")):
                raise RuntimeError("HOLD: job evidence without its admission intent")
            if paused:
                raise RuntimeError("Campaign paused at candidate boundary")
            try:
                startup_admission()
            except HostPressure as error:
                gpu_scope.persist(ROOT/(f"admission-{index:02}-{gpu_scope.clock()}.json"),error.evidence)
                raise
            # Global R1 closeout receipts live beside the slot. Include a full page per receipt.
            used = size(ROOT) + 8192*(index+1)
            estimate = max([r["elapsed"] for r in rows+extra] or [60])
            left = admission(state,gpu_scope.boot(),state["start_ns"]+elapsed_ns(),used,
                             shutil.disk_usage(ROOT).free,estimate)
            start = gpu_scope.clock()
            deadline = state["start_ns"]+(DURATION-30)*10**9
            limit = min(left,(deadline-start)/1e9)
            job = {"spec":spec,"token":uuid4().hex,"start_ns":start,"limit":limit,
                   "deadline":deadline,"wall_deadline":state["wall_ns"]+(DURATION-30)*10**9,"name":name}
            gpu_scope.persist(intent,job)
            command = [sys.executable,"-B","-m",__spec__.name,"supervise"]
            try:
                subprocess.run(command,input=json.dumps(job),text=True,check=True,start_new_session=True)
            except subprocess.CalledProcessError as error:
                receipt = gpu_scope.receipt_path(EXPERIMENTS,job["token"],"closeout")
                gpu_scope.persist(ROOT/(name+".failure.json"),{
                    "candidate":spec,"supervisor_exit":error.returncode,"elapsed_ns":elapsed_ns(),
                    "receipt":receipt.name if receipt.exists() else None,"decision":"HOLD"})
                raise RuntimeError("HOLD: candidate failed; retained evidence and charged elapsed time") from error
        receipt = gpu_scope.receipt_path(EXPERIMENTS,job["token"],"closeout")
        if not receipt.exists() or not (ROOT/name/"measurement.json").exists():
            raise RuntimeError("HOLD: unresolved candidate; no automatic replay")
        proof = read(receipt)
        slot = EXPERIMENTS/".gpu-training.lock"
        if slot.exists() and gpu_scope.read_bytes(slot):
            raise RuntimeError("HOLD: GPU reservation is still outstanding")
        if (proof["reservation"]!=job["token"] or proof["status"]!=0 or proof["scope"]!="linux_subreaper_echild_v1" or
                proof["start_ns"]!=job["start_ns"] or proof["boot_id"]!=state["boot"] or
                proof["end_ns"]>min(job["deadline"],gpu_scope.clock()) or
                proof["upper_ns"]!=proof["end_ns"]-proof["start_ns"] or proof["upper_ns"]<=0):
            raise RuntimeError("HOLD: invalid scope charge")
        measured = read(ROOT/name/"measurement.json")
        seed,pool,key,epochs = spec
        if ((measured["seed"],measured["pool"],measured["candidate"]) != (seed,pool,key)
                or len(measured["scores"])!=epochs or len(measured["epoch_seconds"])!=epochs
                or any(not 0 <= score <= 1 for score in measured["scores"])
                or any(not math.isfinite(t) or t<=0 for t in measured["epoch_seconds"])):
            raise RuntimeError("HOLD: measurement differs from frozen candidate")
        for prior in rows:
            if (prior["split"]["validation_ids"]!=measured["split"]["validation_ids"] or
                    prior["pool"]==pool and prior["split"]["training_ids"]!=measured["split"]["training_ids"]):
                raise RuntimeError("HOLD: split identity differs across runs")
        measured["elapsed"] = proof["upper_ns"]/1e9
        gpu_scope.persist(done,measured)
        return measured

    for i,job in enumerate(jobs):
        if i==32:
            nomination = nominate(rows)
            gpu_scope.persist(ROOT/"nomination.json",nomination)
        rows.append(execute(job,i))
        if i==1 and not (ROOT/"pilot-decision.json").exists():
            elapsed = elapsed_ns()/1e9
            # Pilot full-pool training time scales to 120 equivalents; retain full fixed costs.
            seconds = max(sum(r["epoch_seconds"])/4 for r in rows)*118
            overhead = max(max(0,r["elapsed"]-sum(r["epoch_seconds"])) for r in rows)*49
            if elapsed+seconds+overhead+30>DURATION:
                raise RuntimeError("Pilot projection exceeds campaign time cap")
            output_peak = max(size(ROOT/f"candidate-{n:02}") for n in range(2))
            projected = size(ROOT) + 49*output_peak + 8192*52
            if projected>CAP:
                raise RuntimeError("Pilot projection exceeds campaign storage cap")
            gpu_scope.persist(ROOT/"pilot-decision.json",{"projected_seconds":elapsed+seconds+overhead,
                              "projected_bytes":projected,"observed_outputs_peak":output_peak})
    if nomination["proxy"]:
        pool,epochs = nomination["proxy"]
        for i,key in enumerate(("linear-0.0005","cnn8-0.0005","cnn16x32-0.0005"),48):
            extra.append(execute((43,pool,key,epochs),i))
    result = evaluate(rows,nomination,extra)
    elapsed = elapsed_ns()/1e9
    if elapsed>DURATION or size(ROOT)+8192*52+65536>CAP:
        raise RuntimeError("Campaign time or storage cap exhausted")
    result.update(elapsed_seconds=elapsed,completed=len(rows)+len(extra),
                  candidates_per_hour=(len(rows)+len(extra))*3600/elapsed,
                  charged_bytes_before_summary=size(ROOT)+8192*52,
                  remaining_elapsed_seconds=DURATION-elapsed,
                  slow_reference_per_hour=3600/max(r["elapsed"] for r in rows if r["pool"]=="full"))
    gpu_scope.persist(ROOT/"summary.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    if native_runtime.kaggle_probe() or native_runtime.bounded_training():
        raise RuntimeError("HOLD: probe policy cannot dispatch training")
    native_runtime.validate_host(native_runtime.profile(),os.uname().release,
                                 Path("/kaggle/working").is_dir(),PROJECT)
    if sys.argv[1:]==["run"]:
        run()
    elif sys.argv[1:]==["supervise"]:
        dispatch(json.load(sys.stdin))
    elif sys.argv[1:]==["worker"]:
        worker(json.load(sys.stdin))
    else:
        raise SystemExit("Expected run, supervise or worker")
