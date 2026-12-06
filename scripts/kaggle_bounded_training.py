"""Per-worker admission under finite visible limits; ancestor restrictions remain unknown."""
import hashlib
import subprocess
import time

from prometheus import gpu_scope, native_runtime as runtime


QUALIFIED = "696b8ee4740e43d8acd485e6f18236581d89c41b"
# These two reviewed edits only separate telemetry selection and receipt lookup.
COMPATIBLE = {
    "prometheus/native_runtime.py":"717f973956e55579344e419ce2777469f55bcc585fd284c8f80bda6b98126c4c",
    "prometheus/experiment_a.py":"ba81e7c1e60ff14c451d2b3ab8e8f740e6f62028b67a6a626c89847545046d2f",
}


def qualified_profile(a):
    current = a.probe_profile()
    if current.is_file():
        return current
    revisions = (QUALIFIED,"d4aaf88b89dc3e9c1a4397759a495f3fb65edb12")
    digests = {rev:hashlib.sha256() for rev in revisions}
    for path in [*sorted((a.PROJECT/"prometheus").rglob("*.py")),a.PROJECT/"scripts/run_experiment_a.ps1"]:
        name = path.relative_to(a.PROJECT).as_posix()
        raw = path.read_bytes()
        if name in COMPATIBLE:
            if hashlib.sha256(raw).hexdigest()!=COMPATIBLE[name]:
                raise RuntimeError("HOLD: startup compatibility unverified")
        for rev,digest in digests.items():
            previous = subprocess.check_output(["git","-C",str(a.PROJECT),"show",f"{rev}:{name}"],timeout=3
                       ) if name in COMPATIBLE else raw
            digest.update(name.encode()+b"\0"+previous)
    for digest in digests.values():
        path = a.EXPERIMENTS/f".startup-{gpu_scope.boot()}-{digest.hexdigest()}-{runtime.signature()}.json"
        if path.is_file():
            return path
    raise RuntimeError("HOLD: no compatible qualified startup receipt")


def admit(a,start,seconds):
    if not runtime.bounded_training() or type(seconds) is not int or not 0<seconds<=90:
        raise RuntimeError("HOLD: bounded-training grant required")
    if not 0<start<=gpu_scope.clock()<start+seconds*10**9:
        raise RuntimeError("HOLD: expired training grant")
    return admit_resources(a)


def admit_campaign(a,state):
    grant = {"operation":"experiment-a","elapsed_seconds":a.DURATION,"bytes":a.CAP}
    if (not runtime.kaggle_campaign() or state.get("grant")!=grant
            or state.get("campaign_id")!=a.ROOT.name or state.get("boot")!=gpu_scope.boot()
            or state.get("destination")!=runtime.contract()):
        raise RuntimeError("HOLD: invalid campaign grant")
    elapsed = (gpu_scope.clock()-state["start_ns"],time.time_ns()-state["wall_ns"])
    if min(elapsed)<0 or max(elapsed)>=(a.DURATION-30)*10**9 or a.size(a.ROOT)>=a.CAP:
        raise RuntimeError("HOLD: campaign budget unavailable")
    return admit_resources(a)


def admit_resources(a):
    runtime.validate_contract()
    sample = runtime.host_sample()
    root,leaf = runtime.group_location()
    limits = sample["limits"]
    for group in (leaf,*leaf.parents):
        if (limits.get(f"{group}:memory.max","max")!="max"
                and limits.get(f"{group}:cpu.max",["max"])[0]!="max"):
            break
        if group==root:
            raise RuntimeError("HOLD: finite memory and CPU limits required")
    return a.admit_profile(qualified_profile(a))


def check_training_sample(expected,previous):
    from prometheus.startup_probe import check_container
    check_container(runtime.host_sample(),expected)
    now = time.monotonic()
    if now-previous > 1:
        raise RuntimeError("HOLD: training telemetry gap exceeded one second")
    return now
