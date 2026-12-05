"""Per-worker admission under finite visible limits; ancestor restrictions remain unknown."""
import hashlib
import subprocess
import time

from prometheus import gpu_scope, native_runtime as runtime


QUALIFIED = "696b8ee4740e43d8acd485e6f18236581d89c41b"
# These two reviewed edits only separate telemetry selection and receipt lookup.
COMPATIBLE = {
    "prometheus/native_runtime.py":"2ea99af936f7cadeb3d90ac23d4abbb33fd6bb2fff9b8ef94ba2c18f503b3fb7",
    "prometheus/experiment_a.py":"32d9abb1ffe738deb46b87194b0d81a33964397e90b345e2f0776e8a0bcbd03e",
}


def qualified_profile(a):
    current = a.probe_profile()
    if current.is_file():
        return current
    digest = hashlib.sha256()
    for path in [*sorted((a.PROJECT/"prometheus").rglob("*.py")),a.PROJECT/"scripts/run_experiment_a.ps1"]:
        name = path.relative_to(a.PROJECT).as_posix()
        raw = path.read_bytes()
        if name in COMPATIBLE:
            if hashlib.sha256(raw).hexdigest()!=COMPATIBLE[name]:
                raise RuntimeError("HOLD: startup compatibility unverified")
            raw = subprocess.check_output(["git","-C",str(a.PROJECT),"show",f"{QUALIFIED}:{name}"],timeout=3)
        digest.update(name.encode()+b"\0"+raw)
    return a.EXPERIMENTS/f".startup-{gpu_scope.boot()}-{digest.hexdigest()}-{runtime.signature()}.json"


def admit(a,start,seconds):
    if not runtime.bounded_training() or type(seconds) is not int or not 0<seconds<=90:
        raise RuntimeError("HOLD: bounded-training grant required")
    if not 0<start<=gpu_scope.clock()<start+seconds*10**9:
        raise RuntimeError("HOLD: expired training grant")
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
