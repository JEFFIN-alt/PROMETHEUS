"""Local native Linux execution admission. This module must not import torch."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from . import gpu_scope

PROJECT = Path(__file__).resolve().parents[1]
PROFILES = ("victus-wsl2", "native-linux", "kaggle-t4")
MIB = 1 << 20
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def profile():
    name = os.environ.get("PROMETHEUS_PROFILE", "victus-wsl2")
    if name not in PROFILES:
        raise ValueError("Unknown execution profile")
    return name


def validate_host(name, release, kaggle, project):
    if name not in PROFILES or sys.platform != "linux":
        raise ValueError("Unsupported execution profile or platform")
    wsl = "microsoft" in release.lower()
    if wsl != (name == "victus-wsl2") or kaggle != (name == "kaggle-t4"):
        raise RuntimeError("HOLD: execution profile differs from destination")
    if kaggle and project != Path("/kaggle/working/prometheus"):
        raise RuntimeError("HOLD: use the canonical Kaggle checkout and GPU slot")


def kaggle_probe():
    return profile()=="kaggle-t4" and os.environ.get("PROMETHEUS_NATIVE_OPERATION")=="probe"


def bounded_training():
    return profile()=="kaggle-t4" and os.environ.get("PROMETHEUS_NATIVE_OPERATION")=="bounded-training"


def container_telemetry():
    return kaggle_probe() or bounded_training() or kaggle_campaign() or kaggle_search()


def kaggle_search():
    return profile()=="kaggle-t4" and os.environ.get("PROMETHEUS_NATIVE_OPERATION")=="r2-search"


def kaggle_campaign():
    return profile()=="kaggle-t4" and os.environ.get("PROMETHEUS_NATIVE_OPERATION")=="experiment-a"

def group_location():
    membership = Path("/proc/self/cgroup").read_text().splitlines()
    if len(membership) != 1 or not membership[0].startswith("0::/"):
        raise RuntimeError("HOLD: unified cgroup v2 telemetry required")
    group = Path(membership[0][3:])
    mounts = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()
              if " - cgroup2 " in line and line.split()[4] == "/sys/fs/cgroup"]
    if len(mounts) != 1 or ".." in group.parts:
        raise RuntimeError("HOLD: ambiguous cgroup mount")
    root = Path(mounts[0][4])
    mount_group = Path(mounts[0][3])
    if mount_group != Path("/") or any((root / name).exists()
                                       for name in ("cgroup.type","memory.max","cpu.max")):
        if not (container_telemetry() and group == mount_group == Path("/")
                and "ro" in mounts[0][5].split(",") and "nsdelegate" in mounts[0][-1].split(",")):
            raise RuntimeError("HOLD: ancestor cgroup limits hidden by the mount or namespace")
    leaf = root / group.relative_to("/")
    if str(os.getpid()) not in (leaf / "cgroup.procs").read_text().splitlines():
        raise RuntimeError("HOLD: cgroup membership cannot be verified")
    return root, leaf


def number(value):
    if not value.isascii() or not value.isdecimal():
        raise ValueError("Invalid numeric telemetry")
    return int(value)


def key_values(path):
    return dict(line.split(maxsplit=1) for line in path.read_text().splitlines())


def linux_sample(disk, *, root, leaf, proc, affinity):
    raw, unit = key_values(proc / "meminfo")["MemAvailable:"].split()
    if unit != "kB" or affinity <= 0 or not leaf.is_relative_to(root):
        raise ValueError("Invalid Linux resource telemetry")
    available = number(raw) * 1024
    threads = affinity
    bounded = container_telemetry() and leaf == root
    if not bounded and not {"cpu","memory"}.issubset((root / "cgroup.controllers").read_text().split()):
        raise RuntimeError("HOLD: required cgroup controllers are unavailable")
    events = {"host_oom_kill": number(key_values(proc / "vmstat")["oom_kill"])}
    limits = {"affinity_cpus":affinity}
    if bounded:
        limits["ancestor_limits"] = "unverified"
        if not (root / "memory.max").is_file():
            raise ValueError("Finite container memory limit required")
    group = leaf
    while True:
        # Only the actual hierarchy root lacks cgroup.type and per-group limits.
        if group != root or (group / "cgroup.type").exists() or (group / "memory.max").exists():
            current = number((group / "memory.current").read_text().strip())
            for filename in ("memory.high", "memory.max"):
                limit = (group / filename).read_text().strip()
                limits[f"{group}:{filename}"] = limit
                if bounded and filename=="memory.max" and limit=="max":
                    raise ValueError("Finite container memory limit required")
                if limit != "max":
                    available = min(available, max(0, number(limit) - current))
            counters = key_values(group / "memory.events")
            for key in ("oom", "oom_kill"):
                events[f"{group}:{key}"] = number(counters[key])
            quota, period = (group / "cpu.max").read_text().split()
            if bounded and quota=="max":
                raise ValueError("Finite container CPU quota required")
            limits[f"{group}:cpu.max"] = [quota,period]
            period = number(period)
            if period == 0 or (quota != "max" and number(quota) == 0):
                raise ValueError("Invalid cgroup CPU quota")
            if quota != "max":
                threads = min(threads, max(1, number(quota) // period))
        elif not (group / "cgroup.subtree_control").is_file():
            raise RuntimeError("HOLD: unrecognized cgroup hierarchy root")
        if group == root:
            break
        group = group.parent
    pressure_path = leaf / "memory.pressure"
    if not bounded and leaf == root and not pressure_path.exists():
        pressure_path = proc / "pressure/memory"
    pressure = pressure_path.read_text().splitlines()
    if container_telemetry():
        full, = [line for line in pressure if line.startswith("full ")]
        total, = [word[6:] for word in full.split() if word.startswith("total=")]
        events["memory_full_stall_us"] = number(total)
    if not any(line.startswith("full ") and "total=" in line for line in pressure):
        raise ValueError("Missing memory pressure telemetry")
    return dict(available=available, cpu_threads=min(4, threads), events=events, limits=limits,
                memory_pressure=pressure, disk_free=shutil.disk_usage(disk).free)


def host_sample():
    root, leaf = group_location()
    disk = PROJECT / "experiments"
    return linux_sample(disk if disk.exists() else PROJECT, root=root, leaf=leaf, proc=Path("/proc"),
                        affinity=len(os.sched_getaffinity(0)))


def select_uuid(identifier):
    if not GPU_UUID.fullmatch(identifier):
        raise ValueError("One complete GPU UUID required")
    if "torch" in sys.modules:
        raise RuntimeError("Select the GPU before importing torch")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        allowed = mask.split(",")
        if (identifier not in allowed or len(set(allowed)) != len(allowed)
                or any(not GPU_UUID.fullmatch(item) for item in allowed)):
            raise RuntimeError("HOLD: existing CUDA visibility does not authorize this UUID")
    os.environ["CUDA_VISIBLE_DEVICES"] = identifier


def gpu_sample(identifier, name):
    columns = "uuid,name,driver_version,memory.total,memory.free,temperature.gpu"
    raw = subprocess.check_output(["nvidia-smi", "-i", identifier, "--query-gpu=" + columns,
                                   "--format=csv,noheader,nounits"], text=True, timeout=3)
    row, = csv.reader(raw.splitlines(), skipinitialspace=True)
    actual, model, driver, total, free, temperature = row
    total, free, temperature = map(number, (total, free, temperature))
    if (actual != identifier or not model or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", driver)
            or not 0 < free <= total or temperature >= 85
            or (name == "kaggle-t4" and model not in ("Tesla T4", "NVIDIA T4"))):
        raise RuntimeError("HOLD: GPU identity, memory or temperature outside profile")
    return dict(uuid=actual, model=model, driver=driver, total=total*MIB,
                free=free*MIB, temperature=temperature)


def destination():
    """Stable fields only. The same contract must hold in supervisor and worker."""
    name = profile()
    validate_host(name, platform.release(), Path("/kaggle/working").is_dir(), PROJECT)
    identifier = os.environ["CUDA_VISIBLE_DEVICES"]
    if not GPU_UUID.fullmatch(identifier):
        raise ValueError("Expected a single selected UUID")
    gpu = gpu_sample(identifier, name)
    sample = host_sample()
    return dict(profile=name, gpu={k:gpu[k] for k in ("uuid","model","driver","total")},
                boot=gpu_scope.boot(), kernel=platform.release(), machine=platform.machine(),
                python=sys.version, libc=list(platform.libc_ver()),
                image=os.environ.get("KAGGLE_DOCKER_IMAGE"),
                packages={k:version(k) for k in ("torch","torchvision","numpy","psutil")},
                pid_ns=Path("/proc/self/ns/pid").stat().st_ino,
                mount_ns=Path("/proc/self/ns/mnt").stat().st_ino,
                cgroup=Path("/proc/self/cgroup").read_text().strip(), events=sample["events"],
                limits=sample["limits"], cpu_threads=sample["cpu_threads"])


def contract():
    return json.loads(os.environ["PROMETHEUS_NATIVE_CONTRACT"])


def validate_contract():
    if contract() != destination():
        raise RuntimeError("HOLD: native runtime identity or OOM counters changed")


def signature():
    return hashlib.sha256(json.dumps(contract(),sort_keys=True).encode()).hexdigest()


def runtime_sample():
    sample = host_sample()
    sample["gpu"] = gpu_sample(os.environ["CUDA_VISIBLE_DEVICES"], profile())
    return sample


def verify_cuda(cuda):
    if profile() == "victus-wsl2":
        if "RTX 2050" not in cuda.get_device_name():
            raise RuntimeError("Unexpected Victus GPU")
        return
    expected = contract()["gpu"]
    props = cuda.get_device_properties(0)
    actual = str(props.uuid).removeprefix("GPU-").lower()
    if (cuda.device_count() != 1 or actual != expected["uuid"][4:].lower()
            or (profile()=="kaggle-t4" and (props.major,props.minor)!=(7,5))):
        raise RuntimeError("HOLD: CUDA logical device differs from selected GPU")


def campaign_path(directory):
    if profile() == "victus-wsl2":
        return directory / "experiment-a"
    identifier = os.environ.get("PROMETHEUS_CAMPAIGN_ID","")
    if not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("Fresh native campaign identifier required")
    return directory / ("experiment-a-" + identifier)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES[1:])
    parser.add_argument("operation", choices=("probe", "run", "experiment-a"))
    parser.add_argument("gpu_uuid")
    parser.add_argument("--campaign-id", help="Separately authorized fresh 32-character lowercase hex ID")
    args = parser.parse_args()
    if args.operation=="experiment-a" and args.profile!="kaggle-t4":
        parser.error("experiment-a admission requires kaggle-t4")
    if args.operation != "probe" and not re.fullmatch("[0-9a-f]{32}", args.campaign_id or ""):
        parser.error("run requires an explicit fresh --campaign-id")
    if args.operation == "probe" and args.campaign_id is not None:
        parser.error("a probe uses its own identity")
    os.environ["PROMETHEUS_A_LAUNCH_MS"] = str(time.time_ns()//1_000_000)
    os.environ["PROMETHEUS_PROFILE"] = args.profile
    os.environ["PROMETHEUS_NATIVE_OPERATION"] = args.operation
    select_uuid(args.gpu_uuid)
    identity = destination()
    os.environ["PROMETHEUS_NATIVE_CONTRACT"] = json.dumps(identity, sort_keys=True)
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(identity["cpu_threads"])
    identifier = args.campaign_id or uuid4().hex
    os.environ["PROMETHEUS_CAMPAIGN_ID"] = identifier
    experiments = PROJECT / "experiments"
    experiments.mkdir(exist_ok=True)
    if experiments.resolve() != experiments:
        raise RuntimeError("HOLD: noncanonical slot directory")
    if args.operation == "probe":
        directory = experiments / ("startup-" + identifier)
        directory.mkdir(mode=0o700)
        module, argument = "prometheus.startup_probe", str(directory)
    else:
        module, argument = "prometheus.experiment_a", "run"
    os.execv(sys.executable, [sys.executable, "-B", "-m", module, argument])


if __name__ == "__main__":
    main()
