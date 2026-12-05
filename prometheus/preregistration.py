"""Review a first Experiment A worker's witnessed exit before trainer entry."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import stat

from . import gpu_scope
from .native_runtime import PROJECT as PROJECT_ROOT


def require(condition, message):
    if not condition:
        raise ValueError("HOLD: "+message)


@contextmanager
def locked(path, writable=False):
    flags = os.O_RDWR if writable else os.O_RDONLY
    fd = os.open(path,flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd,"r+b" if writable else "rb") as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_nlink==1,"unexpected lock identity")
        fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream


def review(token, reason, *, release=False):
    require(reason.strip() and len(reason)<=500,"operator reason required")
    directory = PROJECT_ROOT/"experiments"
    root = directory/"experiment-a"
    require(root==root.resolve(strict=True),"unexpected campaign path")
    audit = gpu_scope.receipt_path(directory,token,"prereg-clearance")
    with locked(root/"campaign.lock"), locked(directory/".gpu-training.lock",release) as slot:
        raw = slot.read(16385)
        if not raw and audit.exists():
            prior = json.loads(gpu_scope.read_bytes(audit))
            require(prior["token"]==token and prior["reason"]==reason and prior["uid"]==os.getuid(),
                    "conflicting previous clearance")
            return prior
        decision = gpu_scope.inspect_reservation(directory,io.BytesIO(raw))
        require(decision.get("reservation")==token and decision["state"]=="quiescent",
                "missing bound quiescence or cost proof")
        record = json.loads(raw)
        require(record.get("startup_protocol")==1,"worker had no pre-registration witness protocol")
        name = "candidate-00"
        require(record["device"]=="cuda" and record["output"]=="experiments/experiment-a/"+name
                and record["memory_root"]=="experiments/experiment-a/memory","unexpected scope binding")
        names = {"campaign.json","campaign.lock",*(name+suffix for suffix in (
            ".intent.json",".dispatched",".preregistration.json",".failure.json"))}
        require({p.name for p in root.iterdir()}==names,"missing witness or unexpected campaign/store artifacts")
        hashes = {}
        def load(path):
            data = gpu_scope.read_bytes(path)
            hashes[path.name] = hashlib.sha256(data).hexdigest()
            return json.loads(data)
        origin = load(root/"campaign.json")
        intent = load(root/(name+".intent.json"))
        witness = load(root/(name+".preregistration.json"))
        failure = load(root/(name+".failure.json"))
        receipt = gpu_scope.receipt_path(directory,token,"closeout")
        proof = load(receipt)
        require(proof["reservation_sha256"]==hashlib.sha256(raw).hexdigest()
                and proof["reservation"]==token and proof["status"]==75
                and proof["scope"]=="linux_subreaper_echild_v1"
                and origin["boot"]==record["boot_id"]==proof["boot_id"]
                and witness["phase"]=="before_trainer" and witness["token"]==token
                and type(proof["worker_pid"]) is int and proof["worker_pid"]>0
                and witness["pid"]==proof["worker_pid"],"worker exit or phase mismatch")
        require(record["boot_id"]==gpu_scope.boot()
                and record["pid_namespace"]==witness["pid_namespace"]==Path("/proc/self/ns/pid").stat().st_ino
                and witness["supervisor_pid"]==record["pid"] and type(witness["start_ticks"]) is int
                and witness["start_ticks"]>=record["start_ticks"],"process identity cannot be verified")
        try:
            current = Path("/proc",str(witness["pid"]),"stat").read_text()
        except FileNotFoundError:
            pass
        else:
            require(int(current.rsplit(")",1)[1].split()[19])!=witness["start_ticks"],
                    "original worker still present")
        require(intent["name"]==name and intent["token"]==token
                and gpu_scope.read_bytes(root/(name+".dispatched"))==token.encode()
                and intent["spec"]==origin["schedule"][0]==failure["candidate"]
                and failure["decision"]=="HOLD" and failure["receipt"]==receipt.name
                and type(failure["supervisor_exit"]) is int and failure["supervisor_exit"]!=0,
                "campaign intent or failure mismatch")
        start,end = proof["start_ns"],proof["end_ns"]
        require(start==intent["start_ns"]==record["start_ns"]==witness["start_ns"]
                and 0<origin["start_ns"]<=start<=witness["clock_ns"]<=end<=intent["deadline"]
                and intent["deadline"]==origin["start_ns"]+10770*10**9
                and intent["wall_deadline"]==origin["wall_ns"]+10770*10**9
                and 0<end-start==decision["upper_ns"]==proof["upper_ns"]
                and 0<intent["limit"]<=(intent["deadline"]-start)/1e9
                and type(failure["elapsed_ns"]) is int and end-origin["start_ns"]<=failure["elapsed_ns"],
                "inconsistent budget evidence")
        evidence = dict(token=token,uid=os.getuid(),reason=reason,worker_pid=witness["pid"],
                        reservation=record,hashes=hashes,upper_ns=end-start,elapsed_ns=failure["elapsed_ns"])
        if release:
            gpu_scope.persist(audit,evidence)
            slot.truncate(0)
            os.fsync(slot.fileno())
        return evidence


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("token")
    parser.add_argument("--reason",required=True)
    parser.add_argument("--release",action="store_true")
    args=parser.parse_args()
    try:
        print(json.dumps(review(args.token,args.reason,release=args.release)))
    except (ValueError,OSError,KeyError,TypeError,IndexError) as error:
        parser.exit(1,f"Clearance stopped: {error}\n")
