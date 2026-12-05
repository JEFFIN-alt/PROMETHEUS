"""Operator retirement of the reviewed legacy Experiment A campaign only."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import time

from . import gpu_scope
from .native_runtime import PROJECT as PROJECT_ROOT
from .preregistration import locked, require

TOKEN = "00000000000000000000000000000000"
ROOT = "experiment-a"
SLOT = ".gpu-training.lock"
CLOSEOUT = f".gpu-{TOKEN}.closeout.json"
HOST = ".experiment-a-host.json"
RECEIPT = ".experiment-a.permanently-retired.json"
# Original machine-local hashes withheld. Missing pins fail closed.
PINS = {
    "experiment-a/campaign.json":None,
    "experiment-a/campaign.lock":None,
    "experiment-a/candidate-00.dispatched":None,
    "experiment-a/candidate-00.failure.json":None,
    "experiment-a/candidate-00.intent.json":None,
    "experiment-a/candidate-00.pressure.json":None,
    SLOT:None,
    CLOSEOUT:None,
    HOST:None,
}


def guard(directory, path):
    if path.is_relative_to(directory/ROOT) and os.path.lexists(directory/RECEIPT):
        raise ValueError("HOLD: permanently retired campaign identity and store")


def retire(reason, *, apply=False):
    require(0<len(reason.strip())<=500,"operator reason required")
    directory = PROJECT_ROOT/"experiments"
    root = directory/ROOT
    require(root.resolve(strict=True)==root,"noncanonical campaign directory")
    target = directory/RECEIPT
    with locked(root/"campaign.lock"), locked(directory/SLOT,apply) as slot:
        actual = slot.read(16385)
        prior = json.loads(gpu_scope.read_bytes(target)) if os.path.lexists(target) else None
        require({ROOT+"/"+p.name for p in root.iterdir()}==
                {key for key in PINS if key.startswith(ROOT+"/")},"unexpected or missing campaign evidence")
        require({p.name for p in directory.glob(f".gpu-{TOKEN}.*.json")}=={CLOSEOUT},
                "conflicting reservation receipts")
        files = {}
        for name,digest in PINS.items():
            if prior is not None and name in (SLOT,HOST):
                raw = base64.b64decode(prior["files"][name],validate=True)
            elif name==SLOT:
                raw = actual
            else:
                raw = gpu_scope.read_bytes(directory/name)
            require(hashlib.sha256(raw).hexdigest()==digest,"evidence hash mismatch: "+name)
            files[name] = raw
        released = prior is not None and not actual
        require(released or actual==files[SLOT],"unexpected current reservation")
        decision = gpu_scope.inspect_reservation(directory,io.BytesIO(files[SLOT]))
        require(decision.get("reservation")==TOKEN and decision["state"]=="quiescent","invalid closeout")
        record = json.loads(files[SLOT])
        proof = json.loads(files[CLOSEOUT])
        state = json.loads(files[ROOT+"/campaign.json"])
        intent = json.loads(files[ROOT+"/candidate-00.intent.json"])
        failure = json.loads(files[ROOT+"/candidate-00.failure.json"])
        require(proof["status"]==74 and record["boot_id"]==state["boot"]
                and record["start_ns"]==intent["start_ns"] and intent["token"]==TOKEN
                and failure["decision"]=="HOLD" and failure["receipt"]==CLOSEOUT
                and failure["candidate"]==intent["spec"]==state["schedule"][0]
                and state["start_ns"]<=intent["start_ns"]<proof["end_ns"]<=intent["deadline"]
                and failure["elapsed_ns"]>=proof["end_ns"]-state["start_ns"],
                "ambiguous accounting or identity")
        if not released and gpu_scope.boot()==state["boot"]:
            require(Path("/proc/self/ns/pid").stat().st_ino==record["pid_namespace"],
                    "incompatible process namespace")
            # No legacy worker start ticks: conservatively decline even on PID reuse.
            for pid in (record["pid"],proof["worker_pid"]):
                try:
                    Path("/proc",str(pid),"stat").stat()
                except FileNotFoundError:
                    continue
                raise ValueError("HOLD: legacy PID still present")
        archive = dict(version=1,state="permanently_retired",registration="unresolved",
                       replay_permitted=False,budget_transfer_permitted=False,token=TOKEN,
                       transferable_budget_ns=0,original_deadline_utc_ns=state["wall_ns"]+10800*10**9,
                       retired_utc_ns=prior["retired_utc_ns"] if prior is not None else time.time_ns(),
                       reason=reason,uid=os.getuid(),upper_ns=decision["upper_ns"],
                       elapsed_at_failure_ns=failure["elapsed_ns"],sha256=PINS,
                       files={k:base64.b64encode(v).decode("ascii") for k,v in files.items()})
        if prior is not None:
            require(prior==archive,"conflicting or damaged retirement receipt")
        if apply and not released:
            # persist fsyncs the archive and parent even on retry of an existing link.
            gpu_scope.persist(target,archive)
            require(json.loads(gpu_scope.read_bytes(target))==archive,"archive readback mismatch")
            slot.truncate(0)
        if apply:
            os.fsync(slot.fileno())
        return "retired" if released or apply else "eligible for retirement (read-only)"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reason",required=True)
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    try:
        print(retire(args.reason,apply=args.apply))
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.exit(1,f"Retirement stopped: {error}\n")
