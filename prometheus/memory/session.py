"""Bind one local worker to one fenced attempt, independently of checkpoint I/O."""
import fcntl
import os
import shutil
import sqlite3

from ..config import PROJECT_ROOT
from .dataset import dataset_record, split_record
from .identity import execution_record, identities
from .repository import SQLiteExperimentStore
from .source import component, source_record


def default_memory_root():
    return PROJECT_ROOT / "experiments"


class ResearchSession:
    def __init__(self, root=None, repository_factory=SQLiteExperimentStore):
        self.root = default_memory_root() if root is None else PROJECT_ROOT / root
        from ..retirement import guard
        guard(PROJECT_ROOT/"experiments",self.root)
        if (self.root != self.root.resolve()
                or not self.root.is_relative_to(PROJECT_ROOT / "experiments")):
            raise ValueError("MEMORY root requires a canonical local experiments directory")
        self.repository_factory = repository_factory
        self.owner = self.lock = None

    def start(self, config, data, components, model, task, optimizer, versions, device,
              capabilities, backend, output, repetition, reason, resume_run=None, restore=None):
        parent = next(p for p in (self.root, *self.root.parents) if p.exists())
        if shutil.disk_usage(parent).free < config.minimum_free_disk_mb * 1024**2:
            raise RuntimeError("Insufficient free disk space for MEMORY")
        self.repo = self.repository_factory(self.root / "memory.sqlite3")
        components = {key: component(PROJECT_ROOT, obj) for key, obj in components.items()}
        self.paths = [item["module_path"] for item in components.values()]
        self.source = source_record(PROJECT_ROOT, self.paths)
        self.dataset = dataset_record(data.source, self.root / "manifests")
        split = split_record(self.dataset, data.split, config.validation_fraction)
        execution = execution_record(config, device, capabilities, versions, backend)
        self.ids = identities(config, self.dataset, split, self.source, execution, components=components,
                              model=model, task=task, optimizer=optimizer)
        registration = (self.repo.register(self.ids, repetition, reason) if resume_run is None else
                        self.repo.register(self.ids, repetition, reason, expected_run=resume_run))
        if resume_run is not None:
            if registration.run_id != resume_run or registration.state != "INTERRUPTED":
                raise ValueError("Requested paused run differs from registered experiment or state")
        elif registration.reason != "claimable":
            raise ValueError(f"Run {registration.run_id}: {registration.reason}")
        lock_path = self.root / (registration.run_id + ".lock")
        if lock_path.is_symlink():
            raise ValueError("Unexpected run lock symlink")
        self.lock = lock_path.open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            key = output.relative_to(PROJECT_ROOT).as_posix()
            if resume_run is None:
                if "PROMETHEUS_SLOT_FD" in os.environ:
                    from ..gpu_scope import inherited_slot
                    scope = inherited_slot(PROJECT_ROOT / "experiments")
                    if scope["output"] != key or PROJECT_ROOT / scope["memory_root"] != self.root:
                        raise ValueError("GPU reservation differs from run or store")
                    self.owner = self.repo.claim(registration, self.ids, key, gpu_scope=scope["reservation"])
                else:
                    self.owner = self.repo.claim(registration, self.ids, key)
            else:
                try:
                    parent = restore(registration.run_id)
                except sqlite3.DatabaseError:
                    self.repo.hold_dispatch("Database unavailable during recovery")
                    raise
                self.owner = self.repo.claim(registration, self.ids, key, paused_parent=parent)
        except BaseException:
            self.close()
            raise
        return {**{key: value.digest for key, value in vars(self.ids).items()},
                "run": self.owner.run_id, "attempt": self.owner.attempt_id,
                "generation": self.owner.generation, "repetition": repetition or "default",
                "verified_artifact_reuse": False}

    def verify(self, data):
        current = source_record(PROJECT_ROOT, self.paths).payload()
        previous = self.source.payload()
        if any(current[k] != previous[k] for k in ("commit", "effective")):
            raise ValueError("Effective scientific source changed during execution")
        if dataset_record(data.source) != self.dataset:
            raise ValueError("Dataset snapshot changed during execution")
        if split_record(self.dataset, data.split, self.ids.split.payload()["validation_fraction"]) != self.ids.split:
            raise ValueError("Dataset split changed during execution")

    def finish(self, result):
        if self.owner is None:
            return
        state = result["status"].upper()
        reason = result["termination_reason"]
        if state == "INTERRUPTED":
            self.repo.finish(self.owner, "INTERRUPTING", reason, {})
        evidence = {key: result[key] for key in ("history", "resource_monitor", "run_wall_seconds",
                    "checkpoint_validation", "pause_budget") if key in result}
        evidence.update(phase=result["phase"], termination_reason=reason)
        self.repo.finish(self.owner, state, reason, evidence)

    def close(self):
        if self.lock is not None:
            self.lock.close()
            self.lock = None
