"""Schema-2 envelopes and the filesystem/SQLite publication boundary."""
import hashlib
import json
import os
import logging
from pathlib import PurePosixPath
import random
import resource
import time

import numpy as np
import torch

from ..config import PROJECT_ROOT
from ..memory.canonical import canonical
from ..memory.publications import Publications, sha
from ..reproducibility import canonical_digest
from ..publication_policy import PublicationPolicy
from .immutable import directory, leaf, measure, publish_file, reader

log = logging.getLogger("prometheus")


class CommitOutcomeUnknown(RuntimeError):
    """Readback failed following a possible commit. The caller must leave the lifecycle alone."""


class ArtifactIntegrityError(ValueError):
    def __init__(self, checkpoint, message):
        super().__init__(message)
        self.checkpoint = checkpoint


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    if value is None or type(value) in (str, int, bool, float):
        return value
    raise ValueError("Unsupported checkpoint state object")


def capture_state(model, optimizer, data, device, config, scientific):
    names = {id(t): name for name, t in model.named_parameters()}
    numpy = np.random.get_state()
    gpu = ({"status": "enabled", "device": str(device), "state": torch.cuda.get_rng_state(device)}
           if device.type == "cuda" else {"status": "disabled"})
    return dict(model=cpu_tree(model.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
                optimizer_spec=dict(version=1, id=scientific["optimizer"]["id"], groups=[
                    [names[id(t)] for t in g["params"]] for g in optimizer.param_groups]),
                architecture=scientific["model"], model_spec={k: scientific["model"][k] for k in ("family","version")},
                task_spec=scientific["task"], dataset_metadata=data.metadata.as_dict(),
                scheduler={"status": "disabled"}, amp_scaler={"status": "disabled"},
                config=config.as_dict(), config_sha256=canonical_digest(config.as_dict()),
                split_sha256=data.split["split_sha256"], numerics=scientific["numerics"],
                boundary="completed_epoch_v1", sampler=scientific["loader"],
                random_state={"python": random.getstate(), "numpy": {"algorithm": numpy[0],
                    "keys": numpy[1].tolist(), "position": numpy[2], "has_gauss": numpy[3],
                    "cached_gaussian": numpy[4]}, "torch_cpu": torch.get_rng_state(), "cuda": gpu,
                    "training_loader": data.training.generator.get_state(),
                    "validation_loader": data.validation.generator.get_state(),
                    "workers": {"status": "unsupported" if config.num_workers else "disabled"},
                    "custom_transform": {"status": "unsupported" if data.metadata.preprocessing.get("augmentation")
                                         else "disabled"}})


def validate_optimizer(envelope):
    optimizer = envelope["optimizer"]
    spec = envelope["optimizer_spec"]
    if (spec.get("id") != "torch.optim.AdamW" or type(spec.get("version")) is not int
            or spec["version"] != 1 or set(optimizer) != {"state", "param_groups"}
            or not isinstance(optimizer["state"], dict)):
        raise ValueError("Invalid checkpoint AdamW state dictionary")

    # The supported worker constructs one group from model.parameters() in registration order.
    names = [entry[0] for entry in envelope["architecture"]["parameter_layout"]]
    groups = optimizer["param_groups"]
    if (not names or len(set(names)) != len(names) or spec.get("groups") != [names]
            or not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], dict)):
        raise ValueError("Invalid optimizer parameter groups")
    group = groups[0]
    ids = group.get("params")
    if (not isinstance(ids, list) or any(type(i) is not int for i in ids)
            or ids != list(range(len(names))) or type(group.get("amsgrad")) is not bool):
        raise ValueError("Invalid optimizer parameter IDs or group options")

    # AdamW initializes moments lazily, so unused parameters may have no entry at all.
    moments = {"exp_avg", "exp_avg_sq"}
    if group["amsgrad"]:
        moments.add("max_exp_avg_sq")
    for index, entry in optimizer["state"].items():
        if (type(index) is not int or not 0 <= index < len(names)
                or not isinstance(entry, dict) or set(entry) != moments | {"step"}):
            raise ValueError("Invalid optimizer parameter state")
        step = entry["step"]
        if (not isinstance(step, torch.Tensor) or step.device.type != "cpu"
                or step.layout != torch.strided or step.ndim != 0
                or step.dtype not in (torch.float32, torch.float64)
                or not step.item().is_integer() or step.item() < 0):
            raise ValueError("Invalid optimizer step")
        parameter = envelope["model"][names[index]]
        for field in moments:
            value = entry[field]
            if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                    or value.shape != parameter.shape or value.dtype != parameter.dtype
                    or value.layout != parameter.layout):
                raise ValueError("Invalid optimizer moment tensor")


def validate(envelope, doc):
    if (not isinstance(envelope, dict) or type(envelope.get("schema_version")) is not int
            or envelope["schema_version"] != 2 or canonical(envelope.get("publication")) != canonical(doc)
            or envelope.get("epoch") != doc["epoch"] or envelope.get("global_step") != doc["step"]
            or envelope.get("boundary") != "completed_epoch_v1"
            or sha(canonical(doc["metrics"])) != doc["metrics_digest"]):
        raise ValueError("Invalid checkpoint schema or publication identity")
    for key in ("model", "optimizer", "optimizer_spec", "architecture", "dataset_metadata", "task_spec",
                "config", "numerics", "sampler", "random_state"):
        if not isinstance(envelope.get(key), dict):
            raise ValueError(f"Invalid checkpoint field {key}")
    if canonical_digest(envelope["config"]) != envelope["config_sha256"]:
        raise ValueError("Invalid checkpoint configuration")
    for key in ("amp_scaler", "scheduler"):
        component = envelope.get(key)
        if component == {"status": "disabled"}:
            continue
        if (not isinstance(component, dict) or component.get("status") != "enabled"
                or type(component.get("version")) is not int or component["version"] < 1
                or not isinstance(component.get("id"), str) or not component["id"]
                or not isinstance(component.get("state"), dict)):
            raise ValueError(f"Invalid checkpoint {key} component")
    rng = envelope["random_state"]
    for name in ("workers", "custom_transform"):
        if rng.get(name) not in ({"status": "disabled"}, {"status": "unsupported"}):
            raise ValueError("Invalid checkpoint RNG capability")
    for k in ("training_loader", "validation_loader", "torch_cpu"):
        t = rng.get(k)
        if not isinstance(t, torch.Tensor) or t.ndim != 1 or t.dtype != torch.uint8 or not t.numel():
            raise ValueError("Invalid checkpoint generator state")
        torch.Generator().set_state(t)
    random.Random().setstate(rng["python"])
    n = rng["numpy"]
    np.random.RandomState(0).set_state((n["algorithm"], np.array(n["keys"], dtype=np.uint32),
                                       n["position"], n["has_gauss"], n["cached_gaussian"]))
    gpu = rng["cuda"]
    if gpu != {"status": "disabled"} and (gpu["status"] != "enabled" or not gpu["device"].startswith("cuda:")
            or not isinstance(gpu["state"], torch.Tensor) or gpu["state"].dtype != torch.uint8
            or gpu["state"].ndim != 1 or not gpu["state"].numel()):
        raise ValueError("Invalid checkpoint CUDA state")
    if (not envelope["model"] or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                                         for k,v in envelope["model"].items())):
        raise ValueError("Invalid checkpoint model state")
    for name, shape, dtype in envelope["architecture"]["parameter_layout"]:
        tensor = envelope["model"][name]
        if list(tensor.shape) != list(shape) or str(tensor.dtype) != dtype:
            raise ValueError("Invalid model parameter layout")
    validate_optimizer(envelope)


def manifest(row, artifact):
    return {"manifest_version": 1, "checkpoint_schema": 2, "artifact_key": row["artifact_key"],
            "checkpoint_sha256": artifact[0], "checkpoint_bytes": artifact[1],
            "intent_sha256": row["intent_hash"], "publication": json.loads(row["intent"])}


def receipt(row):
    return tuple(row[k] for k in ("artifact_hash","artifact_size","manifest_hash","manifest_size"))


class StateHash:
    def __init__(self, limit, chunk):
        self.limit = limit
        self.chunk = chunk
        self.size = 0
        self.digest = hashlib.sha256()
        self.hash_seconds = 0.0

    def write(self, data):
        self.size += len(data)
        if self.size > self.limit:
            raise ValueError("Checkpoint state exceeds publication size limit")
        started = time.perf_counter()
        view = memoryview(data)
        for offset in range(0, len(view), self.chunk):
            self.digest.update(view[offset:offset + self.chunk])
        self.hash_seconds += time.perf_counter() - started
        return len(data)

    def flush(self):
        pass


def file_identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def check_file_identities(observed):
    for key, expected in observed.items():
        path = PurePosixPath(key)
        with directory(str(path.parent)) as fd:
            current = os.stat(leaf(path.name), dir_fd=fd, follow_symlinks=False)
            if file_identity(current) != expected:
                raise ValueError("Verified checkpoint file identity changed before commit")


def _stats():
    return {"hash_seconds": 0.0, "peak_temp_bytes": 0}


def observations(stats, started, measured):
    return {**stats, "publication_seconds": time.perf_counter() - started, "artifact_bytes": measured[1],
            "manifest_bytes": measured[3],
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


class Checkpoints:
    def __init__(self, repository, policy=None, boundary=None):
        self.records = Publications(repository)
        self.policy = policy or PublicationPolicy()
        self.boundary = boundary or (lambda stage: None)

    def _read(self, row, expected, stats, observed=None):
        path = PurePosixPath(row["artifact_key"])
        doc = json.loads(row["intent"])
        with directory(str(path.parent)) as fd:
            with reader(fd, leaf(PurePosixPath(row["manifest_key"]).name), self.policy.manifest_bytes) as stream:
                if measure(stream, self.policy.chunk_bytes, self.policy.manifest_bytes, stats) != expected[2:]:
                    raise ArtifactIntegrityError(row["id"], "Checkpoint manifest digest or size mismatch")
                if observed is not None:
                    observed[row["manifest_key"]] = file_identity(os.fstat(stream.fileno()))
                if stream.read(self.policy.manifest_bytes + 1) != canonical(manifest(row, expected[:2])):
                    raise ValueError("Checkpoint manifest content mismatch")
            with reader(fd, leaf(path.name), self.policy.checkpoint_bytes) as stream:
                if measure(stream, self.policy.chunk_bytes, self.policy.checkpoint_bytes, stats) != expected[:2]:
                    raise ArtifactIntegrityError(row["id"], "Checkpoint artifact digest or size mismatch")
                if observed is not None:
                    observed[row["artifact_key"]] = file_identity(os.fstat(stream.fileno()))
                envelope = torch.load(stream, map_location="cpu", weights_only=True)
        validate(envelope, doc)
        contracts = self.records.contracts(row)
        spec = contracts["experiment"]
        resume = contracts["resume"]
        for field, expected_value in (("architecture", spec["model"]), ("numerics", spec["numerics"]),
                                      ("task_spec", spec["task"]), ("sampler", spec["loader"]),
                                      ("dataset_metadata", contracts["dataset"]["metadata"])):
            if canonical(envelope[field]) != canonical(expected_value):
                raise ValueError(f"Checkpoint {field} differs from registered experiment")
        group = envelope["optimizer"]["param_groups"][0]
        options = {key: value for key, value in group.items() if key != "params"}
        if canonical(options) != canonical(spec["optimizer"]["defaults"]):
            raise ValueError("Optimizer group options differ from registered experiment")
        device = resume["runtime"]["device"]
        cuda = envelope["random_state"]["cuda"]
        scheduler = spec.get("scheduler")
        if ((scheduler is None) != (envelope["scheduler"]["status"] == "disabled")
                or (scheduler is not None and any(envelope["scheduler"].get(k) != scheduler.get(k)
                                                  for k in ("id", "version")))
                or bool(spec["numerics"]["amp"]) != (envelope["amp_scaler"]["status"] == "enabled")):
            raise ValueError("Checkpoint scheduler or AMP differs from registered execution")
        if ((device.startswith("cuda") and cuda.get("device") != device)
                or (device == "cpu" and cuda["status"] != "disabled")
                or envelope["optimizer_spec"]["id"] != spec["optimizer"]["id"]):
            raise ValueError("Checkpoint runtime or optimizer differs from resume contract")
        return envelope

    def open(self, checkpoint, *, _observed=None):
        row = self.records.record(checkpoint)
        if row["state"] != "COMMITTED":
            raise ValueError("Checkpoint has no committed receipt")
        try:
            return self._read(row, receipt(row), _stats(), _observed)
        except FileNotFoundError as error:
            self.observe(row, "checkpoint integrity failure", "open", error)
            raise ArtifactIntegrityError(row["id"], "Committed checkpoint file missing") from error
        except Exception as error:
            self.observe(row, "checkpoint integrity failure", "open", error)
            raise

    def resolve(self, run, which, expected_config=None, expected_split_sha256=None):
        if which not in ("latest","best"):
            raise ValueError("Unknown checkpoint reference")
        envelope = self.open(self.records.progress(run)[which])
        if expected_config is not None and canonical_digest(expected_config) != envelope["config_sha256"]:
            raise ValueError("Checkpoint configuration mismatch")
        if expected_split_sha256 is not None and envelope["split_sha256"] != expected_split_sha256:
            raise ValueError("Checkpoint dataset split mismatch")
        return envelope

    def observe(self, row, reason, stage, error):
        try:
            self.records.observe(row, reason, stage, error)
        except Exception:
            log.exception("Could not persist secondary checkpoint diagnostic")

    def publish(self, owner, request, state, verify_final=None):
        started = time.perf_counter()
        stats = _stats()
        reserved = {"schema_version", "publication", "epoch", "global_step"}
        if reserved.intersection(state):
            raise ValueError("Reserved checkpoint field")
        self.boundary("before_intent")
        # Bind a byte-level state identity even when a process dies before the first artifact write.
        state_hash = StateHash(self.policy.checkpoint_bytes, self.policy.chunk_bytes)
        torch.save(state, state_hash)
        stats["hash_seconds"] += state_hash.hash_seconds
        try:
            row = self.records.prepare(owner, **request, state_hash=state_hash.digest.hexdigest())
        except Exception as error:
            self.records.rejection(owner, error)
            raise
        stage = "after_intent"
        try:
            self.boundary(stage)
            doc = json.loads(row["intent"])
            envelope = dict(state, schema_version=2, publication=doc, epoch=doc["epoch"], global_step=doc["step"])
            validate(envelope, doc)
            if row["state"] == "COMMITTED":
                self._read(row, receipt(row), stats)
                return doc, observations(stats, started, receipt(row))
            path = PurePosixPath(row["artifact_key"])
            root = PROJECT_ROOT / path.parent
            self.policy.admit(root, self.records.db.path)
            stage = "checkpoint"
            with directory(str(path.parent), sync=True) as fd:
                artifact = publish_file(fd, path.name, lambda f: torch.save(envelope, f),
                                        self.policy.checkpoint_bytes, self.policy, stats, self.boundary,
                                        stage)
                stage = "manifest"
                raw = canonical(manifest(row, artifact))
                info = publish_file(fd, PurePosixPath(row["manifest_key"]).name, lambda f: f.write(raw),
                                    self.policy.manifest_bytes, self.policy, stats, self.boundary,
                                    stage)
            measured = (*artifact, *info)
            stage = "verify"
            observed = {}
            candidate = self._read(row, measured, stats, observed)
            terminal = None
            if doc["final"]:
                if verify_final is None:
                    raise ValueError("Missing final verification")
                best = candidate if doc["best"] == doc["id"] else self.open(doc["best"], _observed=observed)
                terminal = verify_final(candidate, best)
                if not all(terminal["checkpoint_validation"][k]["passed"] is True for k in ("latest","best")):
                    raise ValueError("Final verification failed")
            stage = "commit"
            self.policy.admit(root, self.records.db.path)
            try:
                self.records._commit(owner, row, measured, terminal, self.boundary,
                                     lambda: check_file_identities(observed))
                self.boundary("after_commit")
            except BaseException as error:
                try:
                    actual = self.records.record(row["id"])
                except BaseException as read_error:
                    raise CommitOutcomeUnknown(f"Checkpoint {row['operation_id']} needs readback") from read_error
                if actual["state"] != "COMMITTED":
                    raise
                if actual["intent"] != row["intent"] or receipt(actual) != measured:
                    raise CommitOutcomeUnknown("Conflicting checkpoint readback") from error
            return doc, observations(stats, started, measured)
        except Exception as error:
            self.observe(row, "checkpoint publication error", stage, error)
            raise
