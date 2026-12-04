"""Atomic local checkpoint writes and restricted loading; automatic resume is deferred."""
import json
import math
import os
from pathlib import Path
import tempfile
import torch
from ..reproducibility import canonical_digest

SCHEMA_VERSION = 1


def _atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda handle: handle.write(payload))


def save_checkpoint(path, payload):
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint payload must be a dictionary")
    if "schema_version" in payload:
        raise ValueError("schema_version is reserved for the checkpoint writer")
    envelope = {"schema_version": SCHEMA_VERSION, **payload}
    _validate_envelope(envelope)
    _atomic_write(path, lambda handle: torch.save(envelope, handle))


def _validate_envelope(payload):
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint envelope must be a dictionary")
    version = payload.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError("Unsupported checkpoint schema")
    expected = {
        "model": dict, "optimizer": dict, "epoch": int, "history": list,
        "config": dict, "config_sha256": str, "split_sha256": str, "random_state": dict,
    }
    for key, kind in expected.items():
        if not isinstance(payload.get(key), kind) or (kind is int and type(payload[key]) is not int):
            raise ValueError(f"Invalid checkpoint field: {key}")
    loss = payload.get("best_validation_loss")
    if type(loss) not in (int, float) or not math.isfinite(loss) or payload["epoch"] < 1:
        raise ValueError("Invalid checkpoint epoch or best validation loss")
    for key in ("dataset_metadata", "model_spec", "task_spec", "scheduler", "amp_scaler"):
        if key in payload and payload[key] is not None and not isinstance(payload[key], dict):
            raise ValueError(f"Invalid checkpoint field: {key}")


def load_checkpoint(path, expected_config=None, expected_split_sha256=None):
    # Only load project-produced, trusted checkpoints; weights_only also restricts unpickling.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _validate_envelope(payload)
    if canonical_digest(payload["config"]) != payload["config_sha256"]:
        raise ValueError("Checkpoint configuration digest mismatch")
    if expected_config is not None and canonical_digest(expected_config) != payload["config_sha256"]:
        raise ValueError("Checkpoint is incompatible with the expected configuration")
    if expected_split_sha256 is not None and expected_split_sha256 != payload["split_sha256"]:
        raise ValueError("Checkpoint dataset split mismatch")
    return payload
