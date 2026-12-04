"""Canonical JSON v1 and domain-separated, immutable identity records."""
from dataclasses import dataclass
import hashlib
import json
import math
import re


def _value(value):
    kind = type(value)
    if value is None or kind in (bool, str, int):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("Canonical numbers must be finite")
        return 0.0 if value == 0.0 else value
    if kind in (tuple, list):
        return [_value(item) for item in value]
    if kind is dict and all(type(key) is str for key in value):
        return {key: _value(item) for key, item in value.items()}
    raise ValueError("Unsupported canonical type or non-string key")


def canonical(value):
    return json.dumps(_value(value), ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def prefix(domain, version=1):
    if not re.fullmatch("[a-z][a-z0-9_-]*", domain) or type(version) is not int or version < 1:
        raise ValueError("Invalid fingerprint domain or version")
    return f"prometheus:{domain}:v{version}\0".encode("ascii")


@dataclass(frozen=True)
class Record:
    domain: str
    encoded: bytes
    digest: str

    @classmethod
    def make(cls, domain, payload, version=1):
        encoded = canonical({"canonical_version": 1, "schema_version": version, "payload": payload})
        return cls(domain, encoded, hashlib.sha256(prefix(domain, version) + encoded).hexdigest())

    def payload(self):
        return json.loads(self.encoded)["payload"]

    def validate(self, domain):
        rebuilt = Record.make(domain, self.payload())
        if self != rebuilt:
            raise ValueError(f"Conflicting or unsupported {domain} identity")


def deployment_identity(*, artifact_sha256, target, runtime, precision, input_shape,
                        batch_size, threads, protocol):
    if not re.fullmatch("[0-9a-f]{64}", artifact_sha256):
        raise ValueError("A deployment identity requires the artifact SHA-256")
    if (not all((target, runtime, precision, protocol, input_shape))
            or any(type(x) is not int or x < 1 for x in (*input_shape, batch_size, threads))):
        raise ValueError("Incomplete deployment measurement protocol")
    return Record.make("deployment", locals())
