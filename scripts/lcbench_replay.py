"""Replay the development pilot with its frozen tariffs. No held-out CLI option."""
import hashlib
import json
import math
from pathlib import Path
import resource
import sys

from prometheus import lcbench_grid as grid
from prometheus import lcbench_transfer as lt
from prometheus.lcbench_scoring import TARIFF_RECEIPT_SHA256, score, verify_ledger


PILOT_HASH = "e71abe0eae32a9b7c2257cd7dd668b9c41df285e6a71cde37832972206421e95"


def _resolve_checkout(checkout=None):
    return Path(checkout) if checkout is not None else lt.ROOT


def _locate_receipt_file(checkout, name):
    for folder in ("evidence/lcbench-dev-069", "experiments/lcbench-dev-069"):
        candidate = checkout / folder / name
        if candidate.exists() or candidate.is_symlink():
            return candidate
    raise FileNotFoundError(f"Missing frozen receipt: {name}")


def _read_verified_json(path, expected_sha256, label):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"{label} differs")
    return json.loads(raw)


def load_receipt(checkout=None):
    """Locate and validate the frozen tariff receipt without private experiment state."""
    path = _locate_receipt_file(_resolve_checkout(checkout), "tariffs.json")
    return _read_verified_json(path, TARIFF_RECEIPT_SHA256, "Frozen tariff receipt")


def load_pilot(checkout=None):
    """Locate and validate the frozen original pilot summary without private experiment state."""
    path = _locate_receipt_file(_resolve_checkout(checkout), "pilot.json")
    return _read_verified_json(path, PILOT_HASH, "Original pilot")


def run(mode, *, root=None, archive=None, progress=None, checkout=None):
    keys = grid.schedule(mode)
    if mode not in ("development", "confirmatory"):
        raise ValueError("Unknown replay mode")
    base = _resolve_checkout(checkout)
    receipt = load_receipt(base)
    grid.identity(mode, receipt, keys)
    archive = archive or base / "datasets/lcbench/data_2k_lw.zip"
    tables = None
    prior_hashes = {}
    original = {}
    private_dir = base / "experiments/lcbench-dev-069"
    if mode == "development":
        rows = load_pilot(base)["costs"]
        original = {(row["task"], 6900, row["policy"]): row for row in rows}
        if len(rows) != len(keys) or set(original) != set(keys):
            raise ValueError("Incomplete original pilot")
        tables = lt.development_tables(archive)

    def evaluate(key, record):
        nonlocal tables
        task, seed, policy = key
        if tables is None or task not in tables:
            tables = lt.development_tables(archive, target=task)
        sources = {s: tables[s] for s in lt.SPEC["development"] if s != task}
        source_names = tuple(sources)
        if source_names not in prior_hashes:
            prior_hashes[source_names] = lt.digest(lt.prior(list(sources.values())))
        args = task, seed, policy, tables[task], sources, receipt["seconds"]
        trace = lt.replay(*args, record=record)
        if mode == "development":
            if (lt.digest(trace) != lt.digest(lt.replay(*args))
                    or trace["budget"] != original[key]["budget"]
                    or trace["training"] != original[key]["training"]
                    or trace["decisions"] != original[key]["decisions"]):
                raise ValueError("Development comparison failed")
            private_trace = private_dir / f"{task}-{policy}.json"
            if private_trace.is_symlink():
                raise ValueError("Private pilot trace must be a regular file")
            if private_trace.is_file():
                old = json.loads(private_trace.read_bytes())
                old_hash = original[key]["trace_sha256"]
                if (old["sha256"] != old_hash or lt.digest(old["trace"]) != old_hash
                        or verify_ledger(trace, receipt["seconds"]) !=
                           verify_ledger(old["trace"], receipt["seconds"])
                        or trace["budget"] != old["trace"]["budget"]
                        or trace["training"] != old["trace"]["training"]
                        or trace["decisions"] != old["trace"]["decisions"]
                        or len(trace["events"]) != len(old["trace"]["events"])):
                    raise ValueError("Development comparison failed")
            else:
                verify_ledger(trace, receipt["seconds"])
            score(trace, lt.digest(trace), [v[1][50] for v in tables[task].values()])
        return dict(trace, prior=prior_hashes[source_names])

    root = root or base / "experiments" / f"lcbench-{mode}-071b"
    grid.execute(root, mode, receipt, evaluate,
                 progress or (lambda count, total: print(f"Completed {count}/{total}", flush=True)))


def score_confirmatory(*, root=None, archive=None, checkout=None):
    """Score a durably sealed confirmatory grid without loading endpoints before sealing."""
    if not lt.CONFIRMATORY_RELEASED:
        raise PermissionError("Held-out access disabled")
    base = _resolve_checkout(checkout)
    receipt = load_receipt(base)
    archive = archive or base / "datasets/lcbench/data_2k_lw.zip"
    root = root or base / "experiments/lcbench-confirmatory-071b"

    def load_endpoints(task):
        table = lt.development_tables(archive, target=task)[task]
        return {
            key: (scores[50] if math.isfinite(scores[50]) else None)
            for key, (_, scores) in table.items()
        }

    return grid.score_completed(root, receipt, load_endpoints)


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))
    try:
        run("development")
    except Exception:
        sys.exit("Operational failure; preserve the private journal for review.")
