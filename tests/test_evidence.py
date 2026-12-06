import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from scripts.reproduce_evidence import EVIDENCE, reproduce, reproduce_b1

SENSITIVE_KEYS = {"boot", "boot_id", "pid_ns", "mount_ns", "cgroup", "campaign_id", "token", "proposal_token", "uuid"}
SENSITIVE_RE = re.compile(r"(/home/|/kaggle/|/mnt/|GPU-[0-9a-fA-F]{8}-)", re.I)


def walk(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert key not in SENSITIVE_KEYS
            walk(value)
    elif isinstance(obj, list):
        for item in obj:
            walk(item)
    elif isinstance(obj, str):
        assert not SENSITIVE_RE.search(obj), obj


def test_public_evidence_sanitized_and_reproducible():
    for path in sorted(EVIDENCE.glob("*.json")):
        walk(json.loads(path.read_bytes()))
    summary = reproduce(EVIDENCE)
    assert summary["experiment_a_replication"]["accepted_proxy"] == ["quarter", 1]
    assert summary["experiment_a_replication"]["completed"] == 51
    assert summary["experiment_b0"]["decision"] == "ACCEPT"
    assert summary["experiment_b0"]["evaluations"] == 36
    assert summary["experiment_b0"]["best_cnn_mean_accuracy"] == pytest.approx(0.891333, abs=1e-5)
    b1 = summary["experiment_b1"]
    assert b1["evaluations"] == 72 and b1["complete_blocks"] == 3 and b1["failures"] == 0
    assert b1["official_test_used"] is False
    assert b1["cumulative_arm_minutes"] == pytest.approx(19.4372, abs=1e-4)
    assert b1["mean_confirmation_accuracy"] == {
        "random": pytest.approx(0.852944, abs=1e-6),
        "tpe": pytest.approx(0.880889, abs=1e-6),
        "evolution": pytest.approx(0.863778, abs=1e-6),
    }
    assert b1["tpe_proposals"] == {"startup": 6, "adaptive": 1, "fallback": 8}
    assert b1["evolution_proposals"] == {"initialization": 6, "mutation": 9, "fallback": 0}


def test_reproduce_cli_runs_offline_and_detects_tampering(tmp_path):
    output = subprocess.check_output([sys.executable, "-B", "-m", "scripts.reproduce_evidence"], text=True)
    parsed = json.loads(output)
    assert parsed["experiment_b1"]["evaluations"] == 72

    copy_dir = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copy_dir)
    target = copy_dir / "experiment_b1.json"
    doc = json.loads(target.read_bytes())
    doc["arms"][0]["evaluations"][0]["score"] = 0.0
    target.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="checksum mismatch"):
        reproduce(copy_dir)


def test_missing_checksum_entry_is_rejected(tmp_path):
    manifest = json.loads((EVIDENCE / "checksums.json").read_bytes())
    del manifest["files"]["experiment_b1.json"]
    (tmp_path / "checksums.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum coverage"):
        reproduce(tmp_path)


def test_wrong_confirmation_candidate_is_rejected():
    doc = json.loads((EVIDENCE / "experiment_b1.json").read_bytes())
    arm = doc["arms"][0]
    row = next(e for e in arm["evaluations"] if e["seed"] == arm["seeds"][2])
    row["candidate"] = next(k for k in arm["selection_scores"] if k != arm["winner"])
    with pytest.raises(ValueError, match="Confirmation accuracy mismatch"):
        reproduce_b1(doc)
