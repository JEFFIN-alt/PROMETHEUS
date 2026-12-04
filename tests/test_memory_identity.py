from dataclasses import replace
import shutil
import subprocess

import pytest

from prometheus.config import ExperimentConfig
from prometheus.engine.data import SyntheticAdapter, build_loaders
from prometheus.memory.canonical import Record, canonical, deployment_identity
from prometheus.memory.dataset import dataset_record, split_record
from prometheus.memory.identity import identities
from prometheus.memory.source import source_record


def test_canonical_golden():
    payload = {"z": chr(955), "a": (True, None, -0.0, 7, 1.25)}
    record = Record.make("experiment", payload)
    expected = '{"canonical_version":1,"payload":{"a":[true,null,0.0,7,1.25],"z":"' + chr(955) + '"},"schema_version":1}'
    assert record.encoded == expected.encode("utf8")
    assert record.digest == "a65ac1e405af8a3f4a89758cb45321d730047dcba86898d02a6d234843788895"
    assert record == Record.make("experiment", dict(reversed(payload.items())))
    assert record.digest != Record.make("execution", payload).digest
    assert record.digest != Record.make("experiment", payload, version=2).digest
    assert canonical(True) != canonical(1) != canonical(1.0)
    assert canonical("e" + chr(769)) != canonical(chr(233))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), {1: "key"},
                                   {"nested": [set()]}, b"bytes", object()])
def test_invalid_canonical_values(value):
    with pytest.raises(ValueError):
        canonical(value)


def test_sample_manifest_and_split(tmp_path):
    cfg = ExperimentConfig(synthetic_samples=10)
    source = SyntheticAdapter().load(cfg)
    directory = tmp_path / "manifests"
    original = dataset_record(source, directory)
    target = directory / (original.payload()["sample_manifest"] + ".jsonl")
    import json
    rows = [json.loads(line) for line in target.read_bytes().splitlines()]
    assert [row["id"] for row in rows] == list(source.sample_ids)
    assert [row["target"] for row in rows] == source.raw_tensors[1].tolist()
    assert original == dataset_record(source, tmp_path / "relocated")
    source.raw_tensors[0][0, 0, 0, 0] += 1
    assert original != dataset_record(source)
    source = SyntheticAdapter().load(cfg)
    source.raw_tensors[1][0] = (source.raw_tensors[1][0] + 1) % cfg.num_classes
    assert original != dataset_record(source)
    source = SyntheticAdapter().load(cfg)
    assert original != dataset_record(replace(source, partition_roles=("held_out",) + source.partition_roles[1:]))
    assert original != dataset_record(replace(source, sample_ids=tuple(reversed(source.sample_ids))))
    assert original != dataset_record(replace(source, metadata=replace(source.metadata,
                                     preprocessing={"id": "new_transform"})))
    split = build_loaders(cfg).split
    record = split_record(original, split, cfg.validation_fraction)
    assignments = {k: list(v) for k, v in split["sample_ids"].items()}
    a, b = assignments.values()
    a[0], b[0] = b[0], a[0]
    assert split_record(original, dict(split, sample_ids=assignments), cfg.validation_fraction) != record
    target.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="conflicts"):
        dataset_record(source, directory)


def test_manifest_does_not_read_augmented_items():
    cfg = ExperimentConfig(synthetic_samples=10)
    source = SyntheticAdapter().load(cfg)
    class RandomTransform:
        def __getitem__(self, index):
            raise AssertionError("Transform output must never be hashed")
    assert dataset_record(replace(source, dataset=RandomTransform())) == dataset_record(source)


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True).stdout


def test_source_evidence(tmp_path):
    root = tmp_path / "repo"
    pkg = root / "prometheus"
    pkg.mkdir(parents=True)
    git(root, "init", "-q")
    code = pkg / "model.py"
    code.write_text("version=1\n")
    (root / "pyproject.toml").write_text("[project]\n")
    (root / ".gitignore").write_text("experiments/\n.venv/\n")
    assert source_record(root).payload()["commit"] is None
    git(root, "add", "prometheus/model.py", ".gitignore", "pyproject.toml")
    git(root, "-c", "user.name=test", "-c", "user.email=test@invalid", "commit", "-qm", "fixture")
    clean = source_record(root).payload()
    assert clean["commit"] and clean["changes"] == {}
    shutil.copytree(root, tmp_path / "relocated")
    assert source_record(tmp_path / "relocated").payload() == clean
    for folder in ("experiments", ".venv"):
        (root / folder).mkdir()
        (root / folder / "ignored.py").write_text("pass")
    (pkg / "credentials.py").write_text("placeholder")
    assert source_record(root).payload() == clean
    config_dir = root / "configs"
    config_dir.mkdir()
    template = config_dir / "example.json"
    template.write_text('{"output_dir":"experiments/moved"}')
    config_evidence = source_record(root).payload()
    assert "configs/example.json" in config_evidence["changes"]
    assert config_evidence["effective"] == clean["effective"]
    code.write_text("version=2\n")
    working = source_record(root).payload()
    assert working["effective"] != clean["effective"]
    git(root, "add", "prometheus/model.py")
    staged = source_record(root).payload()
    assert staged["effective"] == working["effective"]
    key = "prometheus/model.py"
    assert staged["changes"][key]["index"] != working["changes"][key]["index"]
    code.write_text("version=1\n")
    dual = source_record(root).payload()
    assert dual["effective"] == clean["effective"] and dual["changes"][key]["index"] == staged["changes"][key]["index"]
    code.unlink()
    assert key not in source_record(root).payload()["files"]
    (pkg / "new.py").write_text("pass")
    assert source_record(root).payload()["changes"]["prometheus/new.py"]["index"] is None
    prior = source_record(root).payload()["effective"]
    (root / "pyproject.toml").write_text("[build-system]\n")
    assert source_record(root).payload()["effective"] != prior
    (root / ".gitignore").write_text("prometheus/new.py\n")
    with pytest.raises(ValueError, match="Ignored relevant"):
        source_record(root)


def make_ids(cfg=None, *, data=None, split=None, source=None, runtime=None, model=None, task=None,
             optimizer=None):
    cfg = cfg or ExperimentConfig()
    data = data or Record.make("dataset", {"manifest": "one"})
    split = split or Record.make("split", {"dataset": data.digest, "members": [["a"], ["b"]]})
    source = source or Record.make("source", {"commit": None, "effective": "v1"})
    execution = Record.make("execution", {"compatibility": runtime or {
        "versions": {"torch": "a"}, "numeric": {"precision": "float32"}, "device": "cpu"}})
    return identities(cfg, data, split, source, execution, components={}, model=model or {"family": "cnn"},
                      task=task or {"id": "classification"}, optimizer=optimizer or {"lr": float(cfg.learning_rate)})


@pytest.mark.parametrize("field", ["dataset","split","seed","model","task","optimizer","epochs","batch_size",
                                   "max_seconds","source","dependencies","precision"])
def test_scientific_changes(field):
    first = make_ids()
    cfg = ExperimentConfig()
    changes = {}
    if field in {"seed","epochs","batch_size","max_seconds"}:
        cfg = replace(cfg, **{field: getattr(cfg, field) + 1})
    elif field == "dataset":
        changes["data"] = Record.make("dataset", {"manifest": "two"})
    elif field == "split":
        changes["split"] = Record.make("split", {"dataset": first.dataset.digest, "members": [["b"], ["a"]]})
    elif field == "source":
        changes[field] = Record.make("source", {"commit": None, "effective": "different"})
    elif field in {"dependencies","precision"}:
        runtime = first.execution.payload()["compatibility"]
        runtime["versions" if field == "dependencies" else "numeric"] = {"changed": True}
        changes["runtime"] = runtime
    else:
        changes[field] = {"changed": True}
    assert make_ids(cfg, **changes).experiment != first.experiment


def test_augmented_input_includes_loader_worker_policy():
    data = Record.make("dataset", {"metadata": {"preprocessing": {"augmentation": "random_flip"}}})
    cfg = ExperimentConfig()
    assert make_ids(cfg, data=data).experiment != make_ids(replace(cfg, num_workers=1), data=data).experiment


def test_defaults_locations_and_runtime():
    default = make_ids()
    explicit = make_ids(ExperimentConfig.from_dict(ExperimentConfig().as_dict()))
    assert explicit == default
    assert make_ids(replace(ExperimentConfig(), output_dir="experiments/other", data_dir="data-copy",
                            download=True, max_seconds=300)).experiment == default.experiment
    runtime = default.execution.payload()["compatibility"]
    runtime["device"] = "cuda:0"
    different = make_ids(runtime=runtime)
    assert different.experiment == default.experiment
    assert different.execution != default.execution and different.resume != default.resume


@pytest.mark.parametrize("key,value", [("target","gpu"),("runtime","another"),("precision","float16"),
        ("input_shape",[3,32,32]),("batch_size",2),("threads",2),("protocol","warm"),
        ("artifact_sha256","f"*64)])
def test_deployment_identity(key, value):
    params = dict(target="cpu", runtime="torch", precision="float32", input_shape=[1,28,28],
                  batch_size=1, threads=1, protocol="cold", artifact_sha256="0"*64)
    assert deployment_identity(**params) != deployment_identity(**{**params, key: value})
