"""Review 013 checks at the public publication and authoritative read boundaries."""
from dataclasses import replace
import sys

import pytest
import torch

from prometheus.engine import trainer
from prometheus.engine.model import SmallCNN
from prometheus.engine.publication import Checkpoints
from prometheus.engine.task import ImageClassification
from prometheus.memory.canonical import canonical
from prometheus.memory.publications import Publications, registered_selection
from test_memory_engine import small_config
from test_memory_identity import make_ids
from test_publication import repository, snapshot


def test_numeric_metric_authoritative_roundtrip(tmp_path, monkeypatch):
    values = [0, 17, 2**53-1, 2**53, 2**53+2, -(2**53+2), 2**100,
              0.1, -0.0, sys.float_info.max, float.fromhex("0x0.0000000000001p-1022")]
    original = ImageClassification.publication_metrics

    def with_metrics(self, namespace, train, val):
        rows = original(self, namespace, train, val)
        rows.extend(dict(partition="validation", metric=f"audit.{i}", version=1, value=value,
                         count=2**63-1, seconds=2**70, unit="units") for i,value in enumerate(values))
        return rows

    monkeypatch.setattr(ImageClassification, "publication_metrics", with_metrics)
    result = trainer.run_experiment(small_config(tmp_path))
    repo = repository(tmp_path)
    checkpoint = Checkpoints(repo).resolve(result["memory"]["run"], "latest")
    frozen = {m["metric"]: m for m in checkpoint["publication"]["metrics"]}
    with repo.connection() as con:
        rows = con.execute("SELECT metric,value,seconds,count FROM checkpoint_metrics WHERE metric LIKE 'audit.%'")
        stored = {name: (value, seconds, count) for name,value,seconds,count in rows}
    for i,value in enumerate(values):
        key = f"audit.{i}"
        assert canonical(frozen[key]["value"]) == canonical(value)
        assert stored[key] == (value, 2**70, 2**63-1)
    assert snapshot(repo)[:3] == ("COMPLETED", "COMPLETED", ["COMMITTED"])


@pytest.mark.parametrize(("field","bad"), [
    ("value", 2**53+1), ("value", -(2**53+1)), ("value", 10**400),
    ("value", True), ("value", float("inf")), ("value", float("nan")),
    ("seconds", 2**53+1), ("seconds", -1), ("count", 2**63), ("version", 2**63),
])
def test_unrepresentable_metric_rejected_before_intent(tmp_path, field, bad):
    repo = repository(tmp_path)
    task = {"id":"forecast", "version":1, "selection":["error","min","keep_first_tie"]}
    ids = make_ids(task=task)
    owner = repo.claim(repo.register(ids), ids, "experiments/worker")
    metric = dict(partition="validation",metric="forecast.error",version=1,value=3,count=1,
                  seconds=None,unit="days")
    metric[field] = bad
    with pytest.raises(ValueError):
        Publications(repo).prepare(owner,epoch=1,step=1,revision=0,parent=None,best=None,metrics=[metric],
                                   selection=registered_selection(task),final=True,state_hash="a"*64)
    assert snapshot(repo) == ("RUNNING","RUNNING",[],(0,0,None,None),0)


def test_final_commit_verifies_inserted_metrics_before_visibility(tmp_path, monkeypatch):
    original = Checkpoints.publish
    def drop_one(self, *args, **kwargs):
        with self.records.db.transaction() as con:
            con.execute("""CREATE TRIGGER omit_metric BEFORE INSERT ON checkpoint_metrics
                WHEN NEW.partition='training' AND NEW.metric='image_classification.samples'
                BEGIN SELECT RAISE(IGNORE); END""")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Checkpoints, "publish", drop_one)
    with pytest.raises(ValueError, match="metrics disagree"):
        trainer.run_experiment(small_config(tmp_path))
    assert snapshot(repository(tmp_path)) == ("FAILED","FAILED",["PREPARING"],(0,0,None,None),0)


@pytest.mark.parametrize("damage", [
    "absent_state","malformed_state","unknown_parameter","bool_parameter","missing_moment",
    "bad_shape","bad_dtype","bad_step","duplicate_id","wrong_name_order","missing_option",
    "wrong_option","absent_groups",
])
def test_incomplete_optimizer_never_becomes_authoritative(tmp_path, monkeypatch, damage):
    capture = trainer.capture_state
    def damaged(*args):
        payload = capture(*args)
        optimizer = payload["optimizer"]
        group = optimizer["param_groups"][0]
        states = optimizer["state"]
        entry = states[0]
        if damage == "absent_state":
            del optimizer["state"]
        elif damage == "malformed_state":
            optimizer["state"] = []
        elif damage == "unknown_parameter":
            states[10**6] = states.pop(0)
        elif damage == "bool_parameter":
            value = states.pop(0)
            states[False] = value
        elif damage == "missing_moment":
            del entry["exp_avg_sq"]
        elif damage == "bad_shape":
            entry["exp_avg"] = torch.zeros(0)
        elif damage == "bad_dtype":
            entry["exp_avg"] = entry["exp_avg"].double()
        elif damage == "bad_step":
            entry["step"] = torch.tensor(1.5)
        elif damage == "duplicate_id":
            group["params"][1] = group["params"][0]
        elif damage == "wrong_name_order":
            payload["optimizer_spec"]["groups"][0].reverse()
        elif damage == "missing_option":
            del group["betas"]
        elif damage == "wrong_option":
            group["lr"] *= 2
        else:
            del optimizer["param_groups"]
        return payload

    monkeypatch.setattr(trainer, "capture_state", damaged)
    with pytest.raises(ValueError, match="(?i)optimizer|AdamW"):
        trainer.run_experiment(small_config(tmp_path))
    assert snapshot(repository(tmp_path)) == ("FAILED","FAILED",["PREPARING"],(0,0,None,None),0)


@pytest.mark.parametrize("empty", [True, False])
def test_supported_optimizer_reconstructs_and_steps(tmp_path, monkeypatch, empty):
    if empty:
        # No gradient reached the optimizer; PyTorch has not allocated any per-parameter moments.
        def phase(model, loader, optimizer, device, deadline, monitor, task):
            return {"loss":1.0, "accuracy":0.5, "samples":len(loader.dataset)}
        monkeypatch.setattr(trainer, "_phase", phase)
    cfg = small_config(tmp_path)
    result = trainer.run_experiment(cfg)
    ck = Checkpoints(repository(tmp_path)).resolve(result["memory"]["run"], "best")
    model = SmallCNN(cfg)
    model.load_state_dict(ck["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.load_state_dict(ck["optimizer"])
    assert bool(optimizer.state) == (not empty)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    previous = [v["step"].item() for v in optimizer.state.values()] if not empty else [0]*len(list(model.parameters()))
    optimizer.step()
    assert [v["step"].item() for v in optimizer.state.values()] == [v+1 for v in previous]


@pytest.mark.parametrize("epoch", [1, 2])
@pytest.mark.parametrize(("field","wrong"), [
    ("metric","image_classification.accuracy"), ("direction","max"), ("tie","last"),
    ("partition","training"), ("metric_version",2), ("version",True),
])
def test_registered_selection_is_required_at_each_epoch(tmp_path, monkeypatch, epoch, field, wrong):
    publish = Checkpoints.publish
    def altered(self, owner, request, state, verify_final=None):
        if request["epoch"] == epoch:
            request = {**request, "selection":{**request["selection"], field:wrong}}
        return publish(self,owner,request,state,verify_final)
    monkeypatch.setattr(Checkpoints,"publish",altered)
    with pytest.raises(ValueError, match="(?i)selection"):
        trainer.run_experiment(replace(small_config(tmp_path),epochs=2))
    repo = repository(tmp_path)
    run,attempt,rows,progress,count = snapshot(repo)
    assert run == attempt == "FAILED"
    assert rows == ["COMMITTED"]*(epoch-1) and progress[:2] == (epoch-1,epoch-1)
    assert count == 6*(epoch-1)
    if epoch == 2:
        assert Checkpoints(repo).open(progress[2])["publication"]["selection"]["direction"] == "min"


def test_readback_rejects_historical_selection_mismatch(tmp_path, monkeypatch):
    from prometheus.memory import publications

    # Simulate the old writer in a disposable database. Leave the resulting receipt and files intact.
    publish = Checkpoints.publish
    def old_publish(self, owner, request, state, verify_final=None):
        changed = {**request, "selection": {**request["selection"], "direction": "max"}}
        return publish(self, owner, changed, state, verify_final)
    with monkeypatch.context() as legacy:
        legacy.setattr(Checkpoints, "publish", old_publish)
        legacy.setattr(publications, "check_selection", lambda *_: None)
        result = trainer.run_experiment(small_config(tmp_path))
    repo = repository(tmp_path)
    with pytest.raises(ValueError, match="registered experiment"):
        Checkpoints(repo).resolve(result["memory"]["run"], "latest")
    assert snapshot(repo)[:3] == ("COMPLETED","COMPLETED",["COMMITTED"])
