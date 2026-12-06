import sqlite3

import pytest

from prometheus import b0, search_cuda, search_trainer
from prometheus.engine.task import TASKS


def fixture_rows():
    keys = sorted(b0.SPACE.candidates())
    return keys, [dict(job=job, accuracy=keys.index(job[1])/10, loss=9,
                       elapsed_ns=2 if job[0]=="validation" else 1)
                  for job in b0.schedule(keys)]


def test_accuracy_panel_and_cost_gates():
    keys, rows = fixture_rows()
    assert len(keys) == 9
    assert TASKS["classification_accuracy"].selection_direction == "max"
    assert TASKS["image_classification"].selection_direction == "min"
    assert b0.decision(rows[:18], keys)["decision"] == "CONTINUE"
    result = b0.decision(rows, keys)
    assert result["decision"] == "ACCEPT" and len(result["comparisons"]) == 4
    for row in rows:
        row["elapsed_ns"] = 1
    assert b0.decision(rows, keys)["decision"] == "REJECT"
    for row in rows:
        row["accuracy"] = 1
    comparison = b0.decision(rows[:18], keys)
    assert comparison["decision"] == "REJECT"
    assert comparison["comparisons"]["71/71"]["top_two"][0] == keys[:2]
    with pytest.raises(ValueError):
        b0.decision(rows[:-1], keys)


def test_reference_reservation():
    keys, _ = fixture_rows()
    jobs = b0.schedule(keys)
    for index in range(36):
        deadline, ceiling = b0.bounds(jobs, index, 1)
        remaining = sum(j[0]=="validation" for j in jobs[index+1:])
        assert deadline + remaining*180*10**9 < 1 + 5400*10**9
        assert ceiling + remaining*(80 << 20) < 4 << 30


def test_clean_interruption_keeps_origin_and_early_rejection(tmp_path, monkeypatch):
    monkeypatch.setattr(search_cuda, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(search_cuda, "configure", lambda uuid: None)
    objective = search_trainer.KaggleTrainerObjective
    monkeypatch.setattr(objective, "contract", lambda *args: {"seeds": {}})
    monkeypatch.setattr(objective, "verify", lambda *args: None)
    calls = []
    def evaluate(self, request, deadline):
        calls.append(request["evaluation"])
        return dict(state="COMPLETE", score=0.5, evidence=dict(loss=1., checkpoint=request["evaluation"]))
    monkeypatch.setattr(objective, "supervise", evaluate)
    def interrupt(*args, **kwargs):
        if len(calls) == 1:
            raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(b0, "admit_storage", interrupt)
        with pytest.raises(KeyboardInterrupt):
            b0.run("fixture")
    path = tmp_path/"experiment-b0"/"search.sqlite3"
    with sqlite3.connect(path) as db:
        start, = db.execute("SELECT start FROM campaign").fetchone()
    monkeypatch.setattr(b0, "admit_storage", lambda *args, **kwargs: None)
    result = b0.run("fixture", True)
    assert result["decision"] == "REJECT" and result["campaign_start_ns"] == start
    assert len(set(calls)) == len(calls) == 18
    assert b0.run("fixture", True) == result and len(calls) == 18


def test_protected_deadline_failure_persists_hold(tmp_path, monkeypatch):
    from prometheus import search
    from prometheus.memory import search_history
    from prometheus.memory.search_history import SearchHold
    now = [100 * 10**9]
    for mod in (b0, search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])
    monkeypatch.setattr(search_cuda, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(search_cuda, "configure", lambda uuid: None)
    objective = search_trainer.KaggleTrainerObjective
    monkeypatch.setattr(objective, "contract", lambda *args: {"seeds": {}})
    monkeypatch.setattr(objective, "verify", lambda *args: None)
    monkeypatch.setattr(objective, "supervise",
                        lambda self, req, dl: dict(state="COMPLETE", score=0.5,
                                                   evidence=dict(loss=1., checkpoint=req["evaluation"])))
    monkeypatch.setattr(b0, "admit_storage", lambda *args, **kwargs: None)
    with monkeypatch.context() as m:
        m.setattr(b0, "admit_storage", lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            b0.run("fixture")
    now[0] += 3000 * 10**9
    with pytest.raises(SearchHold, match="protected reference deadline"):
        b0.run("fixture", True)
    with sqlite3.connect(tmp_path / "experiment-b0" / "search.sqlite3") as db:
        assert db.execute("SELECT state FROM campaign").fetchone() == ("HOLD",)
    with pytest.raises(SearchHold):
        b0.run("fixture", True)
