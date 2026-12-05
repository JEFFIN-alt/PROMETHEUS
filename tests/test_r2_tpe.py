from dataclasses import replace
import json
import multiprocessing
import os
import signal
import sqlite3
import time

import pytest

optuna = pytest.importorskip("optuna")

from prometheus import search
from prometheus.memory.search_history import SearchHistory, SearchHold
from prometheus.search_tpe import OPTUNA_VERSION, TPESearch
from test_r2_search import PLAN, SPACE, Synthetic, inline


def sampler(space=SPACE, *, startup=2, draws=4):
    return TPESearch(space.candidates(), 17, direction="min", startup_trials=startup, max_draws=draws)


def success(value):
    return {"state": "COMPLETE", "score": value, "evidence": {}}


def records(root):
    with sqlite3.connect(root / "search.sqlite3") as db:
        return list(db.execute("SELECT token,candidate,sampler_trace FROM generation_intents ORDER BY position"))


def test_pinned_startup_and_adaptive_feedback(monkeypatch):
    assert optuna.__version__ == OPTUNA_VERSION == "5.1.0"
    s = sampler()
    guided = []
    original = optuna.samplers.TPESampler._sample

    def observe(self, study, trial, space):
        guided.append([r.value for r in study.trials if r.state == optuna.trial.TrialState.COMPLETE])
        return original(self, study, trial, space)

    monkeypatch.setattr(optuna.samplers.TPESampler, "_sample", observe)
    for token, outcomes in [("a", [success(99), {"state": "FAILED", "detail": "failed seed"}]),
                            ("b", [success(4), success(8)]), ("c", [success(2)]), ("d", [success(1)])]:
        key = s.ask_for(token)
        s.tell_for(token, key, outcomes)
        if token != "d":
            assert not guided
    assert guided and all(values == [6.0, 2.0] for values in guided)
    assert s.study.trials[0].state == optuna.trial.TrialState.FAIL and s.study.trials[0].value is None
    assert isinstance(s.study.pruner, optuna.pruners.NopPruner)


def test_conditional_invalid_duplicate_fallback_and_exhaustion():
    s = sampler(replace(SPACE, max_parameters=200), draws=2)
    s.study.enqueue_trial({"family": "linear"})
    key = s.ask_for("linear")
    assert s.proposal_trace[-1]["params"] == {"family": "linear"}
    s.tell_for("linear", key, [success(1)])
    s.study.enqueue_trial({"family": "small_cnn", "channels": "[4]", "hidden_features": 4})
    s.study.enqueue_trial({"family": "linear"})
    key = s.ask_for("cnn")
    invalid, duplicate, accepted = s.proposal_trace
    assert [entry["disposition"] for entry in s.proposal_trace] == ["invalid", "duplicate", "accepted"]
    assert invalid["candidate"] is None and duplicate["candidate"] in s.used
    assert accepted["method"] == "fallback" and accepted["params"] == s.params[key]
    for entry in (invalid, duplicate):
        trial = s.study.trials[entry["number"]]
        assert trial.state == optuna.trial.TrialState.FAIL and trial.value is None
    s.tell_for("cnn", key, [success(2)])
    while len(s.used) < len(s.params):
        token = str(len(s.used))
        s.tell_for(token, s.ask_for(token), [success(3)])
    assert s.ask_for("end") is None


def test_replay_checks_each_optuna_draw():
    first, replay = sampler(), sampler()
    for i in range(len(first.params)):
        token = str(i)
        key = first.ask_for(token)
        trace = first.proposal_trace
        outcomes = [success(10 - i)]
        first.tell_for(token, key, outcomes)
        replay.replay_ask(token, key, trace)
        replay.restore_for(token, key, outcomes)
    assert [(t.params, t.state, t.value) for t in replay.study.trials] == [
        (t.params, t.state, t.value) for t in first.study.trials]
    corrupt = sampler()
    with pytest.raises(SearchHold, match="replay"):
        corrupt.replay_ask("0", "wrong", trace)


def factory(plan):
    return search.select_strategy({"name": "tpe", "startup_trials": 1, "max_draws": 2}, plan)


def inline_callbacks(strategy, method, args, deadline):
    with search.controller_deadline(deadline):
        return strategy, getattr(strategy, method)(*args)


def test_supervised_association_and_verified_summary(tmp_path):
    from prometheus.config import ExperimentConfig
    from prometheus.search_trainer import TrainerObjective
    root = tmp_path / "supervised"
    plan = replace(PLAN, candidate_limit=1, trial_seconds=60, reserve_seconds=70)
    objective = TrainerObjective(ExperimentConfig(device="cpu", num_workers=0, cpu_threads=1,
        image_size=8, num_classes=2, synthetic_samples=16, batch_size=4, validation_fraction=0.25), 7)
    report = search.run_search(root, SPACE, plan, objective, strategy_factory=factory(plan))
    (token, key, encoded), = records(root)
    trace = json.loads(encoded)
    assert token and trace[-1]["candidate"] == key == report["incumbent"]
    assert trace[-1]["number"] == 0 and report["validation_mean"] is not None
    assert len(report["evaluations"]) == 2
    assert all(r["outcome"]["evidence"]["checkpoint"] for r in report["evaluations"])
    assert search.run_search(root, SPACE, plan, objective, strategy_factory=factory(plan), resume=True) == report
    with sqlite3.connect(root / "search.sqlite3") as db:
        db.execute("UPDATE generation_intents SET sampler_trace='[]'")
    with pytest.raises(SearchHold, match="damaged"):
        search.run_search(root, SPACE, plan, objective, strategy_factory=factory(plan), resume=True)


def test_restart_from_recorded_ask_after_guided_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "strategy_call", inline_callbacks)
    monkeypatch.setattr(search, "supervise", inline)
    root = tmp_path / "interrupted"
    plan = replace(PLAN, candidate_limit=4, direction="max")
    original = SearchHistory.issue

    def interrupt(self, *args):
        if len(self.generations()) == 3:
            raise KeyboardInterrupt
        return original(self, *args)

    with monkeypatch.context() as m:
        m.setattr(SearchHistory, "issue", interrupt)
        with pytest.raises(KeyboardInterrupt):
            search.run_search(root, SPACE, plan, Synthetic(), strategy_factory=factory(plan))
    saved = records(root)
    resumed = search.run_search(root, SPACE, plan, Synthetic(), strategy_factory=factory(plan), resume=True)
    other = tmp_path / "fresh"
    fresh = search.run_search(other, SPACE, plan, Synthetic(), strategy_factory=factory(plan))
    assert saved == records(root)[:3]
    assert [r[1:] for r in records(root)] == [r[1:] for r in records(other)]
    assert resumed["incumbent"] == fresh["incumbent"] and resumed["validation_mean"] == fresh["validation_mean"]
    assert len(resumed["evaluations"]) == 5


def test_reserve_prevents_tpe_ask(tmp_path, monkeypatch):
    plan = replace(PLAN, total_seconds=75, reserve_seconds=60)
    monkeypatch.setattr(search, "strategy_call", lambda *a: pytest.fail("unadmitted sampler work"))
    root = tmp_path / "budget"
    report = search.run_search(root, SPACE, plan, Synthetic(), strategy_factory=factory(plan))
    assert report["status"] == "SEARCH_BUDGET/NO_INCUMBENT" and records(root) == []


def test_replay_mismatch_blocks_first_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "strategy_call", inline_callbacks)
    root = tmp_path / "mismatch"
    with monkeypatch.context() as m:
        def interrupt(*args):
            raise KeyboardInterrupt
        m.setattr(SearchHistory, "issue", interrupt)
        with pytest.raises(KeyboardInterrupt):
            search.run_search(root, SPACE, PLAN, Synthetic(), strategy_factory=factory(PLAN))
    original = TPESearch.ask_for

    def drift(self, token):
        original(self, token)
        self.proposal_trace[-1]["number"] += 1
        return self.pending[1]

    monkeypatch.setattr(TPESearch, "ask_for", drift)
    with pytest.raises(SearchHold, match="replay"):
        search.run_search(root, SPACE, PLAN, Synthetic(), strategy_factory=factory(PLAN), resume=True)
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT state,issued FROM campaign").fetchone() == ("HOLD", 0)


def test_readback_failure_holds_before_tpe_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "strategy_call", inline_callbacks)
    monkeypatch.setattr(search, "supervise", inline)

    class Unverified(Synthetic):
        def verify(self, request, outcome):
            raise ValueError("unverified checkpoint")

    root = tmp_path / "unverified"
    with pytest.raises(ValueError, match="unverified"):
        search.run_search(root, SPACE, PLAN, Unverified(), strategy_factory=factory(PLAN))
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT state FROM campaign").fetchone() == ("HOLD",)
        assert db.execute("SELECT tell_started FROM generation_intents").fetchone() == (None,)
        outcome, = db.execute("SELECT outcome FROM proposals").fetchone()
        assert json.loads(outcome)["state"] == "HOLD" and "score" not in json.loads(outcome)


def interrupt_before_receipt(root):
    def stop(self, token, key, trace):
        assert trace[-1]["candidate"] == key
        (root / "drawn").touch()
        time.sleep(60)

    SearchHistory.finish_ask = stop
    plan = replace(PLAN, trial_seconds=60, reserve_seconds=70)
    search.run_search(root, SPACE, plan, Synthetic(), strategy_factory=factory(plan))


def test_controller_death_after_optuna_draw(tmp_path):
    root = tmp_path / "lost"
    process = multiprocessing.get_context("spawn").Process(target=interrupt_before_receipt, args=(root,))
    process.start()
    try:
        limit = time.monotonic() + 80
        while not (root / "drawn").exists() and process.is_alive() and time.monotonic() < limit:
            time.sleep(0.03)
        assert (root / "drawn").exists()
        os.kill(process.pid, signal.SIGKILL)
        process.join(5)
        assert process.exitcode == -signal.SIGKILL
        for _ in range(2):
            with pytest.raises(SearchHold, match="unresolved"), SearchHistory.open(root, resume=True):
                pytest.fail("ambiguous ask reopened")
        with sqlite3.connect(root / "search.sqlite3") as db:
            assert db.execute("SELECT state,issued FROM campaign").fetchone() == ("HOLD", 0)
            reviewed, trace = db.execute("SELECT elapsed_to_review,sampler_trace FROM generation_intents").fetchone()
            assert reviewed > 0 and trace is None
    finally:
        if process.is_alive():
            process.kill()
        process.join(5)
        process.close()
