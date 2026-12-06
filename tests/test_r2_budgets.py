from dataclasses import replace
import errno
import json
import resource
import sqlite3
from types import SimpleNamespace

import pytest

from prometheus import search, search_cuda as cuda, storage_budget
from prometheus.memory import search_history
from prometheus.memory.search_history import SearchHistory, SearchHold
from test_r2_search import PLAN, SPACE, Synthetic, inline


def bounded_plan(**overrides):
    defaults = dict(total_seconds=100, reserve_seconds=40, trial_seconds=15,
                    validation_epochs=4, validation_trial_seconds=20,
                    validation_seeds=(9, 10), storage_limit_bytes=3 << 30)
    defaults.update(overrides)
    return replace(PLAN, **defaults)


def inline_strategy(strategy, method, args, deadline):
    with search.controller_deadline(deadline):
        return strategy, getattr(strategy, method)(*args)


def test_separate_phase_budgets_and_reserve_isolation(tmp_path, monkeypatch):
    now = [100 * 10**9]
    for mod in (search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])
    plan = bounded_plan(candidate_limit=1)
    root = tmp_path / "phase-iso"

    def run_eval(objective, request, deadline):
        cuda.check_dispatch(request, root)
        with sqlite3.connect(root / "search.sqlite3") as db:
            db.row_factory = sqlite3.Row
            campaign = db.execute("SELECT * FROM campaign WHERE id=1").fetchone()
            frozen = json.loads(campaign["spec"])
        if request["phase"] == "search":
            now[0] += 10 * 10**9
            # Search dispatch cannot cross into the validation reserve.
            with pytest.raises(SearchHold, match="phase budget"):
                SearchHistory.check_phase(campaign, frozen, "search", now[0] + 60 * 10**9)
            with pytest.raises(SearchHold, match="active budget phase"):
                SearchHistory.check_phase(campaign, frozen, "validation", now[0] + 5 * 10**9)
        else:
            now[0] += 5 * 10**9
            with pytest.raises(SearchHold, match="phase budget"):
                SearchHistory.check_phase(campaign, frozen, "validation", now[0] + 50 * 10**9)
            with pytest.raises(SearchHold, match="active budget phase"):
                SearchHistory.check_phase(campaign, frozen, "search", now[0] + 5 * 10**9)
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", run_eval)
    report = search.run_search(root, SPACE, plan, Synthetic())
    assert report["status"] == "CANDIDATE_LIMIT"
    assert report["phase_elapsed_ns"] == {"search": 10 * 10**9, "validation": 10 * 10**9}
    assert report["phase_remaining_ns"] == {"search": 50 * 10**9, "validation": 30 * 10**9}
    # Unused search time (50s) does not carry over into validation's remaining budget.
    assert report["remaining_ns"] == 80 * 10**9
    assert search.run_search(root, SPACE, plan, Synthetic(), resume=True) == report


def test_validation_restart_prevents_reset_and_enforces_reserve_ceiling(tmp_path, monkeypatch):
    now = [100 * 10**9]
    for mod in (search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])
    monkeypatch.setattr(search, "supervise", inline)
    plan = bounded_plan(candidate_limit=1)
    original_issue = SearchHistory.issue

    def interrupt_second_val(self, evaluation, phase, candidate, seed, deadline):
        if phase == "validation" and seed == 10:
            raise KeyboardInterrupt
        return original_issue(self, evaluation, phase, candidate, seed, deadline)

    root = tmp_path / "val-resume"
    with monkeypatch.context() as m:
        m.setattr(SearchHistory, "issue", interrupt_second_val)
        with pytest.raises(KeyboardInterrupt):
            search.run_search(root, SPACE, plan, Synthetic())

    with sqlite3.connect(root / "search.sqlite3") as db:
        switched, = db.execute("SELECT validation_start FROM campaign").fetchone()
    assert switched == 100 * 10**9

    # 20s downtime in validation stays within the 40s reserve and is charged conservatively.
    now[0] += 20 * 10**9
    report = search.run_search(root, SPACE, plan, Synthetic(), resume=True)
    assert report["phase_elapsed_ns"] == {"search": 0, "validation": 20 * 10**9}
    assert report["phase_remaining_ns"] == {"search": 60 * 10**9, "validation": 20 * 10**9}
    assert [row["seed"] for row in report["evaluations"]] == [3, 9, 10]
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT validation_start FROM campaign").fetchone() == (switched,)

    # Terminal readback never resets or adds duplicate charges even after clock advances.
    now[0] += 500 * 10**9
    assert search.run_search(root, SPACE, plan, Synthetic(), resume=True) == report


def test_validation_downtime_exceeding_reserve_holds(tmp_path, monkeypatch):
    now = [100 * 10**9]
    for mod in (search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])
    monkeypatch.setattr(search, "supervise", inline)
    plan = bounded_plan(candidate_limit=1)
    original_issue = SearchHistory.issue

    def interrupt_second_val(self, evaluation, phase, candidate, seed, deadline):
        if phase == "validation" and seed == 10:
            raise KeyboardInterrupt
        return original_issue(self, evaluation, phase, candidate, seed, deadline)

    root = tmp_path / "val-expired"
    with monkeypatch.context() as m:
        m.setattr(SearchHistory, "issue", interrupt_second_val)
        with pytest.raises(KeyboardInterrupt):
            search.run_search(root, SPACE, plan, Synthetic())

    # 45s > 40s validation reserve, even though total_seconds=100 has 55s left.
    now[0] += 45 * 10**9
    with pytest.raises(TimeoutError):
        search.run_search(root, SPACE, plan, Synthetic(), resume=True)
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT state FROM campaign").fetchone() == ("HOLD",)


@pytest.mark.parametrize("strategy", ["random", "tpe", "evolution"])
def test_all_strategies_protect_validation_reserve_and_reject_tampering(tmp_path, monkeypatch, strategy):
    if strategy == "tpe":
        pytest.importorskip("optuna")
    now = [100 * 10**9]
    for mod in (search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])
    monkeypatch.setattr(search, "strategy_call", inline_strategy)

    def timed_eval(objective, request, deadline):
        now[0] += (20 if request["phase"] == "search" else 5) * 10**9
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", timed_eval)
    plan = bounded_plan(total_seconds=90, reserve_seconds=40, trial_seconds=25,
                        validation_trial_seconds=20, validation_seeds=(9,))
    spec = {"name": strategy, **({"startup_trials": 1, "max_draws": 2} if strategy == "tpe" else {})}
    factory = search.select_strategy(spec, plan)
    root = tmp_path / strategy
    report = search.run_search(root, SPACE, plan, Synthetic(), strategy_factory=factory)
    assert report["status"] == "SEARCH_BUDGET"
    assert report["phase_elapsed_ns"]["search"] <= 50 * 10**9
    assert report["validation_mean"] is not None

    with pytest.raises(SearchHold, match="frozen"):
        search.run_search(root, SPACE, replace(plan, reserve_seconds=30), Synthetic(),
                          strategy_factory=factory, resume=True)
    with pytest.raises(SearchHold, match="frozen"):
        search.run_search(root, SPACE, replace(plan, storage_limit_bytes=None), Synthetic(),
                          strategy_factory=factory, resume=True)

    with sqlite3.connect(root / "search.sqlite3") as db:
        db.execute("UPDATE campaign SET validation_start=validation_start+1")
    with pytest.raises(SearchHold, match="phase budget receipt"):
        search.run_search(root, SPACE, plan, Synthetic(), strategy_factory=factory, resume=True)


def test_storage_limit_protects_validation_and_bounds_files(tmp_path, monkeypatch):
    # Insufficient storage for baseline + validation reserve fails at setup.
    too_small = bounded_plan(storage_limit_bytes=storage_budget.JOB_BYTES)
    with pytest.raises(SearchHold, match="storage grant"):
        search.run_search(tmp_path / "too-small", SPACE, too_small, Synthetic())

    # Allow room for 1 search artifact chunk (~12 MiB) plus validation reserve, then stop cleanly.
    limit = storage_budget.job_grant(1) + storage_budget.validation_reserve(4, 1) + (12 << 20)
    plan = bounded_plan(candidate_limit=5, validation_seeds=(9,), storage_limit_bytes=limit)
    root = tmp_path / "bounded-storage"
    observed_fsize = []

    def storage_eval(objective, request, deadline):
        observed_fsize.append(resource.getrlimit(resource.RLIMIT_FSIZE)[0])
        if request["phase"] == "search":
            # Verify RLIMIT_FSIZE rejects writes beyond FILE_LIMIT without consuming disk.
            probe = root / f".fsize-{request['evaluation']}.tmp"
            with pytest.raises(OSError) as exc:
                with open(probe, "wb") as handle:
                    handle.seek(storage_budget.FILE_LIMIT)
                    handle.write(b"x")
            assert exc.value.errno == errno.EFBIG
            probe.unlink(missing_ok=True)
            (root / f"{request['evaluation']}.blob").write_bytes(b"a" * (14 << 20))
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", storage_eval)
    report = search.run_search(root, SPACE, plan, Synthetic())
    assert report["status"] == "STORAGE_BUDGET"
    assert [row["phase"] for row in report["evaluations"]] == ["search", "validation"]
    assert report["validation_mean"] is not None
    assert all(cap <= storage_budget.FILE_LIMIT for cap in observed_fsize)


def test_mid_candidate_storage_overrun_and_watchdog_hold(tmp_path, monkeypatch):
    limit = storage_budget.job_grant(1) + storage_budget.validation_reserve(4, 1) + (20 << 20)
    plan = bounded_plan(candidate_limit=2, seeds=(3, 4), validation_seeds=(9,), storage_limit_bytes=limit)
    root = tmp_path / "mid-overrun"

    def overrun_eval(objective, request, deadline):
        if request["phase"] == "search" and request["seed"] == 3:
            for idx in range(2):
                (root / f"{request['evaluation']}.{idx}.blob").write_bytes(b"b" * (13 << 20))
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", overrun_eval)
    with pytest.raises(SearchHold, match="storage grant"):
        search.run_search(root, SPACE, plan, Synthetic())
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT state FROM campaign").fetchone() == ("HOLD",)

    # Live CUDA watchdog also enforces campaign storage limits.
    telemetry = dict(available=2 << 30, events={"oom": 0}, limits={}, disk_free=3 << 30)
    monkeypatch.setattr(cuda.runtime, "contract", lambda: dict(events={"oom": 0}, limits={}))
    monkeypatch.setattr(cuda.runtime, "host_sample", lambda: telemetry)
    mon = cuda.watchdog(SimpleNamespace(native_memory=lambda: None), root=root,
                        storage_limit=storage_budget.FILE_LIMIT + (20 << 20), external_receipts=1)
    with pytest.raises(SearchHold, match="storage budget"):
        mon()


def test_conservative_failure_accounting_in_bounded_mode(tmp_path, monkeypatch):
    now = [100 * 10**9]
    for mod in (search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])

    def val_fail(objective, request, deadline):
        now[0] += 5 * 10**9
        if request["phase"] == "validation":
            return {"state": "FAILED", "detail": "oom-like"}
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", val_fail)
    plan = bounded_plan(candidate_limit=1, validation_seeds=(9,))
    report = search.run_search(tmp_path / "val-fail", SPACE, plan, Synthetic())
    assert report["status"] == "CANDIDATE_LIMIT/VALIDATION_FAILED"
    assert report["validation_mean"] is None
    assert report["evaluation_ns"] == {"search": 5 * 10**9, "validation": 5 * 10**9}
    assert report["phase_elapsed_ns"] == {"search": 5 * 10**9, "validation": 5 * 10**9}


def test_every_pending_finalist_seed_has_a_storage_grant(tmp_path, monkeypatch):
    plan = bounded_plan(candidate_limit=1)
    ceilings = []

    def capture(objective, request, deadline):
        ceilings.append(plan.storage_limit_bytes - request["storage_ceiling"])
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", capture)
    search.run_search(tmp_path / "protected", SPACE, plan, Synthetic())
    grant = storage_budget.job_grant(4) + storage_budget.RECEIPT_BYTES
    assert ceilings == [2 * grant, grant, 0]


def test_fast_worker_storage_overrun_cannot_publish_score(tmp_path, monkeypatch):
    plan = bounded_plan(candidate_limit=1)
    root = tmp_path / "overrun"
    def overrun(objective, request, deadline):
        monkeypatch.setattr(search, "size", lambda _: request["storage_ceiling"])
        return inline(objective, request, deadline)
    monkeypatch.setattr(search, "supervise", overrun)
    with pytest.raises(SearchHold, match="storage budget"):
        search.run_search(root, SPACE, plan, Synthetic())
    with sqlite3.connect(root / "search.sqlite3") as db:
        outcome, = db.execute("SELECT outcome FROM proposals").fetchone()
        assert json.loads(outcome)["state"] == "HOLD"


def test_cuda_grant_rejects_changed_storage_in_frozen_spec(tmp_path, monkeypatch):
    plan = bounded_plan(candidate_limit=1)
    root = tmp_path / "cuda-binding"
    def tamper(objective, request, deadline):
        with sqlite3.connect(root / "search.sqlite3") as db:
            spec = json.loads(db.execute("SELECT spec FROM campaign").fetchone()[0])
            spec["plan"]["storage_limit_bytes"] *= 2
            from prometheus.memory.canonical import canonical
            db.execute("UPDATE campaign SET spec=?", (canonical(spec),))
        cuda.check_dispatch(request, root)
        pytest.fail("modified storage grant admitted")
    monkeypatch.setattr(search, "supervise", tamper)
    with pytest.raises(SearchHold, match="frozen"):
        search.run_search(root, SPACE, plan, Synthetic())
