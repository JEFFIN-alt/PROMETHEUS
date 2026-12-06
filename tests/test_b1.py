from dataclasses import replace
import json
import sqlite3

import pytest

from prometheus import b0, b1, search, search_cuda as cuda, search_trainer
from prometheus.memory import search_history
from prometheus.memory.search_history import SearchHistory, SearchHold
from test_r2_search import Synthetic, inline


def inline_strategy(strategy, method, args, deadline):
    with search.controller_deadline(deadline):
        return strategy, getattr(strategy, method)(*args)


def test_b1_schedule_arm_rotation_disjoint_seeds_and_bounds():
    entries = b1.schedule()
    assert len(entries) == 9
    assert [tuple(e["arm"] for e in entries[i:i+3]) for i in (0, 3, 6)] == [
        ("random", "tpe", "evolution"),
        ("tpe", "evolution", "random"),
        ("evolution", "random", "tpe"),
    ]
    block_triples = {e["block"]: tuple(e["seeds"]) for e in entries}
    all_seeds = [s for triple in block_triples.values() for s in triple]
    assert len(set(all_seeds)) == 9
    assert set(all_seeds).isdisjoint({17, 29, 43, 71, 101, 113})
    assert len(b0.SPACE.candidates()) == 9
    assert 9 * b1.ARM_SECONDS == b1.MAX_ARM_MINUTES * 60 == 153 * 60
    assert 9 * (b1.CANDIDATE_LIMIT + 3) == b1.MAX_EVALUATIONS == 72
    assert 9 * b1.ARM_BYTES <= b1.CAP
    for entry in entries:
        plan = b1.plan_for(entry)
        assert (plan.epochs, plan.validation_epochs) == (1, 4)
        assert (plan.candidate_limit, plan.finalists, plan.direction) == (5, 2, "max")
        assert (plan.total_seconds, plan.reserve_seconds) == (1020, 600)
        assert (plan.trial_seconds, plan.validation_trial_seconds) == (85, 180)
        assert plan.storage_limit_bytes == b1.ARM_STORAGE_LIMIT


@pytest.mark.parametrize("strategy", ["random", "tpe", "evolution"])
def test_b1_top2_selection_tiebreak_confirmation_and_adaptive_proposals(tmp_path, monkeypatch, strategy):
    if strategy == "tpe":
        optuna = pytest.importorskip("optuna")
        guided = []
        original_sample = optuna.samplers.TPESampler._sample

        def observe(self, study, trial, search_space):
            guided.append(len(study.trials))
            return original_sample(self, study, trial, search_space)

        monkeypatch.setattr(optuna.samplers.TPESampler, "_sample", observe)

    now = [100 * 10**9]
    for mod in (search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])
    monkeypatch.setattr(search, "strategy_call", inline_strategy)

    candidates = sorted(b0.SPACE.candidates())
    # Tie top two screening candidates (candidates[1] and candidates[0]) so canonical ID selects candidates[0] first,
    # then select candidates[1] on selection_seed and confirm candidates[1] on confirm_seed.
    tied_screen = {candidates[0]: 0.70, candidates[1]: 0.70}

    def eval_fn(objective, request, deadline):
        cuda.check_dispatch(request, root)
        now[0] += 10 * 10**9
        key = next(k for k, v in b0.SPACE.candidates().items() if v == request["candidate"])
        if request["phase"] == "search":
            score = tied_screen.get(key, 0.50)
        elif request["seed"] == 223:
            score = 0.88 if key == candidates[1] else 0.85
        else:
            score = 0.91
        return dict(state="COMPLETE", score=score, evidence={"key": key})

    monkeypatch.setattr(search, "supervise", eval_fn)
    entry = next(e for e in b1.schedule() if e["block"] == 0 and e["arm"] == strategy)
    plan = b1.plan_for(entry)
    root = tmp_path / strategy

    class TieObjective(Synthetic):
        def verify(self, request, outcome):
            pass

    report = search.run_search(
        root, b0.SPACE, plan, TieObjective(),
        strategy_factory=search.select_strategy(b1.STRATEGY_SPECS[strategy], plan),
    )
    evals = report["evaluations"]
    screen_rows = [r for r in evals if r["phase"] == "search"]
    val_rows = [r for r in evals if r["phase"] == "validation"]
    assert len(screen_rows) == 5 and len({r["candidate"] for r in screen_rows}) == 5
    assert [r["seed"] for r in val_rows] == [223, 223, 227]
    expected_top2 = sorted(
        {r["candidate"]: r["outcome"]["score"] for r in screen_rows},
        key=lambda k: (-{r["candidate"]: r["outcome"]["score"] for r in screen_rows}[k], k),
    )[:2]
    assert [r["candidate"] for r in val_rows[:2]] == expected_top2
    if set(expected_top2) >= {candidates[0], candidates[1]}:
        assert val_rows[2]["candidate"] == candidates[1]
        assert report["incumbent"] == candidates[1]
        assert report["validation_mean"] == 0.91
    else:
        assert report["incumbent"] == val_rows[2]["candidate"]
    if strategy == "tpe":
        assert len(guided) >= 3
    assert search.run_search(
        root, b0.SPACE, plan, TieObjective(), resume=True,
        strategy_factory=search.select_strategy(b1.STRATEGY_SPECS[strategy], plan),
    ) == report


def test_b1_finalist_validation_restart_and_tamper_hold(tmp_path, monkeypatch):
    now = [100 * 10**9]
    for mod in (search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])
    monkeypatch.setattr(search, "strategy_call", inline_strategy)

    def eval_fn(objective, request, deadline):
        now[0] += 10 * 10**9
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", eval_fn)
    entry = b1.schedule()[0]
    plan = b1.plan_for(entry)
    root = tmp_path / "b1-resume"
    original_issue = SearchHistory.issue

    def pause_before_confirm(self, evaluation, phase, candidate, seed, deadline):
        if phase == "validation" and seed == entry["seeds"][2]:
            raise KeyboardInterrupt
        return original_issue(self, evaluation, phase, candidate, seed, deadline)

    with monkeypatch.context() as m:
        m.setattr(SearchHistory, "issue", pause_before_confirm)
        with pytest.raises(KeyboardInterrupt):
            search.run_search(root, b0.SPACE, plan, Synthetic())

    # Downtime inside the 600s validation reserve is charged without resetting validation_start.
    now[0] += 120 * 10**9
    report = search.run_search(root, b0.SPACE, plan, Synthetic(), resume=True)
    assert len(report["evaluations"]) == 8
    assert report["phase_elapsed_ns"]["validation"] == 150 * 10**9
    assert report["validation_mean"] == report["evaluations"][-1]["outcome"]["score"]

    # Tampering with confirmation candidate fails closed on HOLD.
    with sqlite3.connect(root / "search.sqlite3") as db:
        db.execute("UPDATE proposals SET candidate='wrong' WHERE seq=8")
    with pytest.raises(SearchHold, match="receipt mismatch"):
        search.run_search(root, b0.SPACE, plan, Synthetic(), resume=True)


def test_b1_end_to_end_isolation_recovery_and_paired_summary(tmp_path, monkeypatch):
    now = [100 * 10**9]
    for mod in (b1, search, search_history):
        monkeypatch.setattr(mod, "clock", lambda: now[0])
    monkeypatch.setattr(search, "strategy_call", inline_strategy)
    monkeypatch.setattr(cuda, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(cuda, "configure", lambda uuid: None)
    obj_cls = search_trainer.KaggleTrainerObjective
    monkeypatch.setattr(obj_cls, "contract", lambda self, space, plan: {
        "seeds": {str(s): {"dataset": f"d-{s}", "split": f"sp-{s}"} for s in (*plan.seeds, *plan.validation_seeds)},
        "objective": {"metric": "classification_accuracy.accuracy",
                      "source": {"commit": "fixture", "effective": "fixture"}},
    })
    monkeypatch.setattr(obj_cls, "verify", lambda *args: None)

    arm_offset = {"random": 0.01, "tpe": 0.03, "evolution": 0.05}
    seen_dirs = set()

    def fake_supervise(objective, request, deadline):
        now[0] += 5 * 10**9
        arm_dir = request["root"].rsplit("/", 1)[-1]
        seen_dirs.add(arm_dir)
        arm = arm_dir.split("-")[-1]
        score = 0.80 + arm_offset[arm] + (0.02 if request["phase"] == "validation" else 0.0)
        return dict(state="COMPLETE", score=score, evidence=dict(loss=0.4, checkpoint=request["evaluation"]))

    monkeypatch.setattr(search, "supervise", fake_supervise)
    monkeypatch.setattr(search, "admit_storage", lambda *args, **kwargs: None)
    monkeypatch.setattr(search, "has_storage", lambda *args, **kwargs: True)

    original_check = b1.incremental_storage_check

    def interrupt_fifth_arm(root, arm_root, index, total, *, post_arm=False):
        if index == 4 and not post_arm:
            raise KeyboardInterrupt
        return original_check(root, arm_root, index, total, post_arm=post_arm)

    with monkeypatch.context() as m:
        m.setattr(b1, "incremental_storage_check", interrupt_fifth_arm)
        with pytest.raises(KeyboardInterrupt):
            b1.run("fixture")

    result = b1.run("fixture", resume=True)
    assert result["complete_blocks"] == 3 and result["incomplete_blocks"] == []
    assert result["official_test_used"] is False
    assert result["counts"]["total_evaluations"] == 72
    assert len(seen_dirs) == 9
    assert all(len(arm["proposal_methods"]) == 5 for arm in result["arms"])
    assert result["mean_paired_differences"]["tpe-random"] == pytest.approx(0.02)
    assert result["mean_paired_differences"]["evolution-random"] == pytest.approx(0.04)
    assert result["mean_paired_differences"]["evolution-tpe"] == pytest.approx(0.02)
    assert b1.run("fixture", resume=True) == result

    # Incomplete block reporting when an arm lacks confirmation accuracy.
    entries = b1.schedule()
    reports = [dict(evaluations=[], elapsed_ns=10, evaluation_ns={"search": 5, "validation": 5},
                    status="CANDIDATE_LIMIT/VALIDATION_FAILED", incumbent="c") for _ in entries]
    partial = b1.summarize(entries, reports)
    assert partial["complete_blocks"] == 0
    assert len(partial["incomplete_blocks"]) == 3

    # Incremental storage cap enforcement.
    b1_root = tmp_path / "experiment-b1"
    (b1_root / "oversize.bin").write_bytes(b"x" * (16 << 20))
    with pytest.raises(SearchHold, match="incremental storage cap"):
        b1.incremental_storage_check(b1_root, b1_root / "block-0-random", 0, 9, post_arm=False)


def test_failed_selection_never_confirms_survivor(tmp_path, monkeypatch):
    entry = b1.schedule()[0]
    selections = []
    def evaluate(objective, request, deadline):
        if request["phase"] == "validation":
            assert request["seed"] == entry["seeds"][1]
            selections.append(request["candidate"])
            if len(selections) == 1:
                return {"state": "FAILED", "detail": "selection failed"}
        return inline(objective, request, deadline)
    monkeypatch.setattr(search, "supervise", evaluate)
    report = search.run_search(tmp_path/"failed", b0.SPACE, b1.plan_for(entry), Synthetic())
    assert len(selections) == 2 and report["validation_mean"] is None
    assert report["status"].endswith("/VALIDATION_FAILED")
    partial = b1.summarize(b1.schedule(), [report] * 9)
    assert partial["complete_blocks"] == 0
    assert partial["arms"][0]["failed_evaluations"][0]["outcome"]["detail"] == "selection failed"


def test_expired_campaign_cannot_configure_or_dispatch(tmp_path, monkeypatch):
    root = tmp_path / "experiment-b1"
    root.mkdir()
    b1.persist(root/"origin.json", dict(boot=b1.boot(), start_ns=1))
    now = lambda: 2 + b1.MAX_ARM_MINUTES * 60 * 10**9
    monkeypatch.setattr(b1, "clock", now)
    monkeypatch.setattr(search, "clock", now)
    monkeypatch.setattr(cuda, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(cuda, "configure", lambda _: pytest.fail("expired campaign admitted"))
    with pytest.raises(TimeoutError):
        b1.run("fixture", resume=True)


def test_interrupted_arm_registration_cannot_reissue_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(cuda, "EXPERIMENTS", tmp_path)
    monkeypatch.setattr(cuda, "configure", lambda _: None)
    monkeypatch.setattr(b1, "incremental_storage_check", lambda *a, **kw: None)
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(b1, "run_search", interrupt)
    with pytest.raises(KeyboardInterrupt):
        b1.run("fixture")
    root = tmp_path/"experiment-b1"
    grant = (root/"block-0-random.grant").read_bytes()
    with pytest.raises(SearchHold, match="incomplete arm registration"):
        b1.run("fixture", resume=True)
    assert (root/"block-0-random.grant").read_bytes() == grant
