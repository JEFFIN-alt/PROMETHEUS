from dataclasses import dataclass, replace
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sqlite3
import time

import pytest

from prometheus import search
from prometheus.config import ExperimentConfig
from prometheus.memory import search_history
from prometheus.memory.canonical import Record
from prometheus.memory.search_history import SearchHistory, SearchHold
from prometheus.search import EvaluationFailure, Plan, run_search
from prometheus.search_space import SeededRandom, Space


SPACE = Space((1, 8, 8), 2, ("linear", "small_cnn"), ((2,), (4,)), (2, 4), 5000)
PLAN = Plan(13, (3,), (9,), 1, 240, 30, 60, 8)


@dataclass
class Synthetic:
    mode: str = "score"

    def contract(self, space, plan):
        return dict(objective=dict(id="cpu-fixture", version=1, mode=self.mode),
                    seeds={str(s): dict(dataset="synthetic-v1", split="fixed-v1")
                           for s in (*plan.seeds, *plan.validation_seeds)})

    def evaluate(self, request):
        if self.mode == "fail":
            raise EvaluationFailure("fixture failure")
        if self.mode == "ambiguous":
            raise RuntimeError("unresolved outcome")
        key = Record.make("fixture-objective", request["candidate"]).digest
        score = 1 if self.mode == "tie" else int(key[:4], 16) + request["seed"]
        return score, {"key": key}

    def verify(self, request, outcome):
        assert self.evaluate(request) == (outcome["score"], outcome["evidence"])


def inline(objective, request, deadline):
    score, evidence = objective.evaluate(request)
    return dict(state="COMPLETE", score=score, evidence=evidence)


def test_conditional_space_and_registry_parameter_bound():
    from prometheus.engine.data import configured_input, numeric_targets
    from prometheus.engine.model import resolve_model, parameter_count
    panel = replace(SPACE, widths=((2,), (4,), (2,), (3, 4, 5, 6)), hidden=(2, 4, 4))
    candidates = panel.candidates()
    assert candidates == SPACE.candidates() and len(candidates) == 5
    for key, model in candidates.items():
        cfg = ExperimentConfig(image_size=8, num_classes=2, model_family=model["family"], **model["parameters"])
        family = resolve_model(cfg.model_family)
        count = parameter_count(family.factory(cfg, configured_input(cfg), numeric_targets(cfg)))
        assert key in replace(panel, max_parameters=count).candidates()
        assert key not in replace(panel, max_parameters=count - 1).candidates()
    assert replace(panel, max_parameters=1).candidates() == {}


def test_seeded_order_replay_and_canonical_evaluations(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "supervise", inline)
    plan = replace(PLAN, seeds=(3, 4))
    result = run_search(tmp_path / "first", SPACE, plan, Synthetic("tie"))
    second = run_search(tmp_path / "second", replace(SPACE, widths=tuple(reversed(SPACE.widths))),
                        plan, Synthetic("tie"))
    rows = result["evaluations"]
    assert [r["evaluation"] for r in rows] == [r["evaluation"] for r in second["evaluations"]]
    assert result["status"] == "SPACE_EXHAUSTED"
    assert len({r["evaluation"] for r in rows}) == len(rows) == 11
    assert rows[-1]["candidate"] == min(SPACE.candidates()) and rows[-1]["seed"] == 9
    assert run_search(tmp_path / "first", SPACE, plan, Synthetic("tie"), resume=True) == result
    for change in (dict(epochs=2), dict(total_seconds=241), dict(search_seed=12)):
        with pytest.raises(SearchHold, match="frozen"):
            run_search(tmp_path / "first", SPACE, replace(plan, **change), Synthetic("tie"), resume=True)
    changed = run_search(tmp_path / "epoch", SPACE, replace(plan, epochs=2), Synthetic("tie"))
    assert rows[0]["evaluation"] != changed["evaluations"][0]["evaluation"]


def test_sampling_without_replacement_or_family_weighting():
    keys = SPACE.candidates()
    orders = []
    for seed in (1, 2, 3):
        sampler = SeededRandom(keys, seed)
        order = []
        for _ in keys:
            key = sampler.ask()
            order.append(key)
            sampler.tell(key, [1])
        assert sampler.ask() is None and set(order) == set(keys)
        orders.append(tuple(order))
    assert len(set(orders)) == 3


class Duplicate(SeededRandom):
    def ask(self):
        return self.order[0]


def test_empty_panel_and_bounded_duplicate(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "supervise", inline)
    exhausted = run_search(tmp_path / "empty", replace(SPACE, max_parameters=1), PLAN, Synthetic())
    assert exhausted["status"] == "SPACE_EXHAUSTED/NO_INCUMBENT" and not exhausted["evaluations"]

    with pytest.raises(SearchHold, match="duplicate"):
        run_search(tmp_path / "dup", SPACE, PLAN, Synthetic(), strategy_factory=Duplicate)
    with pytest.raises(SearchHold):
        run_search(tmp_path / "dup", SPACE, PLAN, Synthetic(), resume=True, strategy_factory=Duplicate)


def test_exactly_once_outcomes_unique_proposals_and_fencing(tmp_path):
    root = tmp_path / "ledger"
    now = search.clock()
    with SearchHistory.open(root) as h:
        h.bind({"version": 1})
        with pytest.raises(BlockingIOError), SearchHistory.open(root, resume=True):
            pass
        token = h.issue("e", "search", "candidate", 1, now + 30 * 10**9)
        result = dict(state="FAILED", detail="known")
        with pytest.raises(SearchHold):
            h.tell("e", "stale", result)
        with pytest.raises(SearchHold):
            h.issue("other", "search", "other", 2, now + 30 * 10**9)
        h.tell("e", token, result)
        first = h.history()
        h.tell("e", token, result)
        assert h.history() == first
        with pytest.raises(SearchHold):
            h.tell("e", token, dict(state="FAILED", detail="changed"))
        with pytest.raises(sqlite3.IntegrityError):
            h.issue("e2", "search", "candidate", 1, now + 30 * 10**9)
    with SearchHistory.open(root, resume=True) as h:
        assert h.history() == first


def test_abandoned_dispatch_and_lost_ledger_fail_closed(tmp_path):
    root = tmp_path / "abandoned"
    with SearchHistory.open(root) as h:
        h.bind({"version": 1})
        start = h.campaign()["start"]
        h.issue("id", "search", "c", 1, start + 60 * 10**9)
    for _ in range(2):
        with pytest.raises(SearchHold, match="unresolved"):
            with SearchHistory.open(root, resume=True):
                pytest.fail("abandoned work admitted")
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT start,state FROM campaign").fetchone() == (start, "HOLD")
        assert db.execute("SELECT COUNT(*) FROM proposals WHERE outcome IS NULL").fetchone() == (1,)
    missing = tmp_path / "lost"
    missing.mkdir()
    with pytest.raises(sqlite3.OperationalError), SearchHistory.open(missing, resume=True):
        pass
    assert not (missing / "search.sqlite3").exists()


def test_costs_include_setup_dispatch_and_reserved_validation(tmp_path, monkeypatch):
    current = [100 * 10**9]
    monkeypatch.setattr(search, "clock", lambda: current[0])
    monkeypatch.setattr(search_history, "clock", lambda: current[0])

    class Costly(Synthetic):
        def contract(self, space, plan):
            current[0] += 2 * 10**9
            return super().contract(space, plan)

    def charge(objective, request, deadline):
        current[0] += 5 * 10**9
        return inline(objective, request, deadline)

    monkeypatch.setattr(search, "supervise", charge)
    plan = replace(PLAN, total_seconds=27, reserve_seconds=8, trial_seconds=6)
    result = run_search(tmp_path / "budget", SPACE, plan, Costly())
    assert result["status"] == "SEARCH_BUDGET" and result["elapsed_ns"] == 22 * 10**9
    assert result["controller_and_idle_ns"] == 2 * 10**9
    assert result["evaluation_ns"] == dict(search=15 * 10**9, validation=5 * 10**9)
    assert result["validation_mean"] == result["evaluations"][-1]["outcome"]["score"]
    assert [r["phase"] for r in result["evaluations"]] == ["search"] * 3 + ["validation"]
    assert all(r["finished"] - r["started"] == 5 * 10**9 for r in result["evaluations"])


def test_clean_restart_replays_once_and_charges_downtime(tmp_path, monkeypatch):
    current = [100 * 10**9]
    monkeypatch.setattr(search, "clock", lambda: current[0])
    monkeypatch.setattr(search_history, "clock", lambda: current[0])
    monkeypatch.setattr(search, "supervise", inline)
    root = tmp_path / "restart"
    with monkeypatch.context() as m:
        def interrupt(*args):
            raise KeyboardInterrupt()
        m.setattr(SeededRandom, "tell", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_search(root, SPACE, PLAN, Synthetic())
    current[0] += 170 * 10**9
    result = run_search(root, SPACE, PLAN, Synthetic(), resume=True)
    assert result["elapsed_ns"] == 170 * 10**9
    assert [r["phase"] for r in result["evaluations"]] == ["search", "validation"]
    assert result["status"] == "SEARCH_BUDGET"


@pytest.mark.parametrize("mode", ["fail", "ambiguous"])
def test_supervised_failure_disposition(tmp_path, mode):
    root = tmp_path / mode
    if mode == "fail":
        report = run_search(root, SPACE, replace(PLAN, candidate_limit=1), Synthetic(mode))
        assert report["status"] == "CANDIDATE_LIMIT/NO_INCUMBENT"
        assert report["evaluations"][0]["finished"] > report["evaluations"][0]["started"]
    else:
        with pytest.raises(SearchHold, match="unresolved outcome"):
            run_search(root, SPACE, PLAN, Synthetic(mode))
        with pytest.raises(SearchHold):
            run_search(root, SPACE, PLAN, Synthetic(mode), resume=True)


@pytest.mark.parametrize("changes", [dict(seeds=(9,)), dict(validation_seeds=()),
                                     dict(trial_seconds=100), dict(reserve_seconds=240)])
def test_invalid_seed_blocks_and_validation_reserve(changes):
    with pytest.raises(ValueError):
        replace(PLAN, **changes)


class SleepingObjective(Synthetic):
    def evaluate(self, request):
        import time
        time.sleep(10)
        return 0, {}


def test_worker_deadline_holds_without_redispatch(tmp_path):
    plan = replace(PLAN, trial_seconds=1, total_seconds=30, reserve_seconds=2)
    root = tmp_path / "timeout"
    with pytest.raises(SearchHold):
        run_search(root, SPACE, plan, SleepingObjective())
    with sqlite3.connect(root / "search.sqlite3") as db:
        finished, outcome = db.execute("SELECT finished,outcome FROM proposals").fetchone()
        assert finished and json.loads(outcome)["state"] == "HOLD"
        assert db.execute("SELECT state FROM campaign").fetchone() == ("HOLD",)


def test_modified_receipt_refuses_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "supervise", inline)
    root = tmp_path / "damaged"
    run_search(root, SPACE, PLAN, Synthetic())
    with sqlite3.connect(root / "search.sqlite3") as db:
        db.execute("DELETE FROM proposals WHERE seq=1")
    with pytest.raises(SearchHold, match="receipt mismatch"):
        run_search(root, SPACE, PLAN, Synthetic(), resume=True)


def test_tiny_cpu_trainer_search_and_verified_resume(tmp_path):
    from prometheus.search_trainer import TrainerObjective
    root = tmp_path / "real"
    cfg = ExperimentConfig(device="cpu", cpu_threads=1, num_workers=0, num_classes=2,
                           image_size=8, synthetic_samples=16, batch_size=4, validation_fraction=0.25)
    objective = TrainerObjective(cfg, data_seed=7)
    space = replace(SPACE, families=("linear",))
    plan = replace(PLAN, trial_seconds=60, reserve_seconds=70)
    report = run_search(root, space, plan, objective)
    assert report["status"] == "SPACE_EXHAUSTED"
    rows = report["evaluations"]
    assert len(rows) == 2 and all(r["outcome"]["state"] == "COMPLETE" for r in rows)
    refs = [r["outcome"]["evidence"] for r in rows]
    assert refs[0]["dataset"] == refs[1]["dataset"] and refs[0]["checkpoint"] != refs[1]["checkpoint"]
    for r, ref in zip(rows, refs, strict=True):
        result = json.loads((root / r["evaluation"] / "result.json").read_text())
        assert result["device"] == "cpu" and result["official_test_used"] is False
        assert result["checkpoint_validation"]["latest"]["checkpoint"] == ref["checkpoint"]
        assert r["outcome"]["score"] == result["history"][-1]["validation"]["loss"]
    assert run_search(root, space, plan, objective, resume=True) == report
    changed = replace(objective, config=replace(cfg, channels=(7, 13), hidden_features=19))
    assert run_search(root, space, plan, changed, resume=True) == report
    # Damage only the disposable fixture. A previously recorded score cannot bypass readback.
    artifact = root / rows[0]["evaluation"] / (refs[0]["checkpoint"] + ".pt")
    artifact.write_bytes(b"incomplete")
    with pytest.raises(Exception, match="digest|size|integrity|artifact"):
        run_search(root, space, plan, objective, resume=True)


def test_inactive_settings_canonical_only_for_linear():
    from prometheus.search_trainer import TrainerObjective, canonical_model_config
    cfg = ExperimentConfig(device="cpu", channels=(7, 13), hidden_features=19)
    obj = TrainerObjective(cfg, 11)
    model = dict(family="linear", parameters={})
    request = dict(root="experiments/fixture", candidate=model, evaluation="e", epochs=1, seed=2)
    resolved = obj.config_for(request)
    legacy = replace(resolved, channels=(12,), hidden_features=3)
    assert resolved == canonical_model_config(legacy)
    assert resolved == replace(obj, config=replace(cfg, channels=(1,))).config_for(request)
    cnn = replace(legacy, model_family="small_cnn")
    assert canonical_model_config(cnn) == cnn
    assert canonical_model_config(replace(legacy, learning_rate=0.12)) != resolved


def test_readback_of_checkpoint_with_original_inactive_values(tmp_path):
    from prometheus.engine.trainer import run_experiment
    from prometheus.search_trainer import FixedPool, TrainerObjective
    root = tmp_path / "legacy"
    root.mkdir()
    cfg = ExperimentConfig(device="cpu", num_workers=0, cpu_threads=1, image_size=8, num_classes=2,
        synthetic_samples=16, batch_size=4, validation_fraction=0.25, seed=3, model_family="linear",
        channels=(7,), hidden_features=19, output_dir=str(root / "original"))
    obj = TrainerObjective(replace(cfg, channels=(2,), hidden_features=5), data_seed=11)
    space = replace(SPACE, families=("linear",))
    context = obj.contract(space, PLAN)
    request = dict(root=str(root), evaluation="original", seed=3, epochs=1,
                   candidate=next(iter(space.candidates().values())), context=context)
    result = run_experiment(cfg, memory_root=root, adapters={cfg.dataset: FixedPool(11)})
    memory = result["memory"]
    args = (memory["run"], memory["attempt"], memory["generation"],
            result["checkpoint_validation"]["latest"]["checkpoint"])
    score, _ = obj.readback(request, *args)
    assert score == result["history"][-1]["validation"]["loss"]
    incompatible = replace(obj, config=replace(obj.config, learning_rate=0.12))
    with pytest.raises(ValueError, match="configuration mismatch"):
        incompatible.readback(request, *args)


def test_expired_completed_summary_verifies_without_callbacks(tmp_path, monkeypatch):
    now = [search.clock()]
    for module in (search, search_history):
        monkeypatch.setattr(module, "clock", lambda: now[0])
    monkeypatch.setattr(search, "supervise", inline)
    root = tmp_path / "expired"
    report = run_search(root, SPACE, PLAN, Synthetic())
    now[0] += (PLAN.total_seconds + 100) * 10**9
    for name in ("supervise", "strategy_call"):
        monkeypatch.setattr(search, name, lambda *args: pytest.fail("terminal dispatch or strategy call"))
    verified = []
    original = Synthetic.verify

    def verify(self, request, outcome):
        verified.append(request["evaluation"])
        original(self, request, outcome)

    monkeypatch.setattr(Synthetic, "verify", verify)
    assert run_search(root, SPACE, PLAN, Synthetic(), resume=True) == report
    assert verified == [r["evaluation"] for r in report["evaluations"]]


@pytest.mark.parametrize("stage", ["setup", "replay", "ask", "tell"])
def test_phase_deadline_preserves_reserve(tmp_path, monkeypatch, stage):
    now = [search.clock()]
    for module in (search, search_history):
        monkeypatch.setattr(module, "clock", lambda: now[0])
    monkeypatch.setattr(search, "supervise", inline)
    root = tmp_path / stage
    plan = replace(PLAN, total_seconds=15, reserve_seconds=10, trial_seconds=2)

    if stage == "replay":
        with monkeypatch.context() as m:
            def interrupt(*args):
                raise KeyboardInterrupt
            m.setattr(SeededRandom, "tell", interrupt)
            with pytest.raises(KeyboardInterrupt):
                run_search(root, SPACE, plan, Synthetic())
    target, name = {"setup": (Synthetic, "contract"), "replay": (Synthetic, "verify"),
                    "ask": (SeededRandom, "ask"), "tell": (SeededRandom, "tell")}[stage]
    original = getattr(target, name)

    def exceed(*args):
        result = original(*args)
        # Six seconds exceed the search phase, while three exceed only a callback grant.
        now[0] += (6 if stage in ("setup", "replay") else 3) * 10**9
        return result

    monkeypatch.setattr(target, name, exceed)
    with pytest.raises(TimeoutError):
        run_search(root, SPACE, plan, Synthetic(), resume=stage == "replay")
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT state FROM campaign").fetchone() == ("HOLD",)
        count = db.execute("SELECT count(*) FROM proposals").fetchone()[0]
        assert count == int(stage in ("tell", "replay"))
        if stage == "ask":
            assert db.execute("SELECT finished FROM generation_intents").fetchone() == (None,)


def test_no_proposal_intent_without_worker_budget(tmp_path, monkeypatch):
    plan = replace(PLAN, total_seconds=75, reserve_seconds=60)
    monkeypatch.setattr(SeededRandom, "ask", lambda *a: pytest.fail("unadmitted ask"))
    root = tmp_path / "no-budget"
    assert run_search(root, SPACE, plan, Synthetic())["status"] == "SEARCH_BUDGET/NO_INCUMBENT"
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM generation_intents").fetchone() == (0,)


def test_returned_intent_survives_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "supervise", inline)
    root = tmp_path / "decided"
    plan = replace(PLAN, candidate_limit=1)
    with monkeypatch.context() as m:
        def interrupt(*args):
            raise KeyboardInterrupt
        m.setattr(SearchHistory, "issue", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_search(root, SPACE, plan, Synthetic())
    monkeypatch.setattr(SeededRandom, "ask", lambda *args: pytest.fail("duplicate ask"))
    report = run_search(root, SPACE, plan, Synthetic(), resume=True)
    assert [r["phase"] for r in report["evaluations"]] == ["search", "validation"]
    with sqlite3.connect(root / "search.sqlite3") as db:
        assert db.execute("SELECT candidate FROM generation_intents").fetchall() == [(report["incumbent"],)]


def signal_ready(root):
    temporary = root / "worker-starting"
    temporary.write_text(str(os.getpid()))
    temporary.rename(root / "ready")


class WitnessSampler(SeededRandom):
    """A separately committed trial exercises the cross-store crash window."""
    def ask_for(self, token):
        with sqlite3.connect(self.root / "sampler.sqlite3") as db:
            db.execute("CREATE TABLE trials(token TEXT PRIMARY KEY)")
            db.execute("INSERT INTO trials VALUES(?)", (token,))
        if self.stage == "ask":
            signal_ready(self.root)
            time.sleep(40)
        return super().ask_for(token)

    def tell_for(self, token, candidate, outcomes):
        with sqlite3.connect(self.root / "sampler.sqlite3") as db:
            db.execute("CREATE TABLE acknowledgements(token TEXT PRIMARY KEY)")
            db.execute("INSERT INTO acknowledgements VALUES(?)", (token,))
        signal_ready(self.root)
        time.sleep(40)


class WitnessObjective(Synthetic):
    def evaluate(self, request):
        root = Path(request["root"])
        signal_ready(root)
        time.sleep(40)
        return super().evaluate(request)


def killed_controller(root, stage):
    def factory(candidates, seed):
        sampler = WitnessSampler(candidates, seed)
        sampler.root = root
        sampler.stage = stage
        return sampler

    run_search(root, SPACE, replace(PLAN, trial_seconds=60, reserve_seconds=70),
               WitnessObjective() if stage == "dispatch" else Synthetic(),
               strategy_factory=SeededRandom if stage == "dispatch" else factory)


@pytest.mark.parametrize("stage", ["ask", "dispatch", "tell"])
def test_sigkill_controller_never_reissues(tmp_path, stage):
    root = tmp_path / stage
    proc = multiprocessing.get_context("spawn").Process(target=killed_controller, args=(root, stage))
    proc.start()
    try:
        limit = time.monotonic() + 90
        while not (root / "ready").exists() and proc.is_alive() and time.monotonic() < limit:
            time.sleep(0.025)
        assert (root / "ready").exists(), proc.exitcode
        # A pidfd stays bound to this worker even if the numeric PID is reused.
        import select
        worker = os.pidfd_open(int((root / "ready").read_text()))
        try:
            poll = select.poll()
            poll.register(worker, select.POLLIN)
            os.kill(proc.pid, signal.SIGKILL)
            proc.join(5)
            assert proc.exitcode == -signal.SIGKILL
            assert poll.poll(5000), "worker survived its controller"
        finally:
            os.close(worker)
        for _ in range(2):
            with pytest.raises(SearchHold, match="unresolved"), SearchHistory.open(root, resume=True):
                pytest.fail("interrupted campaign reopened")
        with sqlite3.connect(root / "search.sqlite3") as db:
            assert db.execute("SELECT state FROM campaign").fetchone() == ("HOLD",)
            token, finished, elapsed = db.execute(
                "SELECT token,finished,elapsed_to_review FROM generation_intents").fetchone()
            assert db.execute("SELECT count(*) FROM proposals").fetchone() == (int(stage != "ask"),)
            if stage == "dispatch":
                charge, = db.execute("SELECT elapsed_to_review FROM proposals").fetchone()
                assert charge > 0
        if stage in ("ask", "tell"):
            with sqlite3.connect(root / "sampler.sqlite3") as external:
                assert external.execute("SELECT token FROM trials").fetchall() == [(token,)]
                if stage == "tell":
                    assert external.execute("SELECT token FROM acknowledgements").fetchall() == [(token,)]
            assert (finished is None) == (stage == "ask") and elapsed > 0
        else:
            assert finished is not None
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        proc.close()
